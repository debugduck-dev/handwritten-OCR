"""Request limits and access control for the InkMath server.

Everything is configured with environment variables, so the same code runs as a private local
studio (the default) or as a public demo:

    INKMATH_TRAINING_ENABLED   "1" (default) or "0". When "0", the routes that save samples or
                               fine-tune the models return 403, and the UI hides those buttons.
    INKMATH_ADMIN_TOKEN        Optional. When set, the training routes also require the header
                               ``X-Admin-Token: <token>`` (printable ASCII, as browsers can only send
                               that in a header). Use this when the app is reachable by others.
    INKMATH_MAX_UPLOAD_MB      Max size of an uploaded image (default 10).
    INKMATH_MAX_IMAGE_MPIX     Max decoded image size in megapixels (default 40).
    INKMATH_RATE_LIMIT_PER_MIN Max POST requests per client per minute (default 120, 0 = off).
                               Live re-solving while editing has its own budget of the same size.
"""

from __future__ import annotations

import hmac
import io
import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass

from fastapi import HTTPException, Request, UploadFile
from PIL import Image

# Image formats the app accepts. OpenCV picks its decoder from the same leading magic bytes as
# Pillow for these four, so the size Pillow reads from the header is the size OpenCV will decode.
# (For other formats, e.g. a TIFF that Pillow misreads as another format, the two can disagree.)
ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "WEBP", "BMP"})


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    training_enabled: bool
    admin_token: str
    max_upload_bytes: int
    max_image_pixels: int
    rate_limit_per_min: int

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            training_enabled=_env_flag("INKMATH_TRAINING_ENABLED", True),
            admin_token=os.environ.get("INKMATH_ADMIN_TOKEN", "").strip(),
            max_upload_bytes=int(_env_number("INKMATH_MAX_UPLOAD_MB", 10) * 1024 * 1024),
            max_image_pixels=int(_env_number("INKMATH_MAX_IMAGE_MPIX", 40) * 1_000_000),
            rate_limit_per_min=int(_env_number("INKMATH_RATE_LIMIT_PER_MIN", 120)),
        )


settings = Settings.from_env()

# Upper bounds for JSON payload fields (checked by the Pydantic models in server.py, after the
# request body has passed the size limit in BodySizeLimitMiddleware).
MAX_LATEX_CHARS = 1000
MAX_B64_CHARS = 2_000_000  # ~1.5 MB decoded; normalized crops are a few KB
MAX_FEEDBACK_SAMPLES = 256  # per request; the UI sends longer results in batches
MAX_SOLVE_TOKENS = 256
MAX_IMAGE_SIDE = 65_535  # px; OpenCV refuses much wider images with an error instead of a clean failure

# Request body limits, enforced before FastAPI parses anything (see BodySizeLimitMiddleware).
_IMAGE_ROUTES = frozenset(
    {"/api/recognize", "/api/recognize-2d", "/api/read-page", "/api/feedback", "/api/stage2-feedback"}
)
_SMALL_BODY_BYTES = 256 * 1024  # solve requests: 1000 chars of LaTeX or 256 tokens fit easily
_MULTIPART_OVERHEAD_BYTES = 1024 * 1024


def max_body_bytes(path: str) -> int:
    if path in _IMAGE_ROUTES:
        return settings.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES
    return _SMALL_BODY_BYTES


def require_training_access(request: Request) -> None:
    """FastAPI dependency for routes that write samples or change model weights."""
    if not settings.training_enabled:
        raise HTTPException(status_code=403, detail="Saving samples and fine-tuning are disabled on this server.")
    if settings.admin_token:
        given = request.headers.get("x-admin-token", "")
        if not hmac.compare_digest(given.encode(), settings.admin_token.encode()):
            raise HTTPException(status_code=401, detail="Admin token required for saving samples and fine-tuning.")


async def read_upload_limited(file: UploadFile) -> bytes:
    """Read an uploaded file into memory, rejecting it once it exceeds the upload size limit.

    The whole request body has already been bounded by BodySizeLimitMiddleware; this check gives
    a precise per-file limit and error message.
    """
    limit = settings.max_upload_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=f"Image is too large (max {limit // (1024 * 1024)} MB).")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="Empty image upload.")
    check_image_dimensions(data)
    return data


def _webp_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a WebP file's first chunk header, or None if this is not a readable WebP."""
    if len(data) < 30 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    kind = data[12:16]
    if kind == b"VP8X":  # extended format: 24-bit canvas size minus one
        return int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1
    if kind == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":  # lossy: 14-bit sizes after the start code
        return int.from_bytes(data[26:28], "little") & 0x3FFF, int.from_bytes(data[28:30], "little") & 0x3FFF
    if kind == b"VP8L" and data[20] == 0x2F:  # lossless: two 14-bit sizes minus one
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None


def check_image_dimensions(data: bytes) -> None:
    """Reject unsupported formats and images whose pixel count would blow up memory when decoded.

    Only headers are read. Restricting the format matters: it guarantees OpenCV decodes the same
    image whose size was just checked (see ALLOWED_IMAGE_FORMATS). WebP sizes are read here by
    hand, because Pillow's WebP reader allocates the whole canvas before it reports the size.
    """
    bad_image = HTTPException(status_code=400, detail="Could not read the image. Upload a PNG, JPEG, WebP or BMP file.")
    if data[:4] == b"RIFF":
        size = _webp_size(data)
        if size is None:
            raise bad_image
        _check_size(*size)
    try:
        with Image.open(io.BytesIO(data), formats=sorted(ALLOWED_IMAGE_FORMATS)) as im:
            width, height = im.size
    except Exception as exc:  # noqa: BLE001 - unreadable or not an allowed format
        raise bad_image from exc
    _check_size(width, height)


def _check_size(width: int, height: int) -> None:
    if max(width, height) > MAX_IMAGE_SIDE or width * height > settings.max_image_pixels:
        raise HTTPException(
            status_code=413,
            detail=f"Image is {width}x{height}; the maximum is {settings.max_image_pixels // 1_000_000} megapixels.",
        )


_WINDOW_SECONDS = 60.0

# Live re-solving fires a request after each pause in typing, so it gets its own budget and
# cannot use up the one for recognitions (or the other way round).
_LIVE_SOLVE_ROUTES = frozenset({"/api/solve-latex", "/api/solve"})


def rate_limit_bucket(path: str) -> str:
    return "solve" if path in _LIVE_SOLVE_ROUTES else "main"


class RateLimiter:
    """Sliding-window limit on POST requests per client key (in memory, per process)."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._last_sweep = time.monotonic()

    def check(self, client: str) -> bool:
        limit = settings.rate_limit_per_min
        if limit <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            if now - self._last_sweep > _WINDOW_SECONDS:
                self._sweep(now)
            q = self._hits.setdefault(client, deque())
            while q and now - q[0] > _WINDOW_SECONDS:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True

    def _sweep(self, now: float) -> None:
        """Forget clients with no request in the last window, so memory stays bounded (O(n) once a minute)."""
        for key in [k for k, q in self._hits.items() if not q or now - q[-1] > _WINDOW_SECONDS]:
            del self._hits[key]
        self._last_sweep = now

    def __len__(self) -> int:
        with self._lock:
            return len(self._hits)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
            self._last_sweep = time.monotonic()


rate_limiter = RateLimiter()


class RateLimitMiddleware:
    """Pure ASGI middleware: answer 429 to clients that send too many POST requests.

    Pure ASGI rather than ``@app.middleware("http")``: Starlette's BaseHTTPMiddleware reads the
    request body inside a task group, which wraps errors raised while reading it (such as the 413
    from BodySizeLimitMiddleware) in an ExceptionGroup that FastAPI then reports as a 400.
    """

    def __init__(self, app) -> None:  # noqa: ANN001 - any ASGI app
        self.app = app

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001 - ASGI signature
        if scope["type"] == "http" and scope.get("method") == "POST":
            client = scope.get("client")
            host = client[0] if client else "unknown"
            if not rate_limiter.check(f"{host}|{rate_limit_bucket(scope.get('path', ''))}"):
                await _send_json(send, 429, {"detail": "Too many requests. Please slow down."})
                return
        await self.app(scope, receive, send)


def _too_large_detail(limit: int) -> str:
    size = f"{limit // (1024 * 1024)} MB" if limit >= 1024 * 1024 else f"{limit // 1024} KB"
    return f"Request is too large (max {size})."


class _BodyTooLarge(HTTPException):
    """Raised from ``receive`` once the streamed body passes the limit.

    An HTTPException on purpose: FastAPI turns any other error raised while it reads the body into
    a generic 400, but re-raises HTTPExceptions, so the client gets this 413 and its message.
    """

    def __init__(self, limit: int) -> None:
        super().__init__(status_code=413, detail=_too_large_detail(limit))


class BodySizeLimitMiddleware:
    """Pure ASGI middleware: reject request bodies over ``max_body_bytes(path)`` before parsing.

    Starlette would otherwise spool a multipart upload of any size to disk, and buffer and
    json-parse a JSON body of any size, before the route (or its auth dependency) runs.
    A declared Content-Length over the limit is refused at once; otherwise the streamed bytes are
    counted and the request is cut off as soon as they pass the limit.
    """

    def __init__(self, app) -> None:  # noqa: ANN001 - any ASGI app
        self.app = app

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001 - ASGI signature
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = max_body_bytes(scope.get("path", ""))
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = -1
                if declared > limit:
                    await _send_413(send, limit)
                    return
                break

        received = 0
        response_started = False

        async def limited_receive():  # noqa: ANN202
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    if response_started:
                        # Too late for a 413 (e.g. a file response is already streaming): stop reading.
                        return {"type": "http.disconnect"}
                    raise _BodyTooLarge(limit)
            return message

        async def tracking_send(message) -> None:  # noqa: ANN001
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            # Normally FastAPI turns the exception into the 413 itself; this covers apps that don't.
            if not response_started:
                await _send_413(send, limit)


async def _send_413(send, limit: int) -> None:  # noqa: ANN001
    await _send_json(send, 413, {"detail": _too_large_detail(limit)})


async def _send_json(send, status: int, content: dict) -> None:  # noqa: ANN001
    body = json.dumps(content).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        }
    )
    await send({"type": "http.response.body", "body": body})
