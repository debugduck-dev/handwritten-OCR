"""FastAPI server exposing Stage 2 2D Vision-to-LaTeX, Stage 1.8 Symbol CNN, SymPy solvers, and active learning."""

from __future__ import annotations

import base64
import binascii
import json
import math
import threading
import uuid
from collections.abc import Callable
from functools import partial
from pathlib import Path

import anyio
import cv2
import numpy as np
from anyio.lowlevel import RunVar
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.security import (
    MAX_B64_CHARS,
    MAX_FEEDBACK_SAMPLES,
    MAX_LATEX_CHARS,
    MAX_SOLVE_TOKENS,
    BodySizeLimitMiddleware,
    RateLimitMiddleware,
    check_image_dimensions,
    read_upload_limited,
    require_training_access,
    settings,
)
from ml.classes import CLASS_TO_DISPLAY, CLASSES
from ml.dataset import DATA_DIR, USER_SAMPLES_DIR
from ml.finetune import finetune_on_user_samples
from ml.preprocess import IMG_SIZE, normalize_symbol_crop
from ml.train import CHECKPOINT_DIR, METRICS_PATH
from ml_stage2.finetune_2d import USER_STAGE2_DIR, finetune_stage2_on_user_samples, load_user_stage2_samples
from ml_stage2.preprocess_2d import IMG_H, IMG_W, normalize_2d_expression
from ml_stage2.synth_2d import STAGE2_GRID_PATH
from ml_stage2.train import (
    STAGE2_CURVES_PATH,
    STAGE2_METRICS_PATH,
    STAGE2_PREDICTIONS_PATH,
)
from ml_stage2.vocab import encode_tokens, latex_to_tokens, tokens_to_latex
from pipeline.page_reader import PageReader, PageReaderUnavailable
from pipeline.recognizer import MathRecognizer
from pipeline.recognizer_2d import MathRecognizer2D
from pipeline.safe_solve import solve_latex_safe as solve_latex
from pipeline.safe_solve import solve_symbol_sequence_safe as solve_symbol_sequence

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(title="InkMath — 2D Handwritten Math & LaTeX Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# Both are pure ASGI and never read the body themselves. The one added last runs first, so every
# POST is counted against the rate limit, and oversized bodies are refused before anything reads them.
app.add_middleware(BodySizeLimitMiddleware)
app.add_middleware(RateLimitMiddleware)


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's default 422 echoes each rejected input back in full (e.g. a 1 MB string); drop it.
    errors = [{k: v for k, v in err.items() if k not in ("input", "ctx", "url")} for err in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


recognizer = MathRecognizer()
recognizer_2d = MathRecognizer2D()
page_reader = PageReader()  # loads its model on the first page, not at startup
_train_lock = threading.Lock()

ALLOWED_ARTIFACTS: dict[str, Path] = {
    "confusion_matrix.png": CHECKPOINT_DIR / "confusion_matrix.png",
    "training_curves.png": CHECKPOINT_DIR / "training_curves.png",
    "sample_grid.png": DATA_DIR / "sample_grid.png",
    "stage2_curves.png": STAGE2_CURVES_PATH,
    "stage2_predictions.png": STAGE2_PREDICTIONS_PATH,
    "stage2_sample_grid.png": STAGE2_GRID_PATH,
}


class SolveRequest(BaseModel):
    classes: list[str] | None = Field(default=None, max_length=MAX_SOLVE_TOKENS)
    tokens: list[dict] | None = Field(default=None, max_length=MAX_SOLVE_TOKENS)


class SolveLatexRequest(BaseModel):
    latex: str = Field(max_length=MAX_LATEX_CHARS)


class FeedbackSample(BaseModel):
    crop_b64: str = Field(max_length=MAX_B64_CHARS)
    label: str = Field(max_length=32)


class FeedbackRequest(BaseModel):
    samples: list[FeedbackSample] = Field(max_length=MAX_FEEDBACK_SAMPLES)


class Stage2FeedbackRequest(BaseModel):
    normalized_2d_b64: str = Field(max_length=MAX_B64_CHARS)
    latex: str = Field(max_length=MAX_LATEX_CHARS)


def _decode_b64_image(data_url: str) -> np.ndarray:
    """Decode a (data-URL or bare) base64 PNG/JPEG to a grayscale array, or raise HTTP 400."""
    raw_b64 = data_url.split(",", 1)[-1]
    try:
        img_bytes = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc
    check_image_dimensions(img_bytes)
    try:
        img = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except cv2.error:
        img = None
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image payload.")
    return img


def _count_user_samples() -> dict[str, int]:
    counts: dict[str, int] = {}
    if not USER_SAMPLES_DIR.exists():
        return counts
    for cls in CLASSES:
        d = USER_SAMPLES_DIR / cls
        if d.is_dir():
            n = len(list(d.glob("*.png")))
            if n > 0:
                counts[cls] = n
    return counts


def _build_stage2_payload() -> dict:
    # Picks up weights that changed on disk: a new, deleted or stale fine-tune, or a replaced base model.
    if recognizer_2d.needs_reload():
        recognizer_2d.reload()
    metrics = {}
    if STAGE2_METRICS_PATH.exists():
        metrics = json.loads(STAGE2_METRICS_PATH.read_text(encoding="utf-8"))
    s2_samples = load_user_stage2_samples()
    return {
        "loaded": recognizer_2d.loaded,
        "device": str(recognizer_2d.device),
        "metrics": metrics,
        "user_stage2_total": len(s2_samples),
        "finetuned_runs": recognizer_2d.finetune_runs,
        "artifacts": {
            k: ALLOWED_ARTIFACTS[k].exists()
            for k in ("stage2_curves.png", "stage2_predictions.png", "stage2_sample_grid.png")
        },
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/artifacts/{name}")
def get_artifact(name: str) -> FileResponse:
    path = ALLOWED_ARTIFACTS.get(name)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail=f"Artifact '{name}' not found.")
    return FileResponse(path)


@app.get("/api/stage2-info")
def stage2_info() -> dict:
    return _build_stage2_payload()


@app.get("/api/model-info")
def model_info() -> dict:
    if recognizer.needs_reload():
        recognizer.reload()

    metrics = {}
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    user_counts = _count_user_samples()
    return {
        "loaded": recognizer.loaded,
        "device": str(recognizer.device),
        "classes": [{"name": c, "display": CLASS_TO_DISPLAY[c]} for c in CLASSES],
        "metrics": metrics,
        "user_sample_counts": user_counts,
        "user_sample_total": sum(user_counts.values()),
        "finetuned_runs": recognizer.finetune_runs,
        "artifacts": {k: p.exists() for k, p in ALLOWED_ARTIFACTS.items()},
        "stage2": _build_stage2_payload(),
        "training_enabled": settings.training_enabled,
        "training_requires_token": bool(settings.admin_token),
    }


# Decoding a large photo can take hundreds of MB, so recognitions get their own small limit instead
# of the server's whole thread pool (40 threads); extra requests wait their turn.
MAX_PARALLEL_RECOGNITIONS = 2
_recognize_limiter: RunVar[anyio.CapacityLimiter] = RunVar("inkmath_recognize_limiter")  # one per event loop


async def _run_recognition(func: Callable[..., dict], image_bytes: bytes, **kwargs: object) -> dict:
    """Run blocking recognition (and the solve it waits for) off the event loop."""
    try:
        limiter = _recognize_limiter.get()
    except LookupError:
        limiter = anyio.CapacityLimiter(MAX_PARALLEL_RECOGNITIONS)
        _recognize_limiter.set(limiter)
    return await anyio.to_thread.run_sync(partial(func, image_bytes, **kwargs), limiter=limiter)


def _parse_crop_box(
    crop_x: float | None,
    crop_y: float | None,
    crop_w: float | None,
    crop_h: float | None,
) -> tuple[float, float, float, float] | None:
    values = (crop_x, crop_y, crop_w, crop_h)
    # The crop is a fraction of the image; anything else (inf, nan, 1e308) is ignored, not processed.
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and -1.0 <= v <= 2.0 for v in values):
        return None
    if crop_w > 0.01 and crop_h > 0.01:
        return (float(crop_x), float(crop_y), float(crop_w), float(crop_h))
    return None


@app.post("/api/recognize")
async def recognize(
    file: UploadFile = File(...),
    source_mode: str = Form("auto"),
    crop_x: float | None = Form(None),
    crop_y: float | None = Form(None),
    crop_w: float | None = Form(None),
    crop_h: float | None = Form(None),
) -> dict:
    if not recognizer.loaded and not recognizer.reload():
        raise HTTPException(
            status_code=503,
            detail="Stage 1.8 checkpoint not trained yet. Run `python -m ml.train` first.",
        )

    image_bytes = await read_upload_limited(file)

    # Recognition (and the solve it waits for) is blocking work: run it off the event loop so one
    # slow request never stalls every other request.
    try:
        return await _run_recognition(
            recognizer.recognize,
            image_bytes,
            source_mode=source_mode,
            crop_box=_parse_crop_box(crop_x, crop_y, crop_w, crop_h),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cv2.error as exc:
        raise HTTPException(status_code=400, detail="Could not process this image.") from exc


@app.post("/api/recognize-2d")
async def recognize_2d(
    file: UploadFile = File(...),
    source_mode: str = Form("auto"),
    crop_x: float | None = Form(None),
    crop_y: float | None = Form(None),
    crop_w: float | None = Form(None),
    crop_h: float | None = Form(None),
) -> dict:
    if not recognizer_2d.loaded and not recognizer_2d.reload():
        raise HTTPException(
            status_code=503,
            detail="Stage 2 checkpoint not trained yet. Run `python -m ml_stage2.train` first.",
        )

    image_bytes = await read_upload_limited(file)

    try:
        return await _run_recognition(
            recognizer_2d.recognize,
            image_bytes,
            source_mode=source_mode,
            crop_box=_parse_crop_box(crop_x, crop_y, crop_w, crop_h),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cv2.error as exc:
        raise HTTPException(status_code=400, detail="Could not process this image.") from exc


# A page takes many seconds and most of the GPU: read one at a time, and let only a few wait.
MAX_WAITING_PAGES = 3
_page_limiter: RunVar[anyio.CapacityLimiter] = RunVar("inkmath_page_limiter")


@app.get("/api/page-reader-info")
def page_reader_info() -> dict:
    problem = page_reader.problem()
    return {"available": problem is None, "loaded": page_reader.loaded, "problem": problem}


@app.post("/api/read-page")
async def read_page(file: UploadFile = File(...)) -> dict:
    """Read a photo of a whole page of working, one LaTeX entry per handwritten line. Nothing is saved."""
    image_bytes = await read_upload_limited(file)
    try:
        limiter = _page_limiter.get()
    except LookupError:
        limiter = anyio.CapacityLimiter(1)
        _page_limiter.set(limiter)
    if limiter.statistics().tasks_waiting >= MAX_WAITING_PAGES:
        raise HTTPException(status_code=503, detail="Too many pages are waiting. Try again in a minute.")
    try:
        return await anyio.to_thread.run_sync(page_reader.read, image_bytes, limiter=limiter)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PageReaderUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/solve-latex")
def solve_latex_override(req: SolveLatexRequest) -> dict:
    """Re-parse and solve after user edits raw LaTeX in Stage 2 mode."""
    res = solve_latex(req.latex)
    return {
        "latex": res.latex,
        "sympy_expression": res.sympy_expression,
        "kind": res.kind,
        "result_text": res.result_text,
        "result_latex": res.result_latex,
        "decimal_value": res.decimal_value,
        "notes": res.notes or [],
        "error": res.error,
    }


@app.post("/api/solve")
def solve_override(req: SolveRequest) -> dict:
    """Re-parse and solve after user manually edits any symbol label or superscript flag."""
    if req.tokens is not None:
        cls_list = [str(t.get("class_name", "")) for t in req.tokens]
        payload = req.tokens
    else:
        cls_list = req.classes or []
        payload = cls_list

    invalid = [c for c in cls_list if c not in CLASSES]
    if invalid:
        raise HTTPException(status_code=400, detail=f"Unknown classes: {invalid}")

    res = solve_symbol_sequence(payload)
    return {
        "resolved_classes": res.resolved_classes,
        "display_expression": res.display_expression,
        "sympy_expression": res.sympy_expression,
        "kind": res.kind,
        "result_text": res.result_text,
        "exact_latex": res.exact_latex,
        "decimal_value": res.decimal_value,
        "notes": res.notes or [],
        "error": res.error,
    }


@app.post("/api/feedback", dependencies=[Depends(require_training_access)])
def save_feedback(req: FeedbackRequest) -> dict:
    """Save normalized 32x32 user handwriting tiles for future fine-tuning."""
    if not req.samples:
        raise HTTPException(status_code=400, detail="No samples provided.")

    # Validate every sample before writing any, so a bad request saves nothing.
    tiles: list[tuple[str, np.ndarray]] = []
    for item in req.samples:
        if item.label not in CLASSES:
            raise HTTPException(status_code=400, detail=f"Invalid class label: {item.label}")
        img = _decode_b64_image(item.crop_b64)
        if img.shape != (IMG_SIZE, IMG_SIZE):
            img = normalize_symbol_crop(img, normalize_stroke=False)
        tiles.append((item.label, img))

    saved = 0
    batch_id = uuid.uuid4().hex  # unique per request, whatever the clock resolution
    for i, (label, img) in enumerate(tiles):
        out_dir = USER_SAMPLES_DIR / label
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"user_{batch_id}_{i}.png"), img)
        saved += 1

    counts = _count_user_samples()
    return {
        "saved": saved,
        "user_sample_counts": counts,
        "user_sample_total": sum(counts.values()),
    }


@app.post("/api/finetune", dependencies=[Depends(require_training_access)])
def trigger_finetune() -> dict:
    """Fine-tune MathSymbolCNN on saved user handwriting samples and hot-reload weights."""
    if not _train_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Fine-tuning is already in progress.")

    try:
        stats = finetune_on_user_samples(epochs=5, lr=3e-4)
        recognizer.reload()
        return {"ok": True, "stats": stats}
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        _train_lock.release()


@app.post("/api/stage2-feedback", dependencies=[Depends(require_training_access)])
def save_stage2_feedback(req: Stage2FeedbackRequest) -> dict:
    """Save a normalized 96x384 2D expression + ground-truth LaTeX for Stage 2 fine-tuning."""
    try:
        tokens = latex_to_tokens(req.latex)
        enc_ids = encode_tokens(tokens)
        canonical = tokens_to_latex(tokens)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    img = _decode_b64_image(req.normalized_2d_b64)
    if img.shape != (IMG_H, IMG_W):
        img = normalize_2d_expression(img)

    USER_STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    sample_id = uuid.uuid4().hex  # unique per request, whatever the clock resolution
    png_path = USER_STAGE2_DIR / f"u2d_{sample_id}.png"
    json_path = USER_STAGE2_DIR / f"u2d_{sample_id}.json"
    cv2.imwrite(str(png_path), img)
    json_path.write_text(
        json.dumps({"latex": canonical, "tokens": tokens, "token_ids": enc_ids}, indent=2),
        encoding="utf-8",
    )
    total = len(load_user_stage2_samples())
    return {"saved": 1, "canonical_latex": canonical, "user_stage2_total": total}


@app.post("/api/stage2-finetune", dependencies=[Depends(require_training_access)])
def trigger_stage2_finetune() -> dict:
    """Fine-tune Math2DTransformer on saved user 2D samples with replay and hot-reload weights."""
    if not _train_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Fine-tuning is already in progress.")

    try:
        stats = finetune_stage2_on_user_samples(epochs=5, lr=1.5e-4)
        recognizer_2d.reload()
        return {"ok": True, "stats": stats}
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        _train_lock.release()
