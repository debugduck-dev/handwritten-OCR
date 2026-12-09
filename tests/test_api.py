"""HTTP-level tests for the FastAPI server: routes, input limits, and training access control."""

from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest

from app import security


def _png_bytes(width: int = 384, height: int = 96, text: str = "2+3") -> bytes:
    img = np.full((height, width), 255, dtype=np.uint8)
    cv2.putText(img, text, (20, height - 25), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 5)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


# --- basic routes ------------------------------------------------------------------------------


def test_index_and_static(client) -> None:
    res = client.get("/")
    assert res.status_code == 200 and "<html" in res.text.lower()
    assert client.get("/static/app.js").status_code == 200


def test_model_info_reports_models_and_training_flags(client) -> None:
    info = client.get("/api/model-info").json()
    assert info["loaded"] is True
    assert info["stage2"]["loaded"] is True
    assert len(info["classes"]) == 20
    assert info["training_enabled"] is True
    assert info["training_requires_token"] is False


@pytest.mark.parametrize("name", ["nope.png", "..%2Fserver.py", "../app/server.py"])
def test_unknown_or_traversal_artifacts_are_404(client, name: str) -> None:
    assert client.get(f"/artifacts/{name}").status_code == 404


def test_solve_latex_route(client) -> None:
    body = client.post("/api/solve-latex", json={"latex": r"\frac{x+3}{2}=5"}).json()
    assert body["kind"] == "equation" and body["result_text"] == "x = 7"


def test_solve_latex_route_reports_pathological_input_as_error(client) -> None:
    body = client.post("/api/solve-latex", json={"latex": r"9^{9^{9^{9}}}"}).json()
    assert body["kind"] == "error" and "too large" in body["error"]


def test_solve_latex_route_rejects_overlong_payload(client) -> None:
    assert client.post("/api/solve-latex", json={"latex": "1" * (security.MAX_LATEX_CHARS + 1)}).status_code == 422


def test_solve_route(client) -> None:
    body = client.post("/api/solve", json={"classes": ["2", "x", "add", "5", "eq", "1", "3"]}).json()
    assert body["result_text"] == "x = 4"


def test_solve_route_rejects_unknown_classes(client) -> None:
    res = client.post("/api/solve", json={"classes": ["2", "banana"]})
    assert res.status_code == 400 and "banana" in res.json()["detail"]


# --- recognition uploads ---------------------------------------------------------------------


@pytest.mark.parametrize("route", ["/api/recognize", "/api/recognize-2d"])
def test_recognize_routes_return_a_result(client, route: str) -> None:
    res = client.post(route, files={"file": ("eq.png", _png_bytes(), "image/png")}, data={"source_mode": "canvas"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert "result_text" in body and "kind" in body


@pytest.mark.parametrize("route", ["/api/recognize", "/api/recognize-2d"])
def test_empty_upload_is_400(client, route: str) -> None:
    res = client.post(route, files={"file": ("empty.png", b"", "image/png")})
    assert res.status_code == 400


def test_non_image_upload_is_400(client) -> None:
    res = client.post("/api/recognize-2d", files={"file": ("x.png", b"definitely not an image", "image/png")})
    assert res.status_code == 400


def test_oversized_upload_is_413(client) -> None:
    security.settings.max_upload_bytes = 1000
    res = client.post("/api/recognize-2d", files={"file": ("big.png", b"\x00" * 5000, "image/png")})
    assert res.status_code == 413


def test_too_many_pixels_is_413(client) -> None:
    security.settings.max_image_pixels = 10_000  # 384x96 = 36,864 pixels
    res = client.post("/api/recognize-2d", files={"file": ("eq.png", _png_bytes(), "image/png")})
    assert res.status_code == 413 and "megapixels" in res.json()["detail"]


@pytest.mark.parametrize(("ext", "fmt"), [(".jpg", "JPEG"), (".bmp", "BMP"), (".webp", "WEBP")])
def test_other_allowed_formats_are_accepted(client, ext: str, fmt: str) -> None:
    img = cv2.imdecode(np.frombuffer(_png_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    ok, buf = cv2.imencode(ext, img)
    assert ok and fmt in security.ALLOWED_IMAGE_FORMATS
    res = client.post("/api/recognize-2d", files={"file": (f"eq{ext}", buf.tobytes(), "image/*")})
    assert res.status_code == 200, res.text


@pytest.mark.parametrize("fmt", ["TIFF", "GIF"])
def test_disallowed_image_formats_are_400(client, fmt: str) -> None:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("L", (64, 32), 255).save(buf, format=fmt)
    res = client.post("/api/recognize-2d", files={"file": ("eq.img", buf.getvalue(), "image/*")})
    assert res.status_code == 400 and "PNG" in res.json()["detail"]


def test_webp_with_a_huge_declared_canvas_is_413_from_the_header_alone(client) -> None:
    # A tiny file whose VP8X header claims 13000x13000: must be refused before any decoder allocates it.
    canvas = (13000 - 1).to_bytes(3, "little") * 2
    body = b"WEBP" + b"VP8X" + (10).to_bytes(4, "little") + b"\x02\x00\x00\x00" + canvas
    data = b"RIFF" + len(body).to_bytes(4, "little") + body
    assert security._webp_size(data) == (13000, 13000)
    res = client.post("/api/recognize-2d", files={"file": ("bomb.webp", data, "image/webp")})
    assert res.status_code == 413 and "13000x13000" in res.json()["detail"]


@pytest.mark.parametrize("quality", [80, 101])  # lossy (VP8) and lossless (VP8L) headers
def test_webp_header_size_matches_the_real_image(quality: int) -> None:
    img = np.full((37, 123), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, quality])
    assert ok and security._webp_size(buf.tobytes()) == (123, 37)


def test_riff_file_that_is_not_webp_is_400(client) -> None:
    data = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + b"\x00" * 28
    assert client.post("/api/recognize", files={"file": ("a.wav", data, "image/webp")}).status_code == 400


def test_extremely_wide_image_is_413_on_upload_and_feedback(client) -> None:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("L", (security.MAX_IMAGE_SIDE + 1, 1), 255).save(buf, format="BMP")
    assert client.post("/api/recognize", files={"file": ("wide.bmp", buf.getvalue(), "image/bmp")}).status_code == 413
    payload = {"samples": [{"crop_b64": _data_url(buf.getvalue()), "label": "7"}]}
    assert client.post("/api/feedback", json=payload).status_code == 413


@pytest.mark.parametrize("bad", ["inf", "-inf", "nan", "1e308"])
def test_non_finite_crop_values_are_ignored_not_a_crash(client, bad: str) -> None:
    res = client.post(
        "/api/recognize-2d",
        files={"file": ("eq.png", _png_bytes(), "image/png")},
        data={"crop_x": "0", "crop_y": "0", "crop_w": bad, "crop_h": "0.5"},
    )
    assert res.status_code == 200, res.text


def test_recognitions_run_at_most_a_few_at_a_time(client, monkeypatch) -> None:
    import threading
    import time

    import app.server as server

    lock = threading.Lock()
    running = peak = 0

    def slow_recognize(image_bytes: bytes, **kwargs: object) -> dict:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.15)
        with lock:
            running -= 1
        return {"ok": True}

    monkeypatch.setattr(server.recognizer_2d, "recognize", slow_recognize)
    png = _png_bytes()
    with client:  # one event loop for all requests, as in the real server
        threads = [
            threading.Thread(target=client.post, args=("/api/recognize-2d",), kwargs={"files": {"file": ("eq.png", png, "image/png")}})
            for _ in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert 1 <= peak <= server.MAX_PARALLEL_RECOGNITIONS


# --- request body limits and validation errors ----------------------------------------------------


def test_declared_oversized_json_body_is_413_before_parsing(client) -> None:
    body = b'{"latex": "' + b"1" * (300 * 1024) + b'"}'
    res = client.post("/api/solve-latex", content=body, headers={"content-type": "application/json"})
    assert res.status_code == 413 and "too large" in res.json()["detail"]


def test_streamed_oversized_body_without_length_is_413(client) -> None:
    def chunks():
        yield b'{"latex": "'
        for _ in range(64):
            yield b"1" * 8192  # 512 KB in total, over the 256 KB limit for solve requests
        yield b'"}'

    res = client.post("/api/solve-latex", content=chunks(), headers={"content-type": "application/json"})
    assert res.status_code == 413


def test_oversized_multipart_upload_is_413_before_the_route_runs(client) -> None:
    security.settings.max_upload_bytes = 1000
    big = b"\x00" * (security.max_body_bytes("/api/recognize-2d") + 10)
    res = client.post("/api/recognize-2d", files={"file": ("big.png", big, "image/png")})
    assert res.status_code == 413


def test_upload_routes_allow_bodies_up_to_the_upload_limit(client) -> None:
    assert security.max_body_bytes("/api/recognize") > security.settings.max_upload_bytes
    assert security.max_body_bytes("/api/solve-latex") < security.settings.max_upload_bytes


def test_validation_errors_do_not_echo_the_input(client) -> None:
    marker = "Z" * (security.MAX_LATEX_CHARS + 1)
    res = client.post("/api/solve-latex", json={"latex": marker})
    assert res.status_code == 422
    assert "ZZZZ" not in res.text
    detail = res.json()["detail"]
    assert detail and all("input" not in err and "ctx" not in err for err in detail)
    assert detail[0]["loc"][-1] == "latex"


def test_too_many_feedback_samples_is_422(client) -> None:
    sample = {"crop_b64": "data:image/png;base64,AAAA", "label": "7"}
    payload = {"samples": [sample] * (security.MAX_FEEDBACK_SAMPLES + 1)}
    assert client.post("/api/feedback", json=payload).status_code == 422


# --- training routes: validation and access control -----------------------------------------


def test_feedback_with_bad_base64_is_400_and_saves_nothing(client) -> None:
    from ml.dataset import USER_SAMPLES_DIR

    before = sorted(USER_SAMPLES_DIR.rglob("*.png")) if USER_SAMPLES_DIR.exists() else []
    payload = {"samples": [{"crop_b64": _data_url(_png_bytes(32, 32, "7")), "label": "7"},
                           {"crop_b64": "!!!not-base64!!!", "label": "7"}]}
    res = client.post("/api/feedback", json=payload)
    assert res.status_code == 400
    after = sorted(USER_SAMPLES_DIR.rglob("*.png")) if USER_SAMPLES_DIR.exists() else []
    assert after == before


def test_feedback_with_invalid_label_is_400(client) -> None:
    payload = {"samples": [{"crop_b64": _data_url(_png_bytes(32, 32, "7")), "label": "banana"}]}
    assert client.post("/api/feedback", json=payload).status_code == 400


def test_stage2_feedback_with_invalid_latex_is_400(client) -> None:
    payload = {"normalized_2d_b64": _data_url(_png_bytes()), "latex": r"\unknown{x}"}
    assert client.post("/api/stage2-feedback", json=payload).status_code == 400


@pytest.mark.parametrize("route", ["/api/feedback", "/api/finetune", "/api/stage2-feedback", "/api/stage2-finetune"])
def test_training_routes_are_403_when_disabled(client, route: str) -> None:
    security.settings.training_enabled = False
    res = client.post(route, json={})
    assert res.status_code == 403
    assert client.get("/api/model-info").json()["training_enabled"] is False


def test_admin_token_is_required_when_configured(client) -> None:
    security.settings.admin_token = "s3cret-token"
    # Invalid LaTeX means an authorized request stops at validation, so nothing is saved.
    payload = {"normalized_2d_b64": _data_url(_png_bytes()), "latex": r"\unknown{x}"}

    assert client.post("/api/stage2-feedback", json=payload).status_code == 401
    assert client.post("/api/stage2-feedback", json=payload, headers={"X-Admin-Token": "wrong"}).status_code == 401
    authorized = client.post("/api/stage2-feedback", json=payload, headers={"X-Admin-Token": "s3cret-token"})
    assert authorized.status_code == 400  # passed the token check, rejected by validation
    assert client.get("/api/model-info").json()["training_requires_token"] is True


def test_post_rate_limit_returns_429(client) -> None:
    security.settings.rate_limit_per_min = 3
    codes = [client.post("/api/solve-latex", json={"latex": "1+1"}).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200]
    assert codes[3:] == [429, 429]
    assert client.get("/api/model-info").status_code == 200  # GETs are not limited


def test_live_solving_has_its_own_rate_limit_budget(client) -> None:
    security.settings.rate_limit_per_min = 2
    for _ in range(2):
        assert client.post("/api/solve-latex", json={"latex": "1+1"}).status_code == 200
    assert client.post("/api/solve", json={"classes": ["1"]}).status_code == 429  # same "solve" bucket

    # Recognitions and training routes are counted separately, so typing doesn't lock them out.
    payload = {"normalized_2d_b64": _data_url(_png_bytes()), "latex": r"\unknown{x}"}
    assert client.post("/api/stage2-feedback", json=payload).status_code == 400
    assert client.post("/api/stage2-feedback", json=payload).status_code == 400
    assert client.post("/api/stage2-feedback", json=payload).status_code == 429


def test_rate_limit_zero_disables_it(client) -> None:
    security.settings.rate_limit_per_min = 0
    assert all(client.post("/api/solve-latex", json={"latex": "1"}).status_code == 200 for _ in range(10))


def test_rate_limiter_forgets_idle_clients(monkeypatch) -> None:
    limiter = security.RateLimiter()
    monkeypatch.setattr(security.settings, "rate_limit_per_min", 5)
    clock = [1000.0]
    monkeypatch.setattr(security.time, "monotonic", lambda: clock[0])
    limiter.reset()

    for i in range(50):
        assert limiter.check(f"10.0.0.{i}|main")
    assert len(limiter) == 50

    clock[0] += security._WINDOW_SECONDS + 1  # everyone has gone quiet for over a minute
    assert limiter.check("10.0.1.1|main")  # the next request sweeps idle clients
    assert len(limiter) == 1


def test_model_info_reports_finetune_runs(client) -> None:
    info = client.get("/api/model-info").json()
    assert isinstance(info["finetuned_runs"], int)
    assert isinstance(info["stage2"]["finetuned_runs"], int)
