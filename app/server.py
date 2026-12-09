"""FastAPI server exposing Stage 2 2D Vision-to-LaTeX, Stage 1.8 Symbol CNN, SymPy solvers, and active learning."""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ml.classes import CLASS_TO_DISPLAY, CLASSES
from ml.dataset import DATA_DIR, USER_SAMPLES_DIR
from ml.finetune import finetune_on_user_samples
from ml.preprocess import IMG_SIZE, normalize_symbol_crop
from ml.train import CHECKPOINT_DIR, METRICS_PATH
from ml_stage2.finetune_2d import USER_STAGE2_DIR, finetune_stage2_on_user_samples, load_user_stage2_samples
from ml_stage2.preprocess_2d import IMG_H, IMG_W, normalize_2d_expression
from ml_stage2.synth_2d import STAGE2_GRID_PATH
from ml_stage2.train import STAGE2_CURVES_PATH, STAGE2_METRICS_PATH, STAGE2_PREDICTIONS_PATH
from ml_stage2.vocab import encode_tokens, latex_to_tokens, tokens_to_latex
from pipeline.latex_solver import solve_latex
from pipeline.recognizer import MathRecognizer
from pipeline.recognizer_2d import MathRecognizer2D
from pipeline.solver import solve_symbol_sequence

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(title="InkMath — 2D Handwritten Math & LaTeX Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

recognizer = MathRecognizer()
recognizer_2d = MathRecognizer2D()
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
    classes: list[str] | None = None
    tokens: list[dict] | None = None


class SolveLatexRequest(BaseModel):
    latex: str


class FeedbackSample(BaseModel):
    crop_b64: str
    label: str


class FeedbackRequest(BaseModel):
    samples: list[FeedbackSample]


class Stage2FeedbackRequest(BaseModel):
    normalized_2d_b64: str
    latex: str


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
    if not recognizer_2d.loaded:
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
        "finetuned_runs": int(metrics.get("finetuned_runs", 0)),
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
    if not recognizer.loaded:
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
        "artifacts": {k: p.exists() for k, p in ALLOWED_ARTIFACTS.items()},
        "stage2": _build_stage2_payload(),
    }


def _parse_crop_box(
    crop_x: float | None,
    crop_y: float | None,
    crop_w: float | None,
    crop_h: float | None,
) -> tuple[float, float, float, float] | None:
    if all(isinstance(v, (int, float)) for v in (crop_x, crop_y, crop_w, crop_h)) and crop_w > 0.01 and crop_h > 0.01:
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

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    try:
        return recognizer.recognize(
            image_bytes,
            source_mode=source_mode,
            crop_box=_parse_crop_box(crop_x, crop_y, crop_w, crop_h),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    try:
        return recognizer_2d.recognize(
            image_bytes,
            source_mode=source_mode,
            crop_box=_parse_crop_box(crop_x, crop_y, crop_w, crop_h),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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


@app.post("/api/feedback")
def save_feedback(req: FeedbackRequest) -> dict:
    """Save normalized 32x32 user handwriting tiles for future fine-tuning."""
    if not req.samples:
        raise HTTPException(status_code=400, detail="No samples provided.")

    saved = 0
    ts = int(time.time() * 1000)
    for i, item in enumerate(req.samples):
        if item.label not in CLASSES:
            raise HTTPException(status_code=400, detail=f"Invalid class label: {item.label}")

        raw_b64 = item.crop_b64.split(",", 1)[-1]
        img_bytes = base64.b64decode(raw_b64)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if img.shape != (IMG_SIZE, IMG_SIZE):
            img = normalize_symbol_crop(img, normalize_stroke=False)

        out_dir = USER_SAMPLES_DIR / item.label
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"user_{ts}_{i}.png"
        cv2.imwrite(str(out_file), img)
        saved += 1

    counts = _count_user_samples()
    return {
        "saved": saved,
        "user_sample_counts": counts,
        "user_sample_total": sum(counts.values()),
    }


@app.post("/api/finetune")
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


@app.post("/api/stage2-feedback")
def save_stage2_feedback(req: Stage2FeedbackRequest) -> dict:
    """Save a normalized 96x384 2D expression + ground-truth LaTeX for Stage 2 fine-tuning."""
    try:
        tokens = latex_to_tokens(req.latex)
        enc_ids = encode_tokens(tokens)
        canonical = tokens_to_latex(tokens)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raw_b64 = req.normalized_2d_b64.split(",", 1)[-1]
    try:
        img_bytes = base64.b64decode(raw_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc

    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode 2D expression image.")
    if img.shape != (IMG_H, IMG_W):
        img = normalize_2d_expression(img)

    USER_STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    ts = int(time.time() * 1000)
    png_path = USER_STAGE2_DIR / f"u2d_{ts}.png"
    json_path = USER_STAGE2_DIR / f"u2d_{ts}.json"
    cv2.imwrite(str(png_path), img)
    json_path.write_text(
        json.dumps({"latex": canonical, "tokens": tokens, "token_ids": enc_ids}, indent=2),
        encoding="utf-8",
    )
    total = len(load_user_stage2_samples())
    return {"saved": 1, "canonical_latex": canonical, "user_stage2_total": total}


@app.post("/api/stage2-finetune")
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
