"""FastAPI server exposing the handwritten math recognizer, SymPy solver, and active-learning loop."""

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
from pipeline.recognizer import MathRecognizer
from pipeline.solver import solve_symbol_sequence

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(title="Handwritten Math — Stage 1 ML Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

recognizer = MathRecognizer()
_train_lock = threading.Lock()

ALLOWED_ARTIFACTS: dict[str, Path] = {
    "confusion_matrix.png": CHECKPOINT_DIR / "confusion_matrix.png",
    "training_curves.png": CHECKPOINT_DIR / "training_curves.png",
    "sample_grid.png": DATA_DIR / "sample_grid.png",
}


class SolveRequest(BaseModel):
    classes: list[str] | None = None
    tokens: list[dict] | None = None


class FeedbackSample(BaseModel):
    crop_b64: str
    label: str


class FeedbackRequest(BaseModel):
    samples: list[FeedbackSample]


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


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/artifacts/{name}")
def get_artifact(name: str) -> FileResponse:
    path = ALLOWED_ARTIFACTS.get(name)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail=f"Artifact '{name}' not found.")
    return FileResponse(path)


@app.get("/api/model-info")
def model_info() -> dict:
    # Auto-reload if checkpoint appeared after server startup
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
    }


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
            detail="Model checkpoint not trained yet. Run `python -m ml.train` first.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    crop_box = None
    if None not in (crop_x, crop_y, crop_w, crop_h) and crop_w > 0.01 and crop_h > 0.01:
        crop_box = (float(crop_x), float(crop_y), float(crop_w), float(crop_h))

    try:
        return recognizer.recognize(image_bytes, source_mode=source_mode, crop_box=crop_box)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
