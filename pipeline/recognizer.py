"""End-to-end handwritten math recognizer tying together OpenCV, PyTorch CNN, and SymPy."""

from __future__ import annotations

import base64
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ml.classes import CLASS_TO_DISPLAY, CLASSES, IDX_TO_CLASS, NUM_CLASSES
from ml.model import MathSymbolCNN
from ml.preprocess import image_to_tensor
from ml.train import MODEL_PATH
from pipeline.segmenter import SegmentedSymbol, segment_expression
from pipeline.solver import TokenSpec, detect_superscripts, solve_symbol_sequence


def _encode_png_b64(gray_uint8: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", gray_uint8)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class MathRecognizer:
    """Thread-safe wrapper around MathSymbolCNN with hot-reload after fine-tuning."""

    def __init__(self, checkpoint_path: Path = MODEL_PATH):
        self.checkpoint_path = checkpoint_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        self.model = MathSymbolCNN(num_classes=NUM_CLASSES).to(self.device)
        self.loaded = False
        self.reload()

    def reload(self) -> bool:
        """Load (or hot-reload) weights from disk."""
        with self._lock:
            if not self.checkpoint_path.exists():
                self.loaded = False
                return False
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
            ckpt_classes = ckpt.get("classes")
            if ckpt_classes is not None and len(ckpt_classes) != NUM_CLASSES:
                self.loaded = False
                return False
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            # Warm up CUDA/cuDNN kernels once so the user's very first recognition is ~15ms
            with torch.no_grad():
                _ = self.model(torch.zeros(1, 1, 32, 32, device=self.device))
            self.loaded = True
            return True

    @torch.no_grad()
    def classify_crops(self, crops: list[np.ndarray], top_k: int = 3) -> list[dict]:
        """Run a single batched CNN forward pass on a list of 32x32 uint8 symbol crops."""
        if not crops:
            return []
        if not self.loaded:
            raise RuntimeError(
                f"Model weights not found at {self.checkpoint_path}. Run `python -m ml.train` first."
            )

        batch = torch.stack([image_to_tensor(c) for c in crops], dim=0).to(self.device)
        with self._lock:
            logits = self.model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        outputs: list[dict] = []
        for p in probs:
            order = np.argsort(p)[::-1][:top_k]
            top_preds = [
                {
                    "class_name": IDX_TO_CLASS[int(i)],
                    "display": CLASS_TO_DISPLAY[IDX_TO_CLASS[int(i)]],
                    "confidence": round(float(p[i]), 4),
                }
                for i in order
            ]
            outputs.append(
                {
                    "class_name": top_preds[0]["class_name"],
                    "display": top_preds[0]["display"],
                    "confidence": top_preds[0]["confidence"],
                    "top_k": top_preds,
                }
            )
        return outputs

    def recognize(
        self,
        image_bytes: bytes,
        source_mode: str = "auto",
        crop_box: tuple[float, float, float, float] | None = None,
        class_overrides: dict[int, str] | None = None,
    ) -> dict:
        """Full pipeline: image bytes -> segmented crops -> CNN -> superscripts -> SymPy."""
        t0 = time.perf_counter()
        symbols: list[SegmentedSymbol]
        symbols, (img_w, img_h), (full_w, full_h), crop_rect_px = segment_expression(
            image_bytes, source_mode=source_mode, crop_box=crop_box
        )

        if not symbols:
            return {
                "image_size": [img_w, img_h],
                "full_image_size": [full_w, full_h],
                "crop_rect_px": list(crop_rect_px),
                "symbols": [],
                "raw_expression": "",
                "display_expression": "",
                "sympy_expression": "",
                "kind": "empty",
                "result_text": "",
                "exact_latex": "",
                "decimal_value": None,
                "notes": [],
                "error": None,
                "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        preds = self.classify_crops([s.normalized_crop for s in symbols], top_k=3)

        raw_classes = [p["class_name"] for p in preds]
        if class_overrides:
            for idx, override_cls in class_overrides.items():
                if 0 <= idx < len(raw_classes) and override_cls in CLASSES:
                    raw_classes[idx] = override_cls

        line_indices = [s.line_index for s in symbols]
        deskew_rects = [s.deskew_rect for s in symbols]
        sup_flags = detect_superscripts(raw_classes, deskew_rects, line_indices)

        token_specs = [
            TokenSpec(class_name=cls, line_index=line_idx, is_superscript=is_sup)
            for cls, line_idx, is_sup in zip(raw_classes, line_indices, sup_flags)
        ]
        solve_res = solve_symbol_sequence(token_specs)

        symbol_items = []
        for i, (seg, pred, is_sup) in enumerate(zip(symbols, preds, sup_flags)):
            resolved_cls = solve_res.resolved_classes[i]
            symbol_items.append(
                {
                    "index": i,
                    "line_index": seg.line_index,
                    "is_superscript": bool(is_sup),
                    "bbox": list(seg.bbox),  # [x, y, w, h] inside cropped image
                    "predicted_class": pred["class_name"],
                    "predicted_display": pred["display"],
                    "resolved_class": resolved_cls,
                    "resolved_display": CLASS_TO_DISPLAY[resolved_cls],
                    "confidence": pred["confidence"],
                    "top_k": pred["top_k"],
                    "crop_32_b64": _encode_png_b64(seg.normalized_crop),
                }
            )

        return {
            "image_size": [img_w, img_h],
            "full_image_size": [full_w, full_h],
            "crop_rect_px": list(crop_rect_px),
            "symbols": symbol_items,
            "raw_expression": "".join(CLASS_TO_DISPLAY[c] for c in raw_classes),
            "display_expression": solve_res.display_expression,
            "sympy_expression": solve_res.sympy_expression,
            "kind": solve_res.kind,
            "result_text": solve_res.result_text,
            "exact_latex": solve_res.exact_latex,
            "decimal_value": solve_res.decimal_value,
            "notes": solve_res.notes or [],
            "error": solve_res.error,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
