"""End-to-end handwritten math recognizer tying together OpenCV, PyTorch CNN, TTA, and SymPy."""

from __future__ import annotations

import base64
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ml.classes import CLASS_TO_DISPLAY, CLASSES, IDX_TO_CLASS, NOISE_CLASS, NUM_CLASSES
from ml.model import MathSymbolCNN
from ml.preprocess import IMG_SIZE, image_to_tensor
from ml.train import MODEL_PATH
from pipeline.segmenter import SegmentedSymbol, segment_expression
from pipeline.solver import TokenSpec, beam_decode_line, detect_superscripts, solve_symbol_sequence


def _encode_png_b64(gray_uint8: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", gray_uint8)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _make_tta_views(img_uint8: np.ndarray) -> list[np.ndarray]:
    """Generate 5 subtle Test-Time Augmentation views (orig, +/-4 deg, 0.93x/1.07x scale)."""
    c = IMG_SIZE / 2.0
    views = [img_uint8]
    for angle, scale in ((4.0, 1.0), (-4.0, 1.0), (0.0, 0.93), (0.0, 1.07)):
        M = cv2.getRotationMatrix2D((c, c), angle, scale)
        warped = cv2.warpAffine(
            img_uint8, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderValue=0
        )
        views.append(warped)
    return views


class MathRecognizer:
    """Thread-safe wrapper around MathSymbolCNN with hot-reload, temperature calibration, and TTA."""

    def __init__(self, checkpoint_path: Path = MODEL_PATH):
        self.checkpoint_path = checkpoint_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        self.model = MathSymbolCNN(num_classes=NUM_CLASSES).to(self.device)
        self.temperature: float = 1.0
        self.loaded = False
        self.reload()

    def reload(self) -> bool:
        """Load (or hot-reload) weights and calibration temperature from disk."""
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
            self.temperature = float(ckpt.get("temperature", 1.0))
            self.model.eval()
            # Warm up CUDA/cuDNN kernels once so the user's very first recognition is fast
            with torch.no_grad():
                _ = self.model(torch.zeros(1, 1, IMG_SIZE, IMG_SIZE, device=self.device))
            self.loaded = True
            return True

    @torch.no_grad()
    def classify_crops(
        self,
        crops: list[np.ndarray],
        top_k: int = 3,
        use_tta: bool = True,
    ) -> list[dict]:
        """Run batched CNN classification with optional 5-view TTA and temperature calibration."""
        if not crops:
            return []
        if not self.loaded:
            raise RuntimeError(
                f"Model weights not found at {self.checkpoint_path}. Run `python -m ml.train` first."
            )

        n = len(crops)
        if use_tta:
            all_views = [v for c in crops for v in _make_tta_views(c)]
            n_views = 5
        else:
            all_views = crops
            n_views = 1

        batch = torch.stack([image_to_tensor(v) for v in all_views], dim=0).to(self.device)
        temp = max(self.temperature, 0.1)
        with self._lock:
            logits = self.model(batch) / temp
            probs = torch.softmax(logits, dim=1).view(n, n_views, NUM_CLASSES).mean(dim=1).cpu().numpy()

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
        """Full pipeline: segment -> TTA CNN -> noise rejection -> superscripts -> beam search -> SymPy."""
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
                "temperature": round(self.temperature, 3),
                "tta_views": 5,
                "rejected_noise": 0,
                "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        preds = self.classify_crops([s.normalized_crop for s in symbols], top_k=3, use_tta=True)

        # Reject high-confidence non-math noise regions automatically (unless manual overrides given)
        rejected_noise = 0
        if class_overrides is None:
            kept_symbols: list[SegmentedSymbol] = []
            kept_preds: list[dict] = []
            for seg, pred in zip(symbols, preds):
                if pred["class_name"] == NOISE_CLASS and pred["confidence"] >= 0.55:
                    rejected_noise += 1
                    continue
                kept_symbols.append(seg)
                kept_preds.append(pred)
            symbols = kept_symbols
            preds = kept_preds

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
                "notes": [f"Filtered {rejected_noise} non-math noise region(s)."] if rejected_noise else [],
                "error": None,
                "temperature": round(self.temperature, 3),
                "tta_views": 5,
                "rejected_noise": rejected_noise,
                "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        raw_classes = [p["class_name"] for p in preds]
        if class_overrides:
            for idx, override_cls in class_overrides.items():
                if 0 <= idx < len(raw_classes) and override_cls in CLASSES:
                    raw_classes[idx] = override_cls

        line_indices = [s.line_index for s in symbols]
        deskew_rects = [s.deskew_rect for s in symbols]
        sup_flags = detect_superscripts(raw_classes, deskew_rects, line_indices)

        # Syntax-guided top-k beam search per line when no manual overrides were forced
        beam_notes: list[str] = []
        if class_overrides is None:
            line_groups: dict[int, list[int]] = {}
            for i, l_idx in enumerate(line_indices):
                line_groups.setdefault(l_idx, []).append(i)
            for pos_in_doc, (l_idx, idxs) in enumerate(line_groups.items()):
                l_top_k = [preds[i]["top_k"] for i in idxs]
                l_sups = [sup_flags[i] for i in idxs]
                best_cls, b_notes = beam_decode_line(
                    l_top_k,
                    l_sups,
                    is_continuation_line=(pos_in_doc > 0),
                )
                for i, bc in zip(idxs, best_cls):
                    raw_classes[i] = bc
                beam_notes.extend(b_notes)

        token_specs = [
            TokenSpec(class_name=cls, line_index=line_idx, is_superscript=is_sup)
            for cls, line_idx, is_sup in zip(raw_classes, line_indices, sup_flags)
        ]
        solve_res = solve_symbol_sequence(token_specs)

        combined_notes: list[str] = []
        if rejected_noise > 0:
            combined_notes.append(f"Filtered {rejected_noise} non-math noise region(s).")
        combined_notes.extend(beam_notes)
        combined_notes.extend(solve_res.notes or [])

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
            "notes": combined_notes,
            "error": solve_res.error,
            "temperature": round(self.temperature, 3),
            "tta_views": 5,
            "rejected_noise": rejected_noise,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
