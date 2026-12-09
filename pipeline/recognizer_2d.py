r"""End-to-end Stage 2 2D Vision-to-LaTeX recognizer and SymPy solver wrapper."""

from __future__ import annotations

import base64
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ml.finetune_state import file_stamp, read_finetune_state, select_checkpoint
from ml_stage2.model import Math2DTransformer
from ml_stage2.preprocess_2d import IMG_H, IMG_W, image_2d_to_tensor, normalize_2d_expression
from ml_stage2.train import STAGE2_CKPT_PATH, STAGE2_FINETUNED_CKPT_PATH
from ml_stage2.vocab import VOCAB, decode_ids, tokens_to_latex
from pipeline.checkpoints import check_not_lfs_pointer
from pipeline.safe_solve import solve_latex_safe as solve_latex
from pipeline.segmenter import _estimate_line_slope, _filter_distant_stray_clusters, extract_ink_image


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _clean_and_deskew_ink(
    ink: np.ndarray,
    binary: np.ndarray,
    effective_mode: str,
    crop_box: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Remove border clutter/smudges on uncropped photos and mildly deskew tilted lines."""
    img_h, img_w = binary.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return ink

    min_area = min(20, max(6, int((img_w * img_h) * 0.000012)))
    auto_filter = effective_mode == "photo" and crop_box is None
    groups: list[dict] = []
    border_exclusions: list[tuple[int, int, int, int]] = []

    for comp_id in range(1, num_labels):
        x = int(stats[comp_id, cv2.CC_STAT_LEFT])
        y = int(stats[comp_id, cv2.CC_STAT_TOP])
        w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
        h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[comp_id, cv2.CC_STAT_AREA])

        if area < min_area or max(w, h) < 4:
            continue
        if w > img_w * 0.95 and h > img_h * 0.95:
            continue
        if auto_filter and (x <= 4 or y <= 4 or (x + w) >= img_w - 4 or (y + h) >= img_h - 4):
            if max(w, h) >= 24:
                border_exclusions.append((x - 18, y - 18, x + w + 18, y + h + 18))
            continue

        groups.append({"x0": x, "y0": y, "x1": x + w, "y1": y + h, "ids": [comp_id]})

    if auto_filter and border_exclusions and groups:
        groups = [
            g
            for g in groups
            if not any(
                ex0 <= 0.5 * (g["x0"] + g["x1"]) <= ex2 and ey0 <= 0.5 * (g["y0"] + g["y1"]) <= ey2
                for (ex0, ey0, ex2, ey2) in border_exclusions
            )
        ]

    if not groups:
        return ink

    heights = sorted(g["y1"] - g["y0"] for g in groups)
    ref_height = max(16.0, float(np.median(heights[len(heights) // 2 :])))

    if auto_filter:
        # Preserve wide fraction bars / sqrt roofs; drop giant chunky non-math objects (rulers, pens)
        groups = [
            g
            for g in groups
            if not ((g["x1"] - g["x0"]) > 5.5 * ref_height and (g["y1"] - g["y0"]) > 3.5 * ref_height)
        ]
        if groups:
            groups = _filter_distant_stray_clusters(groups, ref_height)

    # Drop tiny isolated specks floating far above/below the expression on photos
    # (preserves decimal points, \cdot, and division dots near neighboring characters)
    if effective_mode == "photo" and len(groups) >= 4:
        filtered: list[dict] = []
        for idx, g in enumerate(groups):
            gw = g["x1"] - g["x0"]
            gh = g["y1"] - g["y0"]
            if max(gw, gh) < 0.24 * ref_height:
                min_vgap = min(
                    max(0, max(g["y0"], other["y0"]) - min(g["y1"], other["y1"]))
                    for j, other in enumerate(groups)
                    if j != idx
                )
                if min_vgap > 0.65 * ref_height:
                    continue
            filtered.append(g)
        if filtered:
            groups = filtered

    if not groups:
        return ink

    keep_ids = [cid for g in groups for cid in g["ids"]]
    clean_mask = np.isin(labels, keep_ids)
    ink_clean = np.where(clean_mask, ink, 0).astype(np.uint8)

    theta = _estimate_line_slope(groups, ref_height)
    tilt_deg = math.degrees(theta)
    if abs(tilt_deg) >= 3.0:
        ys, xs = np.where(ink_clean > 15)
        if len(xs) > 0:
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            crop = ink_clean[y0:y1, x0:x1]
            pad = max(16, int(0.25 * max(crop.shape)))
            padded = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            ph, pw = padded.shape
            rot_m = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), tilt_deg, 1.0)
            ink_clean = cv2.warpAffine(padded, rot_m, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=0)

    return ink_clean


class MathRecognizer2D:
    """Thread-safe Stage 2 Vision-to-LaTeX Transformer inference wrapper."""

    def __init__(self, checkpoint_path: Path | None = None):
        # None = prefer fine-tuned weights when present, else the pretrained base (re-checked on every reload).
        self._explicit_path = checkpoint_path
        self.checkpoint_path = checkpoint_path or STAGE2_CKPT_PATH
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Math2DTransformer | None = None
        self.loaded = False
        self.finetune_runs = 0  # fine-tune runs behind the weights in memory (0 = pretrained base)
        self._seen: tuple | None = None
        self.reload()

    def _preferred_path(self) -> Path:
        if self._explicit_path is not None:
            return self._explicit_path
        # Fine-tuned weights only if they were made from the current base checkpoint.
        return select_checkpoint(STAGE2_CKPT_PATH, STAGE2_FINETUNED_CKPT_PATH)

    def _disk_state(self) -> tuple:
        """Which file should be served, and the (size, mtime) of it and of the base checkpoint."""
        path = self._preferred_path()
        return path, file_stamp(path), file_stamp(STAGE2_CKPT_PATH)

    def needs_reload(self) -> bool:
        """True if the files on disk changed since the last (re)load, or nothing is loaded.

        Compares against what the last reload *looked at*, so a fine-tune that could not be loaded
        is not retried on every call; it is retried once the file changes.
        """
        return not self.loaded or self._disk_state() != self._seen

    def _load(self, path: Path) -> Math2DTransformer | None:
        if not path.exists():
            return None
        check_not_lfs_pointer(path)
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        model = Math2DTransformer(
            vocab_size=len(ckpt.get("vocab", VOCAB)),
            d_model=int(ckpt.get("d_model", 256)),
            nhead=int(ckpt.get("nhead", 8)),
            num_decoder_layers=int(ckpt.get("num_decoder_layers", 3)),
            dim_feedforward=int(ckpt.get("dim_feedforward", 768)),
            grid_width=int(ckpt.get("grid_width", 24)),
        ).to(self.device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        # Warm up CUDA encoder + decoder kernels so the first user request is fast
        with torch.no_grad():
            dummy = torch.zeros(1, 1, IMG_H, IMG_W, device=self.device)
            _ = model.decode_greedy_batch(dummy, max_len=4)
        return model

    def _try_load(self, path: Path) -> Math2DTransformer | None:
        try:
            return self._load(path)
        except Exception as exc:  # noqa: BLE001 - a corrupt/incompatible file must not take the app down
            print(f"[recognizer_2d] Could not load {path.name}: {exc}", file=sys.stderr)
            return None

    def reload(self) -> bool:
        self._seen = self._disk_state()
        path = self._seen[0]
        model = self._try_load(path)
        if model is None and self._explicit_path is None and path != STAGE2_CKPT_PATH:
            print(f"[recognizer_2d] Falling back to the base checkpoint {STAGE2_CKPT_PATH.name}.", file=sys.stderr)
            path = STAGE2_CKPT_PATH
            model = self._try_load(path)
        if model is None and self.model is not None and self.checkpoint_path == path:
            return self.loaded  # the file is unreadable right now (e.g. mid-write): keep serving what we have
        state = read_finetune_state(path) if model is not None and path == STAGE2_FINETUNED_CKPT_PATH else None
        self.checkpoint_path = path
        self.finetune_runs = int((state or {}).get("runs", 0))
        self.model = model
        self.loaded = model is not None
        return self.loaded

    def recognize_array(self, norm_2d: np.ndarray, beam_width: int = 4) -> tuple[str, list[dict], float]:
        """Run beam-search inference directly on an already normalized (96, 384) uint8 image."""
        if not self.loaded or self.model is None:
            raise RuntimeError("Stage 2 model checkpoint is not trained yet.")
        tensor = image_2d_to_tensor(norm_2d).unsqueeze(0).to(self.device)
        with torch.no_grad():
            token_ids, token_confs, step_top_k = self.model.decode_beam(
                tensor, beam_width=beam_width, max_len=64
            )
        tokens = decode_ids(token_ids)
        latex = tokens_to_latex(tokens)
        details = [
            {
                "index": idx,
                "token": tok,
                "confidence": round(float(conf), 4),
                "top_k": top3,
            }
            for idx, (tok, conf, top3) in enumerate(zip(tokens, token_confs, step_top_k))
        ]
        avg_conf = round(float(np.mean(token_confs)), 4) if token_confs else 0.0
        return latex, details, avg_conf

    def recognize(
        self,
        image_bytes: bytes,
        source_mode: str = "auto",
        crop_box: tuple[float, float, float, float] | None = None,
        beam_width: int = 4,
    ) -> dict:
        if not self.loaded or self.model is None:
            raise RuntimeError("Stage 2 model checkpoint is not trained yet.")

        t0 = time.perf_counter()
        ink, binary, full_size, crop_rect_px, effective_mode = extract_ink_image(
            image_bytes, source_mode=source_mode, crop_box=crop_box, adaptive_c=10
        )
        img_h, img_w = binary.shape[:2]

        if not np.any(binary > 0):
            return {
                "engine": "stage2_transformer",
                "latex": "",
                "tokens": [],
                "avg_confidence": 0.0,
                "normalized_2d_b64": "",
                "display_expression": "",
                "sympy_expression": "",
                "kind": "empty",
                "result_text": "—",
                "result_latex": "",
                "decimal_value": None,
                "notes": ["No ink detected. Draw an expression or upload a clearer photo."],
                "error": None,
                "image_size": [img_w, img_h],
                "full_image_size": [full_size[0], full_size[1]],
                "crop_rect_px": list(crop_rect_px),
                "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        ink_clean = _clean_and_deskew_ink(ink, binary, effective_mode, crop_box)
        norm_2d = normalize_2d_expression(ink_clean)
        latex, token_details, avg_conf = self.recognize_array(norm_2d, beam_width=beam_width)
        solve_res = solve_latex(latex)

        return {
            "engine": "stage2_transformer",
            "latex": latex,
            "tokens": token_details,
            "avg_confidence": avg_conf,
            "normalized_2d_b64": _encode_png_b64(norm_2d),
            "display_expression": latex,
            "sympy_expression": solve_res.sympy_expression,
            "kind": solve_res.kind,
            "result_text": solve_res.result_text,
            "result_latex": solve_res.result_latex,
            "decimal_value": solve_res.decimal_value,
            "notes": solve_res.notes or [],
            "error": solve_res.error,
            "image_size": [img_w, img_h],
            "full_image_size": [full_size[0], full_size[1]],
            "crop_rect_px": list(crop_rect_px),
            "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
