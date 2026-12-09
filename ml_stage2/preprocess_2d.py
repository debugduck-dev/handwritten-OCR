"""Shared 96x384 aspect-preserving 2D expression preprocessor for training and live inference."""

from __future__ import annotations

import cv2
import numpy as np
import torch

IMG_H: int = 96
IMG_W: int = 384


def normalize_2d_expression(
    img: np.ndarray,
    pad: int = 6,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Crop tightly around ink, scale aspect-preserving into 96x384, and peak-normalize.

    Both training synthesis and live inference (canvas/photo) call this exact function
    so the CNN+Transformer sees matching stroke brightness, padding, and aspect ratio.
    """
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ys, xs = np.where(img > 15)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((IMG_H, IMG_W), dtype=np.uint8)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = img[y0:y1, x0:x1].astype(np.uint8)
    h, w = crop.shape

    avail_h = max(8, IMG_H - 2 * pad)
    avail_w = max(16, IMG_W - 2 * pad)
    scale = min(avail_h / float(h), avail_w / float(w))

    # Preserve thin ballpoint strokes when heavily downsampling large notebook photos
    if scale < 0.70 and float((crop > 40).mean()) < 0.06:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        crop = cv2.dilate(crop, kernel, iterations=1)

    new_w = max(1, min(avail_w, int(round(w * scale))))
    new_h = max(1, min(avail_h, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    mx = int(resized.max())
    if mx > 0:
        resized = np.clip(resized.astype(np.float32) * (255.0 / mx), 0, 255).astype(np.uint8)

    canvas = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    base_y = (IMG_H - new_h) // 2
    base_x = (IMG_W - new_w) // 2

    if rng is not None:
        max_dx = min(10, base_x)
        max_dy = min(5, base_y)
        if max_dx > 0:
            base_x += int(rng.integers(-max_dx, max_dx + 1))
        if max_dy > 0:
            base_y += int(rng.integers(-max_dy, max_dy + 1))

    base_x = max(0, min(IMG_W - new_w, base_x))
    base_y = max(0, min(IMG_H - new_h, base_y))
    canvas[base_y : base_y + new_h, base_x : base_x + new_w] = resized
    return canvas


def image_2d_to_tensor(img: np.ndarray) -> torch.Tensor:
    """Convert uint8 (96, 384) white-on-black image into normalized (1, 96, 384) float32 tensor in [-1, 1]."""
    arr = img.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).unsqueeze(0)
