"""Shared image preprocessing for BOTH training and live inference.

Lesson note — Avoiding Train/Serve Skew:
    One of the most common bugs in real-world ML is preprocessing training images
    one way and live user images another way. Putting normalization in one shared
    module guarantees our CNN sees the exact same distribution at inference time
    that it saw during training.

    Also notice we preserve aspect ratio instead of stretching crops to 32x32:
    a minus sign '-' (wide & flat) or a '1' (tall & skinny) keeps its true shape!
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

IMG_SIZE: int = 32       # Final CNN input size (32 x 32 pixels)
INNER_SIZE: int = 24     # Max width/height of the symbol inside the 32x32 frame (4px margin)
TARGET_STROKE_PX: float = 2.3  # Target stroke width in final 32x32 image (matches MNIST feel)


def estimate_stroke_width(binary_mask: np.ndarray) -> float:
    """Estimate average stroke thickness in pixels using the distance transform."""
    # Pad with background so a crop that is ink edge-to-edge still has a boundary to measure
    # from (otherwise the distance transform returns ~FLT_MAX and the width overflows to inf).
    mask = cv2.copyMakeBorder((binary_mask > 0).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    fg = dist[dist > 0]
    if fg.size == 0:
        return 1.0
    # Distance transform gives radius (half-width), so multiply by ~2.0
    return float(np.percentile(fg, 75) * 2.0)


def normalize_symbol_crop(
    crop: np.ndarray,
    normalize_stroke: bool = True,
    pad_to_size: int = IMG_SIZE,
    inner_size: int = INNER_SIZE,
) -> np.ndarray:
    """Convert a white-on-black grayscale crop into a clean 32x32 uint8 tile.

    Steps:
        1. Trim empty black border tightly around the ink.
        2. If the crop is large and strokes would shrink too thin (< 1.7px in 32x32),
           gently dilate BEFORE shrinking so thin mouse/pen strokes don't vanish.
        3. Scale preserving aspect ratio so max(width, height) == inner_size.
        4. Center inside a (pad_to_size x pad_to_size) canvas and stretch contrast
           so bright ink reaches 255.
    """
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    img = crop.astype(np.float32)
    max_val = float(img.max())
    if max_val <= 1e-6:
        return np.zeros((pad_to_size, pad_to_size), dtype=np.uint8)

    # Normalize intensity to [0, 255] before thresholding empty borders
    img = (img / max_val) * 255.0

    # 1. Trim empty margins tightly around the foreground ink
    ys, xs = np.where(img > 15.0)
    if ys.size == 0 or xs.size == 0:
        return np.zeros((pad_to_size, pad_to_size), dtype=np.uint8)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    tight = img[y0:y1, x0:x1]

    h, w = tight.shape
    scale = inner_size / float(max(h, w))

    # 2. Adaptive stroke normalization for large/thin drawings (e.g. from web canvas)
    if normalize_stroke and max(h, w) > inner_size * 1.4:
        stroke_w = estimate_stroke_width(tight > 40.0)
        projected_w = stroke_w * scale
        if projected_w < 1.85:
            # Compute how many pixels to dilate in original resolution
            needed_px = (TARGET_STROKE_PX - projected_w) / max(scale, 1e-4)
            k = max(3, int(round(needed_px)) | 1)  # odd kernel size >= 3
            k = min(k, max(3, int(min(h, w) * 0.25) | 1))
            pad = k // 2 + 1
            padded = cv2.copyMakeBorder(
                tight, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0
            )
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            tight = cv2.dilate(padded, kernel, iterations=1)
            # Re-trim tightly after dilation
            ys, xs = np.where(tight > 15.0)
            tight = tight[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
            h, w = tight.shape
            scale = inner_size / float(max(h, w))

    # 3. Aspect-ratio-preserving resize
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(tight, (new_w, new_h), interpolation=interp)

    # Slight smoothing when heavily upscaled so pixels look natural
    if scale > 1.8 and min(new_w, new_h) >= 3:
        resized = cv2.GaussianBlur(resized, (3, 3), 0.5)

    # 4. Center inside the 32x32 frame
    canvas = np.zeros((pad_to_size, pad_to_size), dtype=np.float32)
    off_y = (pad_to_size - new_h) // 2
    off_x = (pad_to_size - new_w) // 2
    canvas[off_y:off_y + new_h, off_x:off_x + new_w] = resized

    # Contrast stretch using 99th percentile so bright ink reaches 255
    hi = float(np.percentile(canvas[canvas > 10.0], 99)) if np.any(canvas > 10.0) else float(canvas.max())
    if hi > 1e-6:
        canvas = np.clip((canvas / hi) * 255.0, 0.0, 255.0)

    return canvas.astype(np.uint8)


def image_to_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """Convert a 32x32 uint8 image (0..255) into a normalized (1, 32, 32) float tensor in [-1, 1]."""
    arr = img_uint8.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).unsqueeze(0)
