"""Dataset pipeline: Real MNIST digits + realistic stroke-simulated math operators.

Lesson note — Data is Half of Machine Learning:
    1. Class Balance: We keep ~5,400 training images per class across all 18 classes
       so the model doesn't get biased toward digits over operators.
    2. Domain Gap: Real drawings on a web canvas have curved strokes, tremor,
       uneven spacing, and varying pen thickness. Instead of pasting crisp computer
       fonts (which fail badly on real handwriting), we synthesize operators with
       jittered Bezier pen strokes and run them through the EXACT same 32x32
       normalization function used at live inference.
    3. Label-Safe Augmentation: During training, we randomly shift, scale, thicken,
       and slightly rotate each image every epoch so the model generalizes instead
       of memorizing pixels. We keep rotation modest (+/- 8 deg) so '+' never
       rotates into 'x'!
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets

from ml.classes import CLASS_TO_IDX, CLASSES, NOISE_CLASS, NUM_CLASSES
from ml.preprocess import IMG_SIZE, image_to_tensor, normalize_symbol_crop

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_PATH = DATA_DIR / "stage1_8_dataset_20cls_32x32.npz"
USER_SAMPLES_DIR = DATA_DIR / "user_samples"
HASYV2_DIR = DATA_DIR / "hasyv2"

# Precomputed pixel coordinate grid for fast elastic deformation in augment_symbol
_GRID_Y, _GRID_X = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)

HASYV2_LATEX_MAP: dict[str, str] = {
    **{str(d): str(d) for d in range(10)},
    "+": "add",
    "-": "sub",
    r"\times": "mul",
    r"\div": "div",
    "(": "lparen",
    ")": "rparen",
    "=": "eq",
    "x": "x",
    "y": "y",
}


# ---------------------------------------------------------------------------
# Realistic human-like stroke rendering for operators & algebraic 'x'
# ---------------------------------------------------------------------------

def _draw_hand_stroke(
    canvas: np.ndarray,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    rng: np.random.Generator,
    thickness: int,
    bend: float = 0.08,
    tremor: float = 0.7,
    ctrl_override: Tuple[float, float] | None = None,
) -> None:
    """Draw a single human-like pen stroke from p0 to p1 using a jittered quadratic Bezier."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy) + 1e-6

    if ctrl_override is not None:
        cx, cy = ctrl_override
    else:
        # Bow the midpoint slightly perpendicular to the stroke direction
        nx, ny = -dy / length, dx / length
        offset = rng.uniform(-bend, bend) * length
        cx = 0.5 * (x0 + x1) + nx * offset + rng.uniform(-1.5, 1.5)
        cy = 0.5 * (y0 + y1) + ny * offset + rng.uniform(-1.5, 1.5)

    n_steps = max(12, int(length / 2.5))
    t = np.linspace(0.0, 1.0, n_steps)
    xs = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
    ys = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1

    # Add smooth low-frequency hand wobble (smoothed random noise)
    if tremor > 0:
        wx = rng.normal(0.0, tremor, size=n_steps)
        wy = rng.normal(0.0, tremor, size=n_steps)
        # Keep endpoints anchored, wobble the middle slightly
        envelope = np.sin(np.pi * t)
        kernel = np.array([0.25, 0.5, 0.25])
        wx = np.convolve(wx, kernel, mode="same") * envelope
        wy = np.convolve(wy, kernel, mode="same") * envelope
        xs = xs + wx
        ys = ys + wy

    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    cv2.polylines(canvas, [pts], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_AA)


def _draw_dot(canvas: np.ndarray, cx: float, cy: float, rng: np.random.Generator, base_r: float) -> None:
    """Draw a handwritten dot (circle, oval, or tiny flick like people actually draw)."""
    style = rng.random()
    if style < 0.72:
        rx = max(2, int(round(base_r * rng.uniform(0.75, 1.35))))
        ry = max(2, int(round(base_r * rng.uniform(0.75, 1.35))))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(
            canvas,
            (int(round(cx)), int(round(cy))),
            (rx, ry),
            angle,
            0,
            360,
            255,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
    else:
        # Quick tiny stroke/flick
        ang = rng.uniform(0, 2 * math.pi)
        half = base_r * rng.uniform(0.8, 1.4)
        p0 = (cx - math.cos(ang) * half, cy - math.sin(ang) * half)
        p1 = (cx + math.cos(ang) * half, cy + math.sin(ang) * half)
        _draw_hand_stroke(canvas, p0, p1, rng, thickness=max(3, int(round(base_r * 1.4))), bend=0.1, tremor=0.3)


def _apply_global_jitter(canvas: np.ndarray, rng: np.random.Generator, max_angle: float = 10.0) -> np.ndarray:
    """Apply realistic slant/shear and mild rotation to a 96x96 stroke canvas."""
    h, w = canvas.shape
    angle = float(rng.uniform(-max_angle, max_angle))
    shear_x = float(rng.uniform(-0.14, 0.14))
    M_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    M_shear = np.array([[1.0, shear_x, -shear_x * h / 2.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    # Combine affine transforms: shear then rotate
    M_rot3 = np.vstack([M_rot, [0, 0, 1]])
    M_sh3 = np.vstack([M_shear, [0, 0, 1]])
    M = (M_rot3 @ M_sh3)[:2, :]

    out = cv2.warpAffine(canvas, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 0.9))
    return out


def synthesize_operator(label: str, rng: np.random.Generator) -> np.ndarray:
    """Synthesize one realistic handwritten operator/variable as a normalized 32x32 uint8 image."""
    size = 96
    c = size / 2.0
    canvas = np.zeros((size, size), dtype=np.uint8)
    thickness = int(rng.integers(3, 10))

    if label == "add":  # +
        half_w = rng.uniform(22, 34)
        half_h = rng.uniform(22, 34)
        cx = c + rng.uniform(-4, 4)
        cy = c + rng.uniform(-4, 4)
        # Horizontal bar
        _draw_hand_stroke(
            canvas,
            (cx - half_w, cy + rng.uniform(-3, 3)),
            (cx + half_w, cy + rng.uniform(-3, 3)),
            rng,
            thickness,
            bend=0.07,
        )
        # Vertical bar
        _draw_hand_stroke(
            canvas,
            (cx + rng.uniform(-3, 3), cy - half_h),
            (cx + rng.uniform(-3, 3), cy + half_h),
            rng,
            thickness,
            bend=0.07,
        )
        canvas = _apply_global_jitter(canvas, rng, max_angle=11.0)

    elif label == "sub":  # -
        half_w = rng.uniform(10, 36)
        thick_sub = int(rng.integers(4, 16))
        _draw_hand_stroke(
            canvas,
            (c - half_w, c + rng.uniform(-4, 4)),
            (c + half_w, c + rng.uniform(-4, 4)),
            rng,
            thick_sub,
            bend=0.09,
        )
        canvas = _apply_global_jitter(canvas, rng, max_angle=22.0)

    elif label == "mul":  # × (mostly diagonal cross, plus occasional '*' asterisk)
        half_w = rng.uniform(20, 31)
        half_h = rng.uniform(20, 31)
        cx = c + rng.uniform(-3, 3)
        cy = c + rng.uniform(-3, 3)
        # Diagonal 1 (\)
        _draw_hand_stroke(
            canvas,
            (cx - half_w, cy - half_h + rng.uniform(-4, 4)),
            (cx + half_w, cy + half_h + rng.uniform(-4, 4)),
            rng,
            thickness,
            bend=0.07,
        )
        # Diagonal 2 (/)
        _draw_hand_stroke(
            canvas,
            (cx + half_w, cy - half_h + rng.uniform(-4, 4)),
            (cx - half_w, cy + half_h + rng.uniform(-4, 4)),
            rng,
            thickness,
            bend=0.07,
        )
        # 12% of the time add a 3rd stroke so '*' style multiply also works
        if rng.random() < 0.12:
            if rng.random() < 0.5:
                _draw_hand_stroke(
                    canvas, (cx - half_w * 1.05, cy), (cx + half_w * 1.05, cy), rng, thickness, bend=0.05
                )
            else:
                _draw_hand_stroke(
                    canvas, (cx, cy - half_h * 1.05), (cx, cy + half_h * 1.05), rng, thickness, bend=0.05
                )
        canvas = _apply_global_jitter(canvas, rng, max_angle=11.0)

    elif label == "div":  # ÷
        half_w = rng.uniform(23, 35)
        cy = c + rng.uniform(-3, 3)
        _draw_hand_stroke(
            canvas,
            (c - half_w, cy + rng.uniform(-2.5, 2.5)),
            (c + half_w, cy + rng.uniform(-2.5, 2.5)),
            rng,
            thickness,
            bend=0.07,
        )
        dot_gap_top = rng.uniform(14, 27)
        dot_gap_bot = rng.uniform(14, 27)
        dot_r = rng.uniform(4.2, 8.2)
        _draw_dot(canvas, c + rng.uniform(-5, 5), cy - dot_gap_top, rng, dot_r)
        _draw_dot(canvas, c + rng.uniform(-5, 5), cy + dot_gap_bot, rng, dot_r)
        canvas = _apply_global_jitter(canvas, rng, max_angle=9.0)

    elif label == "lparen":  # (
        half_h = rng.uniform(27, 37)
        bow = rng.uniform(11, 24)
        cx = c + rng.uniform(-3, 3)
        p0 = (cx + bow * rng.uniform(0.45, 0.85), c - half_h)
        p1 = (cx + bow * rng.uniform(0.45, 0.85), c + half_h)
        ctrl = (cx - bow * rng.uniform(0.9, 1.35), c + rng.uniform(-5, 5))
        _draw_hand_stroke(canvas, p0, p1, rng, thickness, ctrl_override=ctrl, tremor=0.6)
        canvas = _apply_global_jitter(canvas, rng, max_angle=10.0)

    elif label == "rparen":  # )
        half_h = rng.uniform(27, 37)
        bow = rng.uniform(11, 24)
        cx = c + rng.uniform(-3, 3)
        p0 = (cx - bow * rng.uniform(0.45, 0.85), c - half_h)
        p1 = (cx - bow * rng.uniform(0.45, 0.85), c + half_h)
        ctrl = (cx + bow * rng.uniform(0.9, 1.35), c + rng.uniform(-5, 5))
        _draw_hand_stroke(canvas, p0, p1, rng, thickness, ctrl_override=ctrl, tremor=0.6)
        canvas = _apply_global_jitter(canvas, rng, max_angle=10.0)

    elif label == "eq":  # =
        half_w1 = rng.uniform(21, 35)
        half_w2 = half_w1 * rng.uniform(0.82, 1.15)
        gap = rng.uniform(12, 34)  # wide range of spacing between the two bars!
        shift_x = rng.uniform(-4, 4)
        thick_eq = int(rng.integers(3, 9))
        _draw_hand_stroke(
            canvas,
            (c - half_w1, c - gap / 2.0 + rng.uniform(-2, 2)),
            (c + half_w1, c - gap / 2.0 + rng.uniform(-2, 2)),
            rng,
            thick_eq,
            bend=0.07,
        )
        _draw_hand_stroke(
            canvas,
            (c + shift_x - half_w2, c + gap / 2.0 + rng.uniform(-2, 2)),
            (c + shift_x + half_w2, c + gap / 2.0 + rng.uniform(-2, 2)),
            rng,
            thick_eq,
            bend=0.07,
        )
        canvas = _apply_global_jitter(canvas, rng, max_angle=20.0)

    elif label == "x":  # algebraic variable x (cursive )( style + hooked diagonal styles)
        style = rng.random()
        half_w = rng.uniform(20, 29)
        half_h = rng.uniform(22, 31)
        if style < 0.65:
            # Classic handwritten math 'x': two curved arcs meeting/kissing at center c.
            # For quadratic Bezier with x0=x1=c-w, apex at t=0.5 is 0.5*(c-w) + 0.5*ctrl_x.
            # Setting ctrl_x = c + w + 2*overlap places the apex right at c + overlap!
            overlap = rng.uniform(0.0, 5.5)
            wl = half_w * rng.uniform(0.80, 1.05)
            wr = half_w * rng.uniform(0.80, 1.05)
            hl = half_h * rng.uniform(0.82, 1.05)
            hr = half_h * rng.uniform(0.82, 1.05)
            # Left arc (opens left, apex kisses center)
            p0 = (c - wl, c - hl)
            p1 = (c - wl, c + hl)
            ctrl_l = (c + wl + 2.0 * overlap, c + rng.uniform(-4, 4))
            _draw_hand_stroke(canvas, p0, p1, rng, thickness, ctrl_override=ctrl_l, tremor=0.55)
            # Right arc (opens right, apex kisses center)
            q0 = (c + wr, c - hr)
            q1 = (c + wr, c + hr)
            ctrl_r = (c - wr - 2.0 * overlap, c + rng.uniform(-4, 4))
            _draw_hand_stroke(canvas, q0, q1, rng, thickness, ctrl_override=ctrl_r, tremor=0.55)
        else:
            # Hooked script diagonal x (S-like main stroke + crossed stroke with hooks)
            pts1 = np.array([
                [c - half_w * 1.05, c - half_h * 0.65],
                [c - half_w * 0.55, c - half_h * 0.98],
                [c + rng.uniform(-3, 3), c + rng.uniform(-3, 3)],
                [c + half_w * 0.55, c + half_h * 0.98],
                [c + half_w * 1.05, c + half_h * 0.65],
            ], dtype=np.float32)
            # Smoothly interpolate polyline with small jitter
            t_in = np.linspace(0, 1, len(pts1))
            t_out = np.linspace(0, 1, 24)
            xs = np.interp(t_out, t_in, pts1[:, 0]) + rng.normal(0, 0.5, 24)
            ys = np.interp(t_out, t_in, pts1[:, 1]) + rng.normal(0, 0.5, 24)
            cv2.polylines(
                canvas,
                [np.stack([xs, ys], axis=1).astype(np.int32)],
                False,
                255,
                thickness,
                cv2.LINE_AA,
            )
            # Second diagonal with subtle end curl
            _draw_hand_stroke(
                canvas,
                (c + half_w * 0.85, c - half_h * 0.85),
                (c - half_w * 0.85, c + half_h * 0.85),
                rng,
                thickness,
                bend=0.14,
            )
        canvas = _apply_global_jitter(canvas, rng, max_angle=15.0)

    elif label == "y":  # algebraic variable y (narrow tall U-cup + vertical descender, wide cup, V-tail, looped)
        style = rng.random()
        tail_bot_y = c + rng.uniform(26, 36)

        if style < 0.50:
            # Style 1: Narrow tall U-cup + vertical-right descender curving gently left at bottom tip
            half_w = rng.uniform(11, 20)
            top_y = c - rng.uniform(28, 35)
            cup_bot_y = c - rng.uniform(-3, 9)
            x_left = c - half_w * rng.uniform(0.85, 1.05)
            x_right = c + half_w * rng.uniform(0.75, 1.05)
            ctrl_y = 2.0 * cup_bot_y - top_y + rng.uniform(-2, 4)
            _draw_hand_stroke(
                canvas,
                (x_left, top_y + rng.uniform(-2, 2)),
                (x_right, top_y + rng.uniform(-2, 3)),
                rng,
                thickness,
                ctrl_override=(c - rng.uniform(-3, 4), ctrl_y),
                tremor=0.5,
            )
            tail_end_x = c - rng.uniform(-3, half_w * 0.95)
            _draw_hand_stroke(
                canvas,
                (x_right, top_y + rng.uniform(-1, 4)),
                (tail_end_x, tail_bot_y),
                rng,
                thickness,
                ctrl_override=(x_right + rng.uniform(-2, 4), c + rng.uniform(12, 24)),
                tremor=0.5,
            )
        elif style < 0.75:
            # Style 2: Classic wider U-cup + swept left tail
            half_w = rng.uniform(16, 25)
            top_y = c - rng.uniform(26, 33)
            cup_bot_y = c + rng.uniform(1, 9)
            x_left = c - half_w * rng.uniform(0.85, 1.1)
            x_right = c + half_w * rng.uniform(0.75, 1.05)
            _draw_hand_stroke(
                canvas,
                (x_left, top_y + rng.uniform(-2, 3)),
                (x_right, top_y + rng.uniform(-2, 4)),
                rng,
                thickness,
                ctrl_override=(c - rng.uniform(-3, 5), cup_bot_y + rng.uniform(10, 17)),
                tremor=0.55,
            )
            tail_end_x = c - half_w * rng.uniform(0.3, 1.0)
            _draw_hand_stroke(
                canvas,
                (x_right, top_y + rng.uniform(-1, 5)),
                (tail_end_x, tail_bot_y),
                rng,
                thickness,
                ctrl_override=(x_right + rng.uniform(-5, 4), c + rng.uniform(12, 22)),
                tremor=0.55,
            )
        elif style < 0.90:
            # Style 3: Two-stroke V / curved y
            half_w = rng.uniform(13, 24)
            top_y = c - rng.uniform(26, 33)
            x_left = c - half_w * rng.uniform(0.8, 1.1)
            x_right = c + half_w * rng.uniform(0.8, 1.1)
            mid_x = c + rng.uniform(-4, 4)
            mid_y = c + rng.uniform(-2, 8)
            _draw_hand_stroke(
                canvas,
                (x_left, top_y + rng.uniform(-2, 3)),
                (mid_x, mid_y),
                rng,
                thickness,
                bend=0.14,
                tremor=0.55,
            )
            tail_end_x = c - half_w * rng.uniform(0.55, 1.1)
            _draw_hand_stroke(
                canvas,
                (x_right, top_y + rng.uniform(-2, 3)),
                (tail_end_x, tail_bot_y),
                rng,
                thickness,
                bend=0.09,
                tremor=0.55,
            )
        else:
            # Style 4: Looped cursive y (U-cup descending and looping gently back up-left)
            half_w = rng.uniform(15, 24)
            top_y = c - rng.uniform(26, 33)
            cup_bot_y = c + rng.uniform(1, 9)
            x_left = c - half_w * rng.uniform(0.8, 1.05)
            x_right = c + half_w * rng.uniform(0.7, 1.0)
            _draw_hand_stroke(
                canvas,
                (x_left, top_y + rng.uniform(-2, 3)),
                (x_right, top_y + rng.uniform(-1, 4)),
                rng,
                thickness,
                ctrl_override=(c, cup_bot_y + rng.uniform(10, 16)),
                tremor=0.5,
            )
            pts_loop = np.array([
                [x_right, top_y + 2],
                [x_right - 2, c + 10],
                [x_right - 6, tail_bot_y - 2],
                [c - half_w * 0.45, tail_bot_y + 2],
                [c - half_w * 0.9, tail_bot_y - 9],
                [c - half_w * 0.35, c + 12],
            ], dtype=np.float32)
            t_in = np.linspace(0, 1, len(pts_loop))
            t_out = np.linspace(0, 1, 28)
            xs = np.interp(t_out, t_in, pts_loop[:, 0]) + rng.normal(0, 0.45, 28)
            ys = np.interp(t_out, t_in, pts_loop[:, 1]) + rng.normal(0, 0.45, 28)
            cv2.polylines(
                canvas,
                [np.stack([xs, ys], axis=1).astype(np.int32)],
                False,
                255,
                thickness,
                cv2.LINE_AA,
            )
        canvas = _apply_global_jitter(canvas, rng, max_angle=16.0)
    else:
        raise ValueError(f"Unsupported operator label: {label}")

    return normalize_symbol_crop(canvas, normalize_stroke=False)


def synthesize_noise(rng: np.random.Generator) -> np.ndarray:
    """Synthesize realistic non-math clutter/smudges/fragments for the 'noise' reject class."""
    size = 96
    canvas = np.zeros((size, size), dtype=np.uint8)
    style = rng.random()

    if style < 0.25:
        # 1. Amorphous smudge / thick irregular filled blobs
        n_blobs = int(rng.integers(2, 6))
        cx, cy = rng.uniform(28, 68), rng.uniform(28, 68)
        for _ in range(n_blobs):
            bx = int(round(cx + rng.uniform(-18, 18)))
            by = int(round(cy + rng.uniform(-18, 18)))
            rx = int(rng.integers(6, 20))
            ry = int(rng.integers(6, 20))
            ang = float(rng.uniform(0, 180))
            cv2.ellipse(canvas, (bx, by), (rx, ry), ang, 0, 360, 255, thickness=-1, lineType=cv2.LINE_AA)
        if rng.random() < 0.5:
            canvas = cv2.GaussianBlur(canvas, (7, 7), rng.uniform(1.0, 2.2))

    elif style < 0.45:
        # 2. Thin ruled-line / notebook-margin streaks (multiple or dashed lines)
        n_lines = int(rng.integers(2, 5))
        base_ang = rng.uniform(-0.35, 0.35)
        for k in range(n_lines):
            y_off = 18 + k * rng.uniform(12, 20)
            p0 = (rng.uniform(4, 22), y_off + math.sin(base_ang) * -20)
            p1 = (rng.uniform(74, 92), y_off + math.sin(base_ang) * 20)
            _draw_hand_stroke(canvas, p0, p1, rng, thickness=int(rng.integers(2, 5)), bend=0.04, tremor=0.35)

    elif style < 0.65:
        # 3. Pen-barrel / corner wedge block touching an edge
        pts = np.array([
            [rng.uniform(5, 30), rng.uniform(5, 30)],
            [rng.uniform(60, 90), rng.uniform(5, 35)],
            [rng.uniform(65, 92), rng.uniform(50, 88)],
            [rng.uniform(8, 35), rng.uniform(45, 85)],
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], 255, lineType=cv2.LINE_AA)

    elif style < 0.85:
        # 4. Tangled random scribble loops & multi-dot dust clusters
        if rng.random() < 0.6:
            pts = []
            x, y = rng.uniform(24, 72), rng.uniform(24, 72)
            for _ in range(int(rng.integers(6, 13))):
                x = float(np.clip(x + rng.uniform(-22, 22), 8, 88))
                y = float(np.clip(y + rng.uniform(-22, 22), 8, 88))
                pts.append([int(round(x)), int(round(y))])
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, 255, int(rng.integers(3, 8)), cv2.LINE_AA)
        else:
            for _ in range(int(rng.integers(5, 14))):
                _draw_dot(canvas, rng.uniform(14, 82), rng.uniform(14, 82), rng, rng.uniform(2.5, 6.0))

    else:
        # 5. Clipped partial corner fragment of a random operator (hard negative)
        op = str(rng.choice(["add", "mul", "div", "eq", "x", "y"]))
        tile = synthesize_operator(op, rng)
        big = cv2.resize(tile, (size, size), interpolation=cv2.INTER_LINEAR)
        # Keep only a small clipped quadrant (at most ~35% of the frame)
        mask = np.zeros_like(big)
        qx0 = int(rng.integers(0, 48))
        qy0 = int(rng.integers(0, 48))
        qx1 = min(size, qx0 + int(rng.integers(24, 44)))
        qy1 = min(size, qy0 + int(rng.integers(24, 44)))
        mask[qy0:qy1, qx0:qx1] = 255
        canvas = cv2.bitwise_and(big, mask)
        if canvas.max() < 60:
            _draw_dot(canvas, 48, 48, rng, rng.uniform(5.0, 9.0))

    return normalize_symbol_crop(canvas, normalize_stroke=False)


def load_hasyv2_by_class() -> dict[str, list[np.ndarray]]:
    """Load real human-drawn 32x32 math symbols from HASYv2 if present on disk."""
    candidates = [
        HASYV2_DIR / "hasy-data-labels.csv",
        HASYV2_DIR / "HASYv2" / "hasy-data-labels.csv",
    ]
    labels_csv = next((p for p in candidates if p.exists()), None)
    if labels_csv is None:
        return {}

    root = labels_csv.parent
    by_class: dict[str, list[np.ndarray]] = {c: [] for c in CLASSES if c != NOISE_CLASS}
    with labels_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cls_name = HASYV2_LATEX_MAP.get(row["latex"].strip())
            if cls_name is None:
                continue
            img_path = root / row["path"].strip()
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            # HASYv2 is black ink on white background; invert so ink is bright on black
            if float(np.median(img)) >= 127.0:
                img = 255 - img
            # Lightly thicken 1px ballpoint-thin strokes before normalizing to 32x32
            if float((img > 40).mean()) < 0.08:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
                img = cv2.dilate(img, k, iterations=1)
            by_class[cls_name].append(normalize_symbol_crop(img, normalize_stroke=False))

    return {k: v for k, v in by_class.items() if v}


# ---------------------------------------------------------------------------
# Building & caching the complete balanced 20-class dataset
# ---------------------------------------------------------------------------

def build_or_load_dataset(
    force_rebuild: bool = False,
    samples_per_operator_train: int = 5400,
    samples_per_operator_val: int = 600,
    samples_per_operator_test: int = 600,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Load MNIST + real HASYv2 symbols + synthetic operators & noise, normalize to 32x32, and cache."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_PATH.exists() and not force_rebuild:
        loaded = np.load(CACHE_PATH)
        return {k: loaded[k] for k in loaded.files}

    print("[dataset] Loading MNIST (downloads ~11 MB on first run)...")
    mnist_train_full = datasets.MNIST(root=str(DATA_DIR / "mnist"), train=True, download=True)
    mnist_test = datasets.MNIST(root=str(DATA_DIR / "mnist"), train=False, download=True)

    hasy_by_cls = load_hasyv2_by_class()
    if hasy_by_cls:
        print(f"[dataset] Loaded real HASYv2 human samples: { {k: len(v) for k, v in hasy_by_cls.items()} }")
    else:
        print("[dataset] HASYv2 not found on disk; building from MNIST + synthetic operators/noise.")

    rng = np.random.default_rng(seed)

    x_tr_list, y_tr_list = [], []
    x_va_list, y_va_list = [], []
    x_te_list, y_te_list, te_real_flags = [], [], []

    train_imgs = mnist_train_full.data.numpy()
    train_lbls = mnist_train_full.targets.numpy()
    test_imgs = mnist_test.data.numpy()
    test_lbls = mnist_test.targets.numpy()

    def _split_real(samples: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        if not samples:
            return [], [], []
        arr = list(samples)
        perm = rng.permutation(len(arr))
        n = len(arr)
        n_te = max(15, int(round(0.125 * n))) if n >= 60 else max(1, int(round(0.125 * n)))
        n_va = max(10, int(round(0.125 * n))) if n >= 60 else max(1, int(round(0.125 * n)))
        n_tr = max(1, n - n_te - n_va)
        tr = [arr[i] for i in perm[:n_tr]]
        va = [arr[i] for i in perm[n_tr : n_tr + n_va]]
        te = [arr[i] for i in perm[n_tr + n_va :]]
        return tr, va, te

    print("[dataset] Normalizing MNIST + HASYv2 digits (0-9) to unified 32x32 format...")
    for digit in range(10):
        idx = np.where(train_lbls == digit)[0]
        rng.shuffle(idx)
        val_n = 600
        val_idx = idx[:val_n]
        tr_idx = idx[val_n:]

        for i in tr_idx:
            x_tr_list.append(normalize_symbol_crop(train_imgs[i], normalize_stroke=False))
            y_tr_list.append(digit)
        for i in val_idx:
            x_va_list.append(normalize_symbol_crop(train_imgs[i], normalize_stroke=False))
            y_va_list.append(digit)

        te_idx = np.where(test_lbls == digit)[0]
        for i in te_idx:
            x_te_list.append(normalize_symbol_crop(test_imgs[i], normalize_stroke=False))
            y_te_list.append(digit)
            te_real_flags.append(True)

        # Also add real HASYv2 digits if present
        h_tr, h_va, h_te = _split_real(hasy_by_cls.get(str(digit), []))
        for img in h_tr:
            x_tr_list.append(img)
            y_tr_list.append(digit)
        for img in h_va:
            x_va_list.append(img)
            y_va_list.append(digit)
        for img in h_te:
            x_te_list.append(img)
            y_te_list.append(digit)
            te_real_flags.append(True)

    # Operators & algebraic variables (mix real HASYv2 + synthetic Bezier strokes)
    operator_names = [c for c in CLASSES if not c.isdigit() and c != NOISE_CLASS]
    print(f"[dataset] Mixing real HASYv2 + synthetic operators {operator_names}...")
    for op in operator_names:
        cls_idx = CLASS_TO_IDX[op]
        h_tr, h_va, h_te = _split_real(hasy_by_cls.get(op, []))

        # Train: oversample real human examples up to min(2400, len(h_tr)*8), top up to 5400
        real_tr_added = 0
        if h_tr:
            target_real = min(2400, len(h_tr) * 8)
            for k in range(target_real):
                x_tr_list.append(h_tr[k % len(h_tr)])
                y_tr_list.append(cls_idx)
            real_tr_added = target_real
        for _ in range(max(0, samples_per_operator_train - real_tr_added)):
            x_tr_list.append(synthesize_operator(op, rng))
            y_tr_list.append(cls_idx)

        # Val: include all real val samples + synthetic top-up
        for img in h_va:
            x_va_list.append(img)
            y_va_list.append(cls_idx)
        for _ in range(max(0, samples_per_operator_val - len(h_va))):
            x_va_list.append(synthesize_operator(op, rng))
            y_va_list.append(cls_idx)

        # Test: include all real test samples (marked is_real_test=True) + synthetic top-up
        for img in h_te:
            x_te_list.append(img)
            y_te_list.append(cls_idx)
            te_real_flags.append(True)
        for _ in range(max(0, samples_per_operator_test - len(h_te))):
            x_te_list.append(synthesize_operator(op, rng))
            y_te_list.append(cls_idx)
            te_real_flags.append(False)

    # 20th class: non-math noise / clutter / smudges
    noise_idx = CLASS_TO_IDX[NOISE_CLASS]
    print("[dataset] Synthesizing non-math clutter samples for 'noise' reject class...")
    for _ in range(samples_per_operator_train):
        x_tr_list.append(synthesize_noise(rng))
        y_tr_list.append(noise_idx)
    for _ in range(samples_per_operator_val):
        x_va_list.append(synthesize_noise(rng))
        y_va_list.append(noise_idx)
    for _ in range(samples_per_operator_test):
        x_te_list.append(synthesize_noise(rng))
        y_te_list.append(noise_idx)
        te_real_flags.append(False)

    # Convert to compact uint8 / int64 arrays & shuffle splits
    def _pack(xs: list[np.ndarray], ys: list[int], flags: list[bool] | None = None):
        x_arr = np.stack(xs, axis=0).astype(np.uint8)
        y_arr = np.array(ys, dtype=np.int64)
        perm = rng.permutation(len(y_arr))
        if flags is not None:
            f_arr = np.array(flags, dtype=bool)[perm]
            return x_arr[perm], y_arr[perm], f_arr
        return x_arr[perm], y_arr[perm]

    x_train, y_train = _pack(x_tr_list, y_tr_list)
    x_val, y_val = _pack(x_va_list, y_va_list)
    x_test, y_test, is_real_test = _pack(x_te_list, y_te_list, te_real_flags)

    print(
        f"[dataset] Ready! Train: {len(y_train):,} | Val: {len(y_val):,} | "
        f"Test: {len(y_test):,} ({int(is_real_test.sum()):,} real human) across {NUM_CLASSES} classes."
    )
    np.savez_compressed(
        CACHE_PATH,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        is_real_test=is_real_test,
    )
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "x_test": x_test,
        "y_test": y_test,
        "is_real_test": is_real_test,
    }


def load_user_samples() -> Tuple[np.ndarray, np.ndarray]:
    """Load all user-corrected handwriting samples saved from the web UI."""
    xs, ys = [], []
    if not USER_SAMPLES_DIR.exists():
        return np.empty((0, IMG_SIZE, IMG_SIZE), dtype=np.uint8), np.empty((0,), dtype=np.int64)

    for class_name, cls_idx in CLASS_TO_IDX.items():
        cls_dir = USER_SAMPLES_DIR / class_name
        if not cls_dir.is_dir():
            continue
        for png_path in sorted(cls_dir.glob("*.png")):
            img = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (IMG_SIZE, IMG_SIZE):
                img = normalize_symbol_crop(img, normalize_stroke=False)
            xs.append(img)
            ys.append(cls_idx)

    if not xs:
        return np.empty((0, IMG_SIZE, IMG_SIZE), dtype=np.uint8), np.empty((0,), dtype=np.int64)
    return np.stack(xs, axis=0).astype(np.uint8), np.array(ys, dtype=np.int64)


# ---------------------------------------------------------------------------
# PyTorch Dataset with on-the-fly data augmentation
# ---------------------------------------------------------------------------

def augment_symbol(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply label-safe random handwriting augmentations to a 32x32 uint8 tile."""
    out = img.copy()

    # 1. Random affine: small rotation (+/-11 deg), scale (0.86..1.12), shift (+/-2.2 px), shear
    angle = float(rng.uniform(-11.0, 11.0))
    scale = float(rng.uniform(0.86, 1.12))
    tx = float(rng.uniform(-2.2, 2.2))
    ty = float(rng.uniform(-2.2, 2.2))
    shear = float(rng.uniform(-0.08, 0.08))

    M_rot = cv2.getRotationMatrix2D((IMG_SIZE / 2.0, IMG_SIZE / 2.0), angle, scale)
    M_rot[0, 2] += tx
    M_rot[1, 2] += ty
    M_rot[0, 1] += shear
    out = cv2.warpAffine(out, M_rot, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderValue=0)

    # 2. Elastic deformation (warps strokes smoothly like natural hand variation)
    if rng.random() < 0.35:
        alpha = float(rng.uniform(2.0, 4.5))
        dx = cv2.GaussianBlur(rng.uniform(-1.0, 1.0, (IMG_SIZE, IMG_SIZE)).astype(np.float32), (9, 9), 4.0) * alpha
        dy = cv2.GaussianBlur(rng.uniform(-1.0, 1.0, (IMG_SIZE, IMG_SIZE)).astype(np.float32), (9, 9), 4.0) * alpha
        out = cv2.remap(
            out,
            (_GRID_X + dx).astype(np.float32),
            (_GRID_Y + dy).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    # 3. Random stroke thickness variation (simulates thin vs thick pens/markers)
    p_morph = rng.random()
    if p_morph < 0.22:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        out = cv2.dilate(out, k, iterations=1)
    elif p_morph < 0.34:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        eroded = cv2.erode(out, k, iterations=1)
        if eroded.max() > 80:  # Never erase a super thin stroke
            out = eroded

    # 4. Random ink-skip erasing (simulates dry ballpoint pen gaps)
    if rng.random() < 0.22:
        ys, xs = np.where(out > 90)
        if ys.size > 8:
            for _ in range(int(rng.integers(1, 3))):
                pick = int(rng.integers(0, ys.size))
                py, px = int(ys[pick]), int(xs[pick])
                ph = int(rng.integers(2, 4))
                pw = int(rng.integers(2, 4))
                y0, y1 = max(0, py - ph // 2), min(IMG_SIZE, py + (ph + 1) // 2)
                x0, x1 = max(0, px - pw // 2), min(IMG_SIZE, px + (pw + 1) // 2)
                patch_f = out[y0:y1, x0:x1].astype(np.float32) * float(rng.uniform(0.0, 0.25))
                out[y0:y1, x0:x1] = np.clip(patch_f, 0.0, 255.0).astype(np.uint8)

    # 5. Mild blur or contrast/noise jitter (helps with phone photos & anti-aliasing)
    if rng.random() < 0.20:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.25, 0.65))
    if rng.random() < 0.25:
        gain = float(rng.uniform(0.85, 1.15))
        noise = rng.normal(0.0, 4.0, size=out.shape)
        out = np.clip(out.astype(np.float32) * gain + noise, 0.0, 255.0).astype(np.uint8)

    return out


class MathSymbolDataset(Dataset):
    """PyTorch Dataset returning (tensor [1, 32, 32], class_idx)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.images = images
        self.labels = labels
        self.augment = augment
        self._rng = np.random.default_rng()

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.images[idx]
        if self.augment:
            img = augment_symbol(img, self._rng)
        return image_to_tensor(img), int(self.labels[idx])


def save_sample_preview(data: dict[str, np.ndarray], out_path: Path | None = None) -> Path:
    """Save a visual grid showing 8 random samples per class so you can inspect the training data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ml.classes import CLASS_TO_DISPLAY

    out_path = out_path or (DATA_DIR / "sample_grid.png")
    x_tr, y_tr = data["x_train"], data["y_train"]

    cols = 8
    fig, axes = plt.subplots(NUM_CLASSES, cols, figsize=(cols * 1.1, NUM_CLASSES * 0.95))
    for r, cls_name in enumerate(CLASSES):
        idxs = np.where(y_tr == r)[0][:cols]
        for c_i in range(cols):
            ax = axes[r, c_i]
            ax.imshow(x_tr[idxs[c_i]], cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
            if c_i == 0:
                ax.set_title(f"{CLASS_TO_DISPLAY[cls_name]} ({cls_name})", fontsize=9, loc="left")

    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    ds = build_or_load_dataset()
    grid_path = save_sample_preview(ds)
    print(f"[dataset] Saved visual inspection grid to: {grid_path}")
