r"""Leak-free 2D handwritten math expression synthesizer and PyTorch Datasets for Stage 2.

Lesson note — How Stage 2 Learns 2D Structure Without Cheating:
    1. Leak-Free Splits: MNIST and HASYv2 glyphs are strictly partitioned into
       disjoint train / val / test pools BEFORE compositing any 2D expressions,
       so a test digit or symbol was never seen during training.
    2. True 2D Layouts: Instead of cropping 1D tiles, we compose recursive
       bounding boxes with baselines, superscripts (x^{2}), hand-drawn stacked
       fraction bars (\frac{a}{b}), spanning square-root roofs (\sqrt{...}),
       and ~15% touching/overlapping characters.
    3. Shared Normalization: Every training, validation, test, and live UI image
       flows through normalize_2d_expression() -> (96, 384).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets

from ml.dataset import DATA_DIR, HASYV2_DIR, _draw_dot, _draw_hand_stroke
from ml_stage2.preprocess_2d import IMG_H, IMG_W, image_2d_to_tensor, normalize_2d_expression
from ml_stage2.vocab import MAX_SEQ_LEN, PAD_ID, encode_tokens, tokens_to_latex

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STAGE2_VAL_TEST_PATH = DATA_DIR / "stage2_val_test.npz"
STAGE2_GRID_PATH = DATA_DIR / "stage2_sample_grid.png"

BASE_H: float = 44.0

STAGE2_HASYV2_MAP: dict[str, str] = {
    **{str(d): str(d) for d in range(10)},
    "+": "+",
    "-": "-",
    r"\times": r"\times",
    r"\cdot": r"\cdot",
    r"\div": r"\div",
    r"\pi": r"\pi",
    "a": "a",
    "b": "b",
    "c": "c",
    "x": "x",
    "y": "y",
    "z": "z",
    r"\int": r"\int",
    r"\infty": r"\infty",
    "d": "d",
    "s": "s",
    "i": "i",
    "n": "n",
    "o": "o",
    "l": "l",
}

SYNTH_SUPPORTED = {
    "2", "7", "+", "-", r"\times", r"\cdot", r"\div", "=", "(", ")", ".",
    "x", "y", "z", "a", "b", "c", r"\pi",
    r"\int", r"\infty", "d", "s", "i", "n", "o", "t", "l",
}
CATEGORIES = (
    "arithmetic",
    "linear_eq",
    "polynomial_power",
    "fraction",
    "sqrt",
    "combined_2d",
    "calculus_trig",
)


# ---------------------------------------------------------------------------
# Tight glyph cropping & Bezier generators for Stage 2 symbols
# ---------------------------------------------------------------------------

def _tight_crop(img: np.ndarray, thresh: int = 20) -> np.ndarray | None:
    """Return tightly cropped uint8 white-on-black ink patch peak-normalized to 255."""
    ys, xs = np.where(img > thresh)
    if len(xs) == 0 or len(ys) == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = img[y0:y1, x0:x1].astype(np.uint8)
    mx = int(crop.max())
    if mx > 0 and mx < 245:
        crop = np.clip(crop.astype(np.float32) * (255.0 / mx), 0, 255).astype(np.uint8)
    return crop


def _apply_mild_jitter(canvas: np.ndarray, rng: np.random.Generator, max_angle: float = 10.0) -> np.ndarray:
    h, w = canvas.shape
    angle = float(rng.uniform(-max_angle, max_angle))
    shear_x = float(rng.uniform(-0.14, 0.14))
    m_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    m_sh = np.array([[1.0, shear_x, -shear_x * h / 2.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    m = (np.vstack([m_rot, [0, 0, 1]]) @ np.vstack([m_sh, [0, 0, 1]]))[:2, :]
    out = cv2.warpAffine(canvas, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    if rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.3, 0.7)))
    return out


def _draw_polyline_jitter(canvas: np.ndarray, pts: np.ndarray, rng: np.random.Generator, thickness: int) -> None:
    t_in = np.linspace(0.0, 1.0, len(pts))
    t_out = np.linspace(0.0, 1.0, max(16, len(pts) * 4))
    xs = np.interp(t_out, t_in, pts[:, 0]) + rng.normal(0.0, 0.45, len(t_out))
    ys = np.interp(t_out, t_in, pts[:, 1]) + rng.normal(0.0, 0.45, len(t_out))
    poly = np.stack([xs, ys], axis=1).astype(np.int32)
    cv2.polylines(canvas, [poly], False, 255, thickness, cv2.LINE_AA)


def _synth_tight_glyph(tok: str, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a crisp tight-cropped handwritten Stage 2 glyph using Bezier strokes."""
    size = 80
    c = size / 2.0
    canvas = np.zeros((size, size), dtype=np.uint8)
    thickness = int(rng.integers(3, 8))

    if tok == "+":
        hw = rng.uniform(18, 28)
        hh = rng.uniform(18, 28)
        _draw_hand_stroke(canvas, (c - hw, c + rng.uniform(-3, 3)), (c + hw, c + rng.uniform(-3, 3)), rng, thickness, 0.08)
        _draw_hand_stroke(canvas, (c + rng.uniform(-4, 4), c - hh), (c + rng.uniform(-4, 4), c + hh), rng, thickness, 0.08)
        canvas = _apply_mild_jitter(canvas, rng, 13.0)

    elif tok == "-":
        hw = rng.uniform(14, 28)
        _draw_hand_stroke(canvas, (c - hw, c + rng.uniform(-3, 3)), (c + hw, c + rng.uniform(-3, 3)), rng, int(rng.integers(3, 9)), 0.08)
        canvas = _apply_mild_jitter(canvas, rng, 9.0)

    elif tok == r"\times":
        hw = rng.uniform(16, 25)
        hh = rng.uniform(16, 25)
        _draw_hand_stroke(canvas, (c - hw, c - hh), (c + hw, c + hh), rng, thickness, 0.07)
        _draw_hand_stroke(canvas, (c + hw, c - hh), (c - hw, c + hh), rng, thickness, 0.07)
        canvas = _apply_mild_jitter(canvas, rng, 10.0)

    elif tok == r"\div":
        hw = rng.uniform(18, 28)
        _draw_hand_stroke(canvas, (c - hw, c), (c + hw, c), rng, thickness, 0.06)
        r = rng.uniform(3.2, 6.2)
        _draw_dot(canvas, c + rng.uniform(-3, 3), c - rng.uniform(12, 21), rng, r)
        _draw_dot(canvas, c + rng.uniform(-3, 3), c + rng.uniform(12, 21), rng, r)
        canvas = _apply_mild_jitter(canvas, rng, 8.0)

    elif tok == "=":
        hw1 = rng.uniform(17, 27)
        hw2 = hw1 * rng.uniform(0.85, 1.12)
        gap = rng.uniform(10, 22)
        _draw_hand_stroke(canvas, (c - hw1, c - gap / 2.0), (c + hw1, c - gap / 2.0), rng, thickness, 0.06)
        _draw_hand_stroke(canvas, (c - hw2, c + gap / 2.0), (c + hw2, c + gap / 2.0), rng, thickness, 0.06)
        canvas = _apply_mild_jitter(canvas, rng, 8.0)

    elif tok == "(":
        hh = rng.uniform(24, 32)
        bow = rng.uniform(9, 17)
        ctrl = (c - bow * 1.15, c + rng.uniform(-3, 3))
        _draw_hand_stroke(canvas, (c + bow * 0.55, c - hh), (c + bow * 0.55, c + hh), rng, thickness, ctrl_override=ctrl, tremor=0.5)
        canvas = _apply_mild_jitter(canvas, rng, 7.0)

    elif tok == ")":
        hh = rng.uniform(24, 32)
        bow = rng.uniform(9, 17)
        ctrl = (c + bow * 1.15, c + rng.uniform(-3, 3))
        _draw_hand_stroke(canvas, (c - bow * 0.55, c - hh), (c - bow * 0.55, c + hh), rng, thickness, ctrl_override=ctrl, tremor=0.5)
        canvas = _apply_mild_jitter(canvas, rng, 7.0)

    elif tok == ".":
        _draw_dot(canvas, c, c, rng, rng.uniform(4.0, 6.8))

    elif tok == "x":
        hw = rng.uniform(16, 23)
        hh = rng.uniform(17, 24)
        if rng.random() < 0.65:
            overlap = rng.uniform(0.0, 4.0)
            _draw_hand_stroke(canvas, (c - hw, c - hh), (c - hw, c + hh), rng, thickness, ctrl_override=(c + hw + 2.0 * overlap, c), tremor=0.45)
            _draw_hand_stroke(canvas, (c + hw, c - hh), (c + hw, c + hh), rng, thickness, ctrl_override=(c - hw - 2.0 * overlap, c), tremor=0.45)
        else:
            _draw_hand_stroke(canvas, (c - hw, c - hh), (c + hw, c + hh), rng, thickness, bend=0.14)
            _draw_hand_stroke(canvas, (c + hw, c - hh), (c - hw, c + hh), rng, thickness, bend=0.12)
        canvas = _apply_mild_jitter(canvas, rng, 12.0)

    elif tok == "y":
        hw = rng.uniform(11, 18)
        top_y = c - rng.uniform(20, 26)
        cup_bot = c + rng.uniform(0, 6)
        tail_bot = c + rng.uniform(22, 30)
        x_l, x_r = c - hw, c + hw
        _draw_hand_stroke(canvas, (x_l, top_y), (x_r, top_y), rng, thickness, ctrl_override=(c, 2.0 * cup_bot - top_y), tremor=0.45)
        _draw_hand_stroke(canvas, (x_r, top_y), (c - rng.uniform(0, hw * 0.8), tail_bot), rng, thickness, ctrl_override=(x_r + rng.uniform(-2, 3), c + 14), tremor=0.45)
        canvas = _apply_mild_jitter(canvas, rng, 12.0)

    elif tok == "a":
        # Single-story handwritten 'a': oval bowl + short vertical stem & small right hook
        rx = rng.uniform(12, 17)
        ry = rng.uniform(14, 19)
        ax, ay = c - 2.0, c + 2.0
        thetas = np.linspace(-0.25 * math.pi, 1.85 * math.pi, 20)
        pts = np.stack([ax + rx * np.cos(thetas), ay + ry * np.sin(thetas)], axis=1)
        _draw_polyline_jitter(canvas, pts, rng, thickness)
        x_stem = ax + rx * rng.uniform(0.85, 1.05)
        _draw_hand_stroke(
            canvas,
            (x_stem, ay - ry * 0.95),
            (x_stem + rng.uniform(3, 8), ay + ry * 0.98),
            rng,
            thickness,
            ctrl_override=(x_stem - 1.5, ay + ry * 0.5),
            tremor=0.4,
        )
        canvas = _apply_mild_jitter(canvas, rng, 10.0)

    elif tok == "b":
        # Tall ascender stem on left + round lower belly on right
        x_stem = c - rng.uniform(9, 14)
        top_y = c - rng.uniform(26, 32)
        bot_y = c + rng.uniform(20, 26)
        _draw_hand_stroke(canvas, (x_stem, top_y), (x_stem, bot_y), rng, thickness, bend=0.05)
        rx = rng.uniform(12, 18)
        ry = rng.uniform(11, 15)
        cy_bowl = bot_y - ry
        thetas = np.linspace(-0.85 * math.pi, 0.95 * math.pi, 18)
        pts = np.stack([x_stem + rx * 0.85 + rx * np.cos(thetas), cy_bowl + ry * np.sin(thetas)], axis=1)
        _draw_polyline_jitter(canvas, pts, rng, thickness)
        canvas = _apply_mild_jitter(canvas, rng, 10.0)

    elif tok == "c":
        rx = rng.uniform(12, 18)
        ry = rng.uniform(15, 22)
        thetas = np.linspace(0.30 * math.pi, 1.70 * math.pi, 18)
        pts = np.stack([c + 2 + rx * np.cos(thetas), c + ry * np.sin(thetas)], axis=1)
        _draw_polyline_jitter(canvas, pts, rng, thickness)
        canvas = _apply_mild_jitter(canvas, rng, 10.0)

    elif tok == r"\pi":
        hw = rng.uniform(18, 25)
        hh = rng.uniform(15, 21)
        top_y = c - hh * 0.75
        bot_y = c + hh
        # Slightly wavy top bar extending beyond both legs
        _draw_hand_stroke(
            canvas,
            (c - hw, top_y + rng.uniform(-1, 3)),
            (c + hw, top_y - rng.uniform(-1, 3)),
            rng,
            thickness,
            bend=0.08,
            tremor=0.5,
        )
        # Left leg (slightly slanted / curved left at bottom)
        _draw_hand_stroke(
            canvas,
            (c - hw * 0.42, top_y),
            (c - hw * 0.58, bot_y),
            rng,
            thickness,
            bend=0.08,
        )
        # Right leg (often has a small foot hook right)
        _draw_hand_stroke(
            canvas,
            (c + hw * 0.38, top_y),
            (c + hw * 0.56, bot_y),
            rng,
            thickness,
            ctrl_override=(c + hw * 0.34, c + hh * 0.55),
            tremor=0.45,
        )
        canvas = _apply_mild_jitter(canvas, rng, 9.0)

    elif tok == "2":
        # Cursive looped-bottom '2' (rounded top arch -> down-left -> small bottom loop -> right base)
        hw = rng.uniform(13, 19)
        hh = rng.uniform(20, 27)
        top_y = c - hh * 0.85
        bot_y = c + hh * 0.90
        pts = np.array([
            [c - hw * 0.65, top_y + hh * 0.30],
            [c - hw * 0.25, top_y - hh * 0.10],
            [c + hw * 0.55, top_y + hh * 0.05],
            [c + hw * 0.70, top_y + hh * 0.55],
            [c + hw * 0.15, c + hh * 0.15],
            [c - hw * 0.72, bot_y - hh * 0.15],
            [c - hw * 0.78, bot_y - hh * 0.45],
            [c - hw * 0.35, bot_y - hh * 0.48],
            [c - hw * 0.18, bot_y - hh * 0.12],
            [c + hw * 0.25, bot_y + hh * 0.02],
            [c + hw * 0.88, bot_y - hh * 0.05],
        ], dtype=np.float32)
        _draw_polyline_jitter(canvas, pts, rng, thickness)
        canvas = _apply_mild_jitter(canvas, rng, 11.0)

    elif tok == "7":
        # European crossed 7 (top bar + slanted stem + middle horizontal crossbar)
        hw = rng.uniform(14, 21)
        hh = rng.uniform(22, 29)
        top_y = c - hh
        bot_y = c + hh
        x_l, x_r = c - hw, c + hw
        if rng.random() < 0.35:
            _draw_hand_stroke(canvas, (x_l, top_y + rng.uniform(4, 9)), (x_l + 2, top_y), rng, thickness, bend=0.04)
        _draw_hand_stroke(canvas, (x_l, top_y), (x_r, top_y + rng.uniform(-2, 2)), rng, thickness, bend=0.05)
        _draw_hand_stroke(canvas, (x_r, top_y), (c - hw * 0.35, bot_y), rng, thickness, bend=0.06)
        bar_y = c + rng.uniform(-3, 5)
        bar_w = rng.uniform(11, 18)
        _draw_hand_stroke(canvas, (c - bar_w * 0.65, bar_y), (c + bar_w * 0.85, bar_y + rng.uniform(-2, 2)), rng, max(2, thickness - 1), bend=0.05)
        canvas = _apply_mild_jitter(canvas, rng, 9.0)

    elif tok == "z":
        # Handwritten z (50% with middle horizontal crossbar as in European handwriting)
        hw = rng.uniform(14, 21)
        hh = rng.uniform(16, 23)
        top_y = c - hh
        bot_y = c + hh
        _draw_hand_stroke(canvas, (c - hw, top_y), (c + hw, top_y + rng.uniform(-2, 2)), rng, thickness, bend=0.06)
        _draw_hand_stroke(canvas, (c + hw, top_y), (c - hw, bot_y), rng, thickness, bend=0.05)
        _draw_hand_stroke(canvas, (c - hw, bot_y), (c + hw, bot_y + rng.uniform(-2, 2)), rng, thickness, bend=0.06)
        if rng.random() < 0.55:
            bar_w = hw * rng.uniform(0.65, 0.95)
            _draw_hand_stroke(canvas, (c - bar_w, c + rng.uniform(-2, 2)), (c + bar_w, c + rng.uniform(-2, 2)), rng, max(2, thickness - 1), bend=0.05)
        canvas = _apply_mild_jitter(canvas, rng, 10.0)

    elif tok == r"\cdot":
        if rng.random() < 0.70:
            _draw_dot(canvas, c, c, rng, rng.uniform(4.0, 7.2))
        else:
            # Small open/hollow pencil dot ring
            r = max(3, int(round(rng.uniform(4.0, 7.0))))
            cv2.circle(canvas, (int(c), int(c)), r, 255, thickness=max(2, int(rng.integers(2, 4))), lineType=cv2.LINE_AA)

    elif tok == r"\int":
        # Tall slender S-shaped integral sign with top-right & bottom-left hooks
        hh = rng.uniform(30, 35)
        hw = rng.uniform(8, 13)
        pts = np.array([
            [c + hw * 0.95, c - hh * 0.80],
            [c + hw * 0.45, c - hh],
            [c + hw * 0.10, c - hh * 0.78],
            [c, c],
            [c - hw * 0.12, c + hh * 0.78],
            [c - hw * 0.50, c + hh],
            [c - hw * 0.95, c + hh * 0.78],
        ], dtype=np.float32)
        _draw_polyline_jitter(canvas, pts, rng, thickness)
        canvas = _apply_mild_jitter(canvas, rng, 7.0)

    elif tok == r"\infty":
        t = np.linspace(0, 2 * math.pi, 32)
        rx = rng.uniform(22, 29)
        ry = rng.uniform(11, 16)
        pts = np.stack([c + rx * np.cos(t), c + ry * np.sin(2 * t)], axis=1).astype(np.float32)
        _draw_polyline_jitter(canvas, pts, rng, thickness)
        canvas = _apply_mild_jitter(canvas, rng, 8.0)

    elif tok == "d":
        # Round lower bowl + tall right stem
        rx, ry = rng.uniform(11, 15), rng.uniform(11, 15)
        cx_b, cy_b = c - 3, c + 10
        thetas = np.linspace(0, 2 * math.pi, 18)
        pts = np.stack([cx_b + rx * np.cos(thetas), cy_b + ry * np.sin(thetas)], axis=1)
        _draw_polyline_jitter(canvas, pts, rng, thickness)
        x_st = cx_b + rx
        _draw_hand_stroke(canvas, (x_st, c - rng.uniform(24, 30)), (x_st + 2, cy_b + ry), rng, thickness, bend=0.04)
        canvas = _apply_mild_jitter(canvas, rng, 9.0)

    elif tok == "s":
        hw, hh = rng.uniform(11, 16), rng.uniform(16, 22)
        pts = np.array([
            [c + hw * 0.85, c - hh * 0.72],
            [c, c - hh],
            [c - hw * 0.85, c - hh * 0.50],
            [c, c],
            [c + hw * 0.85, c + hh * 0.50],
            [c, c + hh],
            [c - hw * 0.85, c + hh * 0.72],
        ], dtype=np.float32)
        _draw_polyline_jitter(canvas, pts, rng, thickness)
        canvas = _apply_mild_jitter(canvas, rng, 9.0)

    elif tok == "i":
        hh = rng.uniform(12, 17)
        _draw_hand_stroke(canvas, (c, c - hh * 0.4), (c + rng.uniform(-2, 2), c + hh), rng, thickness, bend=0.05)
        _draw_dot(canvas, c + rng.uniform(-2, 2), c - hh * 1.15, rng, rng.uniform(3.2, 5.2))
        canvas = _apply_mild_jitter(canvas, rng, 8.0)

    elif tok == "n":
        hw, hh = rng.uniform(12, 17), rng.uniform(14, 19)
        _draw_hand_stroke(canvas, (c - hw, c - hh), (c - hw, c + hh), rng, thickness, bend=0.04)
        pts = np.array([
            [c - hw, c - hh * 0.3],
            [c, c - hh],
            [c + hw, c - hh * 0.35],
            [c + hw, c + hh],
        ], dtype=np.float32)
        _draw_polyline_jitter(canvas, pts, rng, thickness)
        canvas = _apply_mild_jitter(canvas, rng, 9.0)

    elif tok == "o":
        rx, ry = rng.uniform(12, 17), rng.uniform(13, 18)
        thetas = np.linspace(0, 2 * math.pi, 20)
        pts = np.stack([c + rx * np.cos(thetas), c + ry * np.sin(thetas)], axis=1)
        _draw_polyline_jitter(canvas, pts, rng, thickness)
        canvas = _apply_mild_jitter(canvas, rng, 9.0)

    elif tok == "t":
        hh = rng.uniform(22, 28)
        hw = rng.uniform(11, 16)
        _draw_hand_stroke(canvas, (c, c - hh), (c + rng.uniform(2, 6), c + hh), rng, thickness, ctrl_override=(c - 2, c + hh * 0.7), tremor=0.4)
        _draw_hand_stroke(canvas, (c - hw, c - hh * 0.35), (c + hw, c - hh * 0.35), rng, thickness, bend=0.05)
        canvas = _apply_mild_jitter(canvas, rng, 8.0)

    elif tok == "l":
        hh = rng.uniform(22, 29)
        _draw_hand_stroke(canvas, (c - 2, c - hh), (c + rng.uniform(2, 7), c + hh), rng, thickness, ctrl_override=(c - 2, c + hh * 0.8), tremor=0.4)
        canvas = _apply_mild_jitter(canvas, rng, 8.0)

    else:
        raise ValueError(f"Unsupported synthetic glyph: {tok!r}")

    crop = _tight_crop(canvas)
    if crop is None:
        return np.full((16, 16), 255, dtype=np.uint8)
    return crop


# ---------------------------------------------------------------------------
# Leak-free GlyphBank across Train / Val / Test
# ---------------------------------------------------------------------------

class GlyphBank:
    """Split-isolated glyph storage for Stage 2 compositing."""

    def __init__(self, split_pools: dict[str, dict[str, list[np.ndarray]]]):
        self.pools = split_pools

    def sample(self, tok: str, split: str, rng: np.random.Generator) -> np.ndarray:
        pool = self.pools[split]
        # Digits: mix real MNIST + real HASYv2 (+ cursive looped 2 / crossed 7)
        if tok.isdigit():
            mnist_list = pool.get(f"mnist_{tok}", [])
            hasy_list = pool.get(f"hasy_{tok}", [])
            synth_list = pool.get(f"synth_{tok}", [])
            synth_prob = 0.16 if tok == "2" else 0.22
            if synth_list and rng.random() < synth_prob:
                return synth_list[int(rng.integers(0, len(synth_list)))]
            if hasy_list and rng.random() < 0.08:
                return hasy_list[int(rng.integers(0, len(hasy_list)))]
            return mnist_list[int(rng.integers(0, len(mnist_list)))]

        hasy_list = pool.get(f"hasy_{tok}", [])
        synth_list = pool.get(f"synth_{tok}", [])
        if hasy_list and synth_list:
            # Mix real HASYv2 human drawings (50%) and clean Bezier synthesis (50%)
            if rng.random() < 0.50:
                return hasy_list[int(rng.integers(0, len(hasy_list)))]
            return synth_list[int(rng.integers(0, len(synth_list)))]
        if hasy_list:
            return hasy_list[int(rng.integers(0, len(hasy_list)))]
        if synth_list:
            return synth_list[int(rng.integers(0, len(synth_list)))]
        raise KeyError(f"No glyphs found in split={split!r} for token={tok!r}")


def _load_hasyv2_tight() -> dict[str, list[np.ndarray]]:
    candidates = [
        HASYV2_DIR / "hasy-data-labels.csv",
        HASYV2_DIR / "HASYv2" / "hasy-data-labels.csv",
    ]
    labels_csv = next((p for p in candidates if p.exists()), None)
    if labels_csv is None:
        return {}

    root = labels_csv.parent
    by_tok: dict[str, list[np.ndarray]] = {}
    with labels_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tok = STAGE2_HASYV2_MAP.get(row["latex"].strip())
            if tok is None:
                continue
            img = cv2.imread(str(root / row["path"].strip()), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if float(np.median(img)) >= 127.0:
                img = 255 - img
            if float((img > 40).mean()) < 0.08:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
                img = cv2.dilate(img, k, iterations=1)
            crop = _tight_crop(img)
            if crop is not None:
                by_tok.setdefault(tok, []).append(crop)
    return by_tok


def build_glyph_banks(seed: int = 42) -> GlyphBank:
    """Build strictly leak-free train / val / test glyph pools from MNIST, HASYv2, and Bezier strokes."""
    rng = np.random.default_rng(seed)
    pools: dict[str, dict[str, list[np.ndarray]]] = {"train": {}, "val": {}, "test": {}}

    mnist_train_full = datasets.MNIST(root=str(DATA_DIR / "mnist"), train=True, download=True)
    mnist_test = datasets.MNIST(root=str(DATA_DIR / "mnist"), train=False, download=True)
    tr_imgs = mnist_train_full.data.numpy()
    tr_lbls = mnist_train_full.targets.numpy()
    te_imgs = mnist_test.data.numpy()
    te_lbls = mnist_test.targets.numpy()

    for digit in range(10):
        d = str(digit)
        idx = np.where(tr_lbls == digit)[0]
        rng.shuffle(idx)
        val_idx, tr_idx = idx[:600], idx[600:]
        pools["train"][f"mnist_{d}"] = [c for i in tr_idx if (c := _tight_crop(tr_imgs[i])) is not None]
        pools["val"][f"mnist_{d}"] = [c for i in val_idx if (c := _tight_crop(tr_imgs[i])) is not None]
        te_idx = np.where(te_lbls == digit)[0]
        pools["test"][f"mnist_{d}"] = [c for i in te_idx if (c := _tight_crop(te_imgs[i])) is not None]

    hasy = _load_hasyv2_tight()
    for tok, imgs in hasy.items():
        perm = rng.permutation(len(imgs))
        n = len(imgs)
        n_te = max(5, int(round(0.125 * n)))
        n_va = max(5, int(round(0.125 * n)))
        n_tr = max(1, n - n_te - n_va)
        pools["train"][f"hasy_{tok}"] = [imgs[i] for i in perm[:n_tr]]
        pools["val"][f"hasy_{tok}"] = [imgs[i] for i in perm[n_tr : n_tr + n_va]]
        pools["test"][f"hasy_{tok}"] = [imgs[i] for i in perm[n_tr + n_va :]]

    # Pre-synthesize independent synthetic tight glyphs per split so epoch loading is ultra-fast
    for tok in sorted(SYNTH_SUPPORTED):
        pools["train"][f"synth_{tok}"] = [_synth_tight_glyph(tok, rng) for _ in range(700)]
        pools["val"][f"synth_{tok}"] = [_synth_tight_glyph(tok, rng) for _ in range(120)]
        pools["test"][f"synth_{tok}"] = [_synth_tight_glyph(tok, rng) for _ in range(120)]

    return GlyphBank(pools)


# ---------------------------------------------------------------------------
# Recursive 2D Typographic Layout Engine
# ---------------------------------------------------------------------------

@dataclass
class RenderedBox:
    img: np.ndarray
    baseline_y: float
    tokens: list[str]

    @property
    def h(self) -> int:
        return int(self.img.shape[0])

    @property
    def w(self) -> int:
        return int(self.img.shape[1])


def _resize_to_height(patch: np.ndarray, target_h: float, max_w: float | None = None) -> np.ndarray:
    ph, pw = patch.shape[:2]
    scale = max(4.0, target_h) / max(1.0, float(ph))
    if max_w is not None and pw * scale > max_w:
        scale = max_w / max(1.0, float(pw))
    nw = max(2, int(round(pw * scale)))
    nh = max(2, int(round(ph * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(patch, (nw, nh), interpolation=interp)


def _resize_to_width(patch: np.ndarray, target_w: float, max_h: float | None = None) -> np.ndarray:
    ph, pw = patch.shape[:2]
    scale = max(6.0, target_w) / max(1.0, float(pw))
    if max_h is not None and ph * scale > max_h:
        scale = max_h / max(1.0, float(ph))
    nw = max(2, int(round(pw * scale)))
    nh = max(2, int(round(ph * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(patch, (nw, nh), interpolation=interp)


def _render_symbol_box(tok: str, scale: float, bank: GlyphBank, split: str, rng: np.random.Generator) -> RenderedBox:
    if tok in (r"\sin", r"\cos", r"\tan", r"\ln"):
        word = tok[1:]
        letter_boxes = [_render_symbol_box(ch, scale, bank, split, rng) for ch in word]
        word_box = _concat_boxes(letter_boxes, scale * 0.78, rng, extra_pad_ops=False)
        return RenderedBox(img=word_box.img, baseline_y=word_box.baseline_y, tokens=[tok])

    raw = bank.sample(tok, split, rng)
    unit = BASE_H * scale

    if tok.isdigit() or tok in ("b", "d", "t", "l"):
        target_h = unit * float(rng.uniform(0.88, 1.05))
        img = _resize_to_height(raw, target_h, max_w=unit * 1.15)
        baseline_y = float(img.shape[0]) - 1.0
    elif tok in ("x", "z", "a", "c", "s", "n", "o", r"\pi"):
        target_h = unit * float(rng.uniform(0.68, 0.84))
        img = _resize_to_height(raw, target_h, max_w=unit * 1.15)
        baseline_y = float(img.shape[0]) - 1.0
    elif tok == "i":
        target_h = unit * float(rng.uniform(0.84, 1.00))
        img = _resize_to_height(raw, target_h, max_w=unit * 0.50)
        baseline_y = float(img.shape[0]) - 1.0
    elif tok == r"\infty":
        target_h = unit * float(rng.uniform(0.55, 0.72))
        img = _resize_to_height(raw, target_h, max_w=unit * 1.25)
        baseline_y = 0.5 * float(img.shape[0]) + 0.42 * unit
    elif tok == r"\int":
        target_h = unit * float(rng.uniform(1.65, 2.15))
        img = _resize_to_height(raw, target_h, max_w=unit * 0.90)
        baseline_y = 0.5 * float(img.shape[0]) + 0.42 * unit
    elif tok == r"\cdot":
        target_h = max(4.0, unit * float(rng.uniform(0.16, 0.28)))
        img = _resize_to_height(raw, target_h, max_w=unit * 0.34)
        baseline_y = 0.5 * float(img.shape[0]) + 0.42 * unit
    elif tok == "y":
        target_h = unit * float(rng.uniform(0.95, 1.18))
        img = _resize_to_height(raw, target_h, max_w=unit * 1.05)
        baseline_y = 0.62 * float(img.shape[0])
    elif tok in ("(", ")"):
        target_h = unit * float(rng.uniform(1.02, 1.18))
        img = _resize_to_height(raw, target_h, max_w=unit * 0.58)
        baseline_y = 0.78 * float(img.shape[0])
    elif tok == ".":
        target_h = max(4.0, unit * float(rng.uniform(0.16, 0.24)))
        img = _resize_to_height(raw, target_h, max_w=unit * 0.30)
        baseline_y = float(img.shape[0]) - 1.0
    elif tok == "-":
        target_w = unit * float(rng.uniform(0.55, 0.78))
        img = _resize_to_width(raw, target_w, max_h=unit * 0.28)
        baseline_y = 0.5 * float(img.shape[0]) + 0.42 * unit
    elif tok == "=":
        target_w = unit * float(rng.uniform(0.62, 0.85))
        img = _resize_to_width(raw, target_w, max_h=unit * 0.56)
        baseline_y = 0.5 * float(img.shape[0]) + 0.42 * unit
    elif tok in ("+", r"\times", r"\div"):
        target_h = unit * float(rng.uniform(0.58, 0.80))
        img = _resize_to_height(raw, target_h, max_w=unit * 0.90)
        baseline_y = 0.5 * float(img.shape[0]) + 0.42 * unit
    else:
        img = _resize_to_height(raw, unit * 0.85)
        baseline_y = float(img.shape[0]) - 1.0

    return RenderedBox(img=img, baseline_y=baseline_y, tokens=[tok])


def _concat_boxes(
    boxes: list[RenderedBox],
    scale: float,
    rng: np.random.Generator,
    extra_pad_ops: bool = True,
) -> RenderedBox:
    if len(boxes) == 1:
        return boxes[0]

    unit = BASE_H * scale
    jitters = [float(rng.uniform(-2.0, 2.0) * scale) for _ in boxes]
    above = max(b.baseline_y - j for b, j in zip(boxes, jitters))
    below = max((b.h - b.baseline_y) + j for b, j in zip(boxes, jitters))
    total_h = max(4, int(math.ceil(above + below)) + 2)

    xs: list[int] = [0]
    for i in range(1, len(boxes)):
        prev_tok = boxes[i - 1].tokens[-1]
        cur_tok = boxes[i].tokens[0]
        # Tight touching monomials (e.g. x^{2}y^{2}) plus 15% general touching handwriting
        if prev_tok == "}" and cur_tok in ("x", "y", "z", "a", "b") and rng.random() < 0.40:
            gap = float(rng.uniform(-2.5, 2.0) * scale)
        elif rng.random() < 0.15 and cur_tok not in ("=", r"\cdot") and prev_tok not in ("=", r"\cdot"):
            gap = float(rng.uniform(-3.0, 0.8) * scale)
        else:
            gap = float(rng.uniform(2.5, 9.0) * scale)
            if extra_pad_ops and (prev_tok in ("+", "-", "=", r"\cdot") or cur_tok in ("+", "-", "=", r"\cdot")):
                gap += float(rng.uniform(2.0, 12.0) * scale if rng.random() < 0.35 else rng.uniform(1.5, 4.5) * scale)
        nxt_x = max(0, int(round(xs[-1] + boxes[i - 1].w + gap)))
        xs.append(nxt_x)

    total_w = max(b.w + x for b, x in zip(boxes, xs))
    canvas = np.zeros((total_h, total_w), dtype=np.uint8)
    tokens: list[str] = []

    for x0, b, j in zip(xs, boxes, jitters):
        y0 = max(0, min(total_h - b.h, int(round(above - b.baseline_y + j))))
        roi = canvas[y0 : y0 + b.h, x0 : x0 + b.w]
        canvas[y0 : y0 + b.h, x0 : x0 + b.w] = np.maximum(roi, b.img)
        tokens.extend(b.tokens)

    return RenderedBox(img=canvas, baseline_y=above, tokens=tokens)


def _render_parens(inner: RenderedBox, scale: float, bank: GlyphBank, split: str, rng: np.random.Generator) -> RenderedBox:
    lp_raw = bank.sample("(", split, rng)
    rp_raw = bank.sample(")", split, rng)
    target_h = max(inner.h * float(rng.uniform(1.04, 1.14)), BASE_H * scale * 1.04)
    max_w = max(14.0, BASE_H * scale * 0.58)
    lp_img = _resize_to_height(lp_raw, target_h, max_w=max_w)
    rp_img = _resize_to_height(rp_raw, target_h, max_w=max_w)
    mid_offset = inner.h / 2.0 - inner.baseline_y
    lp_box = RenderedBox(img=lp_img, baseline_y=lp_img.shape[0] / 2.0 - mid_offset, tokens=["("])
    rp_box = RenderedBox(img=rp_img, baseline_y=rp_img.shape[0] / 2.0 - mid_offset, tokens=[")"])
    return _concat_boxes([lp_box, inner, rp_box], scale, rng, extra_pad_ops=False)


def _render_power(base: RenderedBox, exp: RenderedBox, scale: float, rng: np.random.Generator) -> RenderedBox:
    # Align exponent baseline with the upper-third of the base box so x^{2} is clearly raised
    exp_shift = float(rng.uniform(0.55, 0.72) * min(base.baseline_y, BASE_H * scale * 0.95))
    exp_baseline_in_base = base.baseline_y - exp_shift
    exp_top = exp_baseline_in_base - exp.baseline_y

    min_y = min(0.0, exp_top)
    max_y = max(float(base.h), exp_top + exp.h)
    total_h = max(4, int(math.ceil(max_y - min_y)))
    gap = float(rng.uniform(-1.5, 3.0) * scale)
    exp_x = max(2, int(round(base.w + gap)))
    total_w = max(base.w, exp_x + exp.w)

    canvas = np.zeros((total_h, total_w), dtype=np.uint8)
    by0 = int(round(0.0 - min_y))
    ey0 = max(0, min(total_h - exp.h, int(round(exp_top - min_y))))
    canvas[by0 : by0 + base.h, 0 : base.w] = np.maximum(canvas[by0 : by0 + base.h, 0 : base.w], base.img)
    canvas[ey0 : ey0 + exp.h, exp_x : exp_x + exp.w] = np.maximum(canvas[ey0 : ey0 + exp.h, exp_x : exp_x + exp.w], exp.img)

    return RenderedBox(
        img=canvas,
        baseline_y=base.baseline_y - min_y,
        tokens=base.tokens + ["^", "{"] + exp.tokens + ["}"],
    )


def _render_frac(num: RenderedBox, den: RenderedBox, scale: float, rng: np.random.Generator) -> RenderedBox:
    pad_bar = max(4, int(round(rng.uniform(5.0, 10.0) * scale)))
    bar_w = max(num.w, den.w) + 2 * pad_bar
    v_gap = max(0, int(round(rng.uniform(0.0, 5.0) * scale)))
    bar_thick = max(2, int(round(rng.uniform(2.2, 3.8) * scale)))
    bar_box_h = bar_thick + 6

    total_h = num.h + v_gap + bar_box_h + v_gap + den.h
    canvas = np.zeros((total_h, bar_w), dtype=np.uint8)

    nx0 = max(0, (bar_w - num.w) // 2 + int(rng.integers(-3, 4)))
    nx0 = min(bar_w - num.w, nx0)
    dx0 = max(0, (bar_w - den.w) // 2 + int(rng.integers(-3, 4)))
    dx0 = min(bar_w - den.w, dx0)

    canvas[0 : num.h, nx0 : nx0 + num.w] = np.maximum(canvas[0 : num.h, nx0 : nx0 + num.w], num.img)

    bar_y = float(num.h + v_gap + bar_box_h / 2.0)
    _draw_hand_stroke(
        canvas,
        (2.0, bar_y + rng.uniform(-1.5, 1.5)),
        (float(bar_w - 2), bar_y + rng.uniform(-1.5, 1.5)),
        rng,
        thickness=bar_thick,
        bend=0.03,
        tremor=0.4,
    )

    dy0 = num.h + v_gap + bar_box_h + v_gap
    canvas[dy0 : dy0 + den.h, dx0 : dx0 + den.w] = np.maximum(canvas[dy0 : dy0 + den.h, dx0 : dx0 + den.w], den.img)

    baseline_y = bar_y + 0.42 * BASE_H * scale
    return RenderedBox(
        img=canvas,
        baseline_y=baseline_y,
        tokens=[r"\frac", "{"] + num.tokens + ["}", "{"] + den.tokens + ["}"],
    )


def _render_sqrt(inner: RenderedBox, scale: float, rng: np.random.Generator) -> RenderedBox:
    thick = max(2, int(round(rng.uniform(2.2, 3.8) * scale)))
    top_pad = max(6, int(round(rng.uniform(7.0, 12.0) * scale)))
    bot_pad = max(2, int(round(rng.uniform(2.0, 5.0) * scale)))
    hook_w = max(14, int(round(rng.uniform(16.0, 24.0) * scale)))
    right_pad = max(4, int(round(rng.uniform(4.0, 9.0) * scale)))

    total_h = top_pad + inner.h + bot_pad
    total_w = hook_w + inner.w + right_pad
    canvas = np.zeros((total_h, total_w), dtype=np.uint8)

    canvas[top_pad : top_pad + inner.h, hook_w : hook_w + inner.w] = np.maximum(
        canvas[top_pad : top_pad + inner.h, hook_w : hook_w + inner.w],
        inner.img,
    )

    roof_y = float(max(2.5, top_pad * rng.uniform(0.30, 0.55)))
    valley_x = float(hook_w * rng.uniform(0.38, 0.54))
    valley_y = float(total_h - max(3.0, bot_pad * 0.6))
    start_x = 2.0
    start_y = float(total_h * rng.uniform(0.48, 0.64))
    join_x = float(hook_w - rng.uniform(0.0, 3.0))
    end_x = float(total_w - 2)

    # Left serif -> bottom valley -> diagonal up to roof corner -> spanning roof bar
    _draw_hand_stroke(canvas, (start_x, start_y), (valley_x, valley_y), rng, thick, bend=0.05, tremor=0.35)
    _draw_hand_stroke(canvas, (valley_x, valley_y), (join_x, roof_y), rng, thick, bend=0.04, tremor=0.35)
    _draw_hand_stroke(
        canvas,
        (join_x - 1.0, roof_y),
        (end_x, roof_y + rng.uniform(-1.5, 1.5)),
        rng,
        thick,
        bend=0.03,
        tremor=0.40,
    )

    return RenderedBox(
        img=canvas,
        baseline_y=float(top_pad) + inner.baseline_y,
        tokens=[r"\sqrt", "{"] + inner.tokens + ["}"],
    )


def _render_integral(
    lower: RenderedBox | None,
    upper: RenderedBox | None,
    integrand: RenderedBox,
    diff_var: str | None,
    scale: float,
    bank: GlyphBank,
    split: str,
    rng: np.random.Generator,
) -> RenderedBox:
    int_box = _render_symbol_box(r"\int", scale, bank, split, rng)

    # Position optional upper/lower limits tucked cleanly to the top-right / bottom-right of \int
    x_int = 0
    lim_x = int_box.w + max(1, int(round(rng.uniform(-2, 3) * scale)))

    upper_top = (0.14 * int_box.h - 0.5 * upper.h) if upper is not None else 0.0
    lower_bot = (0.90 * int_box.h + 0.45 * lower.h) if lower is not None else float(int_box.h)

    min_y = min(0.0, upper_top)
    max_y = max(
        float(int_box.h),
        lower_bot,
        (upper_top + upper.h) if upper is not None else 0.0,
    )

    head_h = max(int_box.h, int(math.ceil(max_y - min_y)) + 2)
    head_w = max(int_box.w, lim_x + max(upper.w if upper else 0, lower.w if lower else 0))
    head_canvas = np.zeros((head_h, head_w), dtype=np.uint8)

    iy0 = max(0, int(round(-min_y)))
    head_canvas[iy0 : iy0 + int_box.h, x_int : x_int + int_box.w] = int_box.img
    if upper is not None:
        uy0 = max(0, min(head_h - upper.h, int(round(upper_top - min_y))))
        head_canvas[uy0 : uy0 + upper.h, lim_x : lim_x + upper.w] = np.maximum(
            head_canvas[uy0 : uy0 + upper.h, lim_x : lim_x + upper.w], upper.img
        )
    if lower is not None:
        ly0 = max(0, min(head_h - lower.h, int(round(lower_bot - lower.h - min_y))))
        head_canvas[ly0 : ly0 + lower.h, lim_x : lim_x + lower.w] = np.maximum(
            head_canvas[ly0 : ly0 + lower.h, lim_x : lim_x + lower.w], lower.img
        )

    above = float(iy0) + int_box.baseline_y

    head_toks = [r"\int"]
    if lower is not None:
        head_toks += ["_", "{"] + lower.tokens + ["}"]
    if upper is not None:
        head_toks += ["^", "{"] + upper.tokens + ["}"]

    head_box = RenderedBox(img=head_canvas, baseline_y=above, tokens=head_toks)
    parts = [head_box, integrand]
    if diff_var is not None:
        parts.append(_concat_boxes(
            [_render_symbol_box("d", scale, bank, split, rng), _render_symbol_box(diff_var, scale, bank, split, rng)],
            scale * 0.75,
            rng,
            extra_pad_ops=False,
        ))
    return _concat_boxes(parts, scale, rng)


def render_ast(node: Any, scale: float, bank: GlyphBank, split: str, rng: np.random.Generator) -> RenderedBox:
    """Recursively render an expression AST node into a pixel image + canonical token list."""
    if isinstance(node, str):
        if len(node) > 1 and node.isdigit():
            node = ("seq", list(node))
        else:
            return _render_symbol_box(node, scale, bank, split, rng)

    kind = node[0]
    if kind == "seq":
        boxes = [render_ast(ch, scale, bank, split, rng) for ch in node[1]]
        return _concat_boxes(boxes, scale, rng)
    if kind == "paren":
        inner = render_ast(node[1], scale, bank, split, rng)
        return _render_parens(inner, scale, bank, split, rng)
    if kind == "pow":
        base = render_ast(node[1], scale, bank, split, rng)
        exp = render_ast(node[2], scale * float(rng.uniform(0.54, 0.64)), bank, split, rng)
        return _render_power(base, exp, scale, rng)
    if kind == "frac":
        sub_s = scale * float(rng.uniform(0.76, 0.86))
        num = render_ast(node[1], sub_s, bank, split, rng)
        den = render_ast(node[2], sub_s, bank, split, rng)
        return _render_frac(num, den, scale, rng)
    if kind == "sqrt":
        inner = render_ast(node[1], scale * float(rng.uniform(0.88, 0.96)), bank, split, rng)
        return _render_sqrt(inner, scale, rng)
    if kind == "int":
        _, low_n, up_n, body_n, diff_var = node
        lim_s = scale * float(rng.uniform(0.46, 0.56))
        low_b = render_ast(low_n, lim_s, bank, split, rng) if low_n is not None else None
        up_b = render_ast(up_n, lim_s, bank, split, rng) if up_n is not None else None
        body_b = render_ast(body_n, scale, bank, split, rng)
        return _render_integral(low_b, up_b, body_b, diff_var, scale, bank, split, rng)
    raise ValueError(f"Unknown AST node kind: {kind!r}")


# ---------------------------------------------------------------------------
# Balanced 6-Category Mathematical AST Sampler
# ---------------------------------------------------------------------------

def _ast_num(rng: np.random.Generator, low: int = 1, high: int = 99, allow_zero: bool = False) -> Any:
    val = int(rng.integers(0 if allow_zero else low, high + 1))
    s = str(val)
    if len(s) == 1:
        return s
    return ("seq", list(s))


def _ast_dec(rng: np.random.Generator) -> Any:
    a = int(rng.integers(1, 20))
    b = int(rng.integers(1, 10))
    return ("seq", list(str(a)) + [".", str(b)])


def _ast_var(rng: np.random.Generator, choices: tuple[str, ...] = ("x", "y", "z", "a", "b", "c")) -> str:
    return str(rng.choice(choices))


def _ast_monomial(rng: np.random.Generator, max_vars: int = 2, allow_pow: bool = True) -> Any:
    """Compositional algebraic monomial such as 2x^{2}, 6x^{2}y^{2}, 7z, or 3xy."""
    parts: list[Any] = []
    if rng.random() < 0.82:
        parts.append(_ast_num(rng, 2, 14))
    var_pool = list(rng.choice(["x", "y", "z", "a", "b"], size=int(rng.integers(1, max_vars + 1)), replace=False))
    for v in var_pool:
        if allow_pow and rng.random() < 0.48:
            parts.append(("pow", str(v), str(int(rng.integers(2, 4)))))
        else:
            parts.append(str(v))
    return parts[0] if len(parts) == 1 else ("seq", parts)


def _ast_linear_sum(rng: np.random.Generator, var: str | None = None) -> Any:
    v = var or _ast_var(rng, ("x", "y", "z", "a", "b"))
    op = str(rng.choice(["+", "-"]))
    c1 = int(rng.integers(1, 15))
    lhs = v if c1 == 1 else ("seq", [_ast_num(rng, c1, c1), v])
    rhs = _ast_num(rng, 1, 19)
    return ("seq", [lhs, op, rhs])


def _ast_rhs_val(rng: np.random.Generator, low: int = 2, high: int = 30, zero_prob: float = 0.25) -> Any:
    if rng.random() < zero_prob:
        return "0"
    return _ast_num(rng, low, high)


def sample_expression_ast(rng: np.random.Generator) -> tuple[Any, str]:
    """Sample a compositional, balanced 2D math expression AST and its category label."""
    cat = str(rng.choice(CATEGORIES, p=[0.10, 0.11, 0.13, 0.22, 0.13, 0.07, 0.24]))

    if cat == "arithmetic":
        mode = int(rng.integers(0, 3))
        if mode == 0:
            op = str(rng.choice(["+", "-", r"\times", r"\cdot", r"\div"]))
            a = _ast_num(rng, 2, 120)
            b = _ast_num(rng, 2, 40)
            return ("seq", [a, op, b]), cat
        if mode == 1:
            op = str(rng.choice(["+", "-"]))
            return ("seq", [_ast_dec(rng), op, _ast_dec(rng)]), cat
        op1 = str(rng.choice(["+", "-"]))
        op2 = str(rng.choice([r"\times", r"\cdot", "+"]))
        return ("seq", [("paren", ("seq", [_ast_num(rng, 2, 15), op1, _ast_num(rng, 1, 12)])), op2, _ast_num(rng, 2, 9)]), cat

    if cat == "linear_eq":
        mode = int(rng.integers(0, 4))
        v = _ast_var(rng, ("x", "y", "z", "a", "b"))
        if mode == 0:
            return ("seq", [_ast_linear_sum(rng, v), "=", _ast_rhs_val(rng, 2, 35)]), cat
        if mode == 1:
            op = str(rng.choice(["+", "-"]))
            return ("seq", [_ast_num(rng, 2, 9), ("paren", ("seq", [v, op, _ast_num(rng, 1, 9)])), "=", _ast_rhs_val(rng, 4, 30)]), cat
        if mode == 2:
            mul_op = [] if rng.random() < 0.7 else [r"\cdot"]
            return ("seq", [_ast_num(rng, 2, 6), *mul_op, r"\pi", v, "=", _ast_rhs_val(rng, 4, 24)]), cat
        v2 = "y" if v == "x" else ("z" if v == "y" else "x")
        return ("seq", [_ast_num(rng, 2, 8), v, str(rng.choice(["+", "-"])), _ast_num(rng, 2, 8), v2, "=", _ast_rhs_val(rng, 5, 40)]), cat

    if cat == "polynomial_power":
        mode = int(rng.integers(0, 5))
        v = _ast_var(rng, ("x", "y", "z", "a", "b"))
        if mode == 0:
            op1 = str(rng.choice(["+", "-"]))
            op2 = str(rng.choice(["+", "-"]))
            core = ("seq", [("pow", v, "2"), op1, _ast_num(rng, 2, 9), v, op2, _ast_num(rng, 1, 12)])
            if rng.random() < 0.35:
                return ("seq", [core, "=", "0"]), cat
            return core, cat
        if mode == 1:
            c1, c2 = _ast_num(rng, 2, 18), _ast_num(rng, 2, 18)
            v1, v2 = rng.choice([("x", "y"), ("x", "z"), ("y", "z")])
            return ("seq", [c1, ("pow", str(v1), "2"), str(v2), "-", c2, str(v1), ("pow", str(v2), "2")]), cat
        if mode == 2:
            return ("seq", [("pow", "a", "2"), "+", ("pow", "b", "2"), "=", ("pow", "c", "2")]), cat
        if mode == 3:
            op = str(rng.choice(["+", "-"]))
            exp = str(int(rng.integers(2, 4)))
            return ("pow", ("paren", ("seq", [v, op, _ast_num(rng, 1, 6)])), exp), cat
        if rng.random() < 0.5:
            return ("seq", [("pow", "2", "3"), "+", ("pow", "3", "2")]), cat
        sq = int(rng.choice([4, 9, 16, 25]))
        return ("seq", [("pow", v, "2"), "-", _ast_num(rng, sq, sq), "=", "0"]), cat

    if cat == "fraction":
        mode = int(rng.integers(0, 7))
        if mode == 0:
            op = str(rng.choice(["+", "-", r"\cdot"]))
            f1 = ("frac", _ast_num(rng, 1, 9), _ast_num(rng, 2, 9))
            f2 = ("frac", _ast_num(rng, 1, 9), _ast_num(rng, 2, 9))
            return ("seq", [f1, op, f2]), cat
        if mode == 1:
            v = _ast_var(rng, ("x", "y", "z"))
            return ("seq", [("frac", _ast_linear_sum(rng, v), _ast_num(rng, 2, 9)), "=", _ast_rhs_val(rng, 2, 15)]), cat
        if mode == 2:
            v = _ast_var(rng, ("x", "y", "z"))
            num = ("seq", [("pow", v, "2"), str(rng.choice(["+", "-"])), _ast_num(rng, 1, 9)])
            den = _ast_monomial(rng, max_vars=2, allow_pow=True)
            return ("frac", num, den), cat
        if mode == 3:
            return ("frac", ("seq", [_ast_var(rng, ("a", "x")), "+", _ast_var(rng, ("b", "y", "z"))]), _ast_var(rng, ("c", "2", "z"))), cat
        if mode == 4:
            # Monomial-over-monomial fraction, e.g. \frac{2x^{2}}{6x^{2}y^{2}}
            f = ("frac", _ast_monomial(rng, max_vars=2, allow_pow=True), _ast_monomial(rng, max_vars=2, allow_pow=True))
            if rng.random() < 0.45:
                return ("seq", [f, "=", _ast_rhs_val(rng, 1, 12, zero_prob=0.55)]), cat
            return f, cat
        if mode == 5:
            # Compositional fraction product/sum with \cdot or \times: e.g. \frac{2x^{2}}{6x^{2}y^{2}} \cdot 7z = 0
            f = ("frac", _ast_monomial(rng, max_vars=2, allow_pow=True), _ast_monomial(rng, max_vars=2, allow_pow=True))
            op = str(rng.choice([r"\cdot", r"\times", "+", "-"]))
            rhs_term = (
                ("frac", _ast_monomial(rng, max_vars=1, allow_pow=True), _ast_num(rng, 2, 9))
                if rng.random() < 0.30
                else _ast_monomial(rng, max_vars=1, allow_pow=True)
            )
            if rng.random() < 0.70:
                return ("seq", [f, op, rhs_term, "=", _ast_rhs_val(rng, 1, 15, zero_prob=0.60)]), cat
            return ("seq", [f, op, rhs_term]), cat
        return ("seq", [("frac", _ast_var(rng, ("x", "y", "z")), _ast_num(rng, 2, 7)), "+", _ast_num(rng, 1, 8), "=", _ast_rhs_val(rng, 4, 15)]), cat

    if cat == "sqrt":
        mode = int(rng.integers(0, 5))
        if mode == 0:
            sq = int(rng.choice([4, 9, 16, 25, 36, 49, 64, 81]))
            return ("sqrt", _ast_num(rng, sq, sq)), cat
        if mode == 1:
            return ("seq", [("sqrt", _ast_linear_sum(rng, _ast_var(rng, ("x", "z")))), "=", _ast_rhs_val(rng, 2, 7)]), cat
        if mode == 2:
            v1, v2 = rng.choice([("x", "y"), ("x", "z")])
            return ("sqrt", ("seq", [("pow", str(v1), "2"), "+", ("pow", str(v2), "2")])), cat
        if mode == 3:
            return ("seq", [_ast_num(rng, 2, 6), ("sqrt", _ast_var(rng, ("x", "a", "z"))), "=", _ast_rhs_val(rng, 4, 18)]), cat
        return ("sqrt", ("seq", [("pow", _ast_num(rng, 2, 5), "2"), "+", ("pow", _ast_num(rng, 2, 6), "2")])), cat

    if cat == "combined_2d":
        mode = int(rng.integers(0, 4))
        if mode == 0:
            return ("seq", [("frac", ("sqrt", _ast_var(rng, ("x", "a", "z"))), _ast_num(rng, 2, 6)), "=", _ast_rhs_val(rng, 2, 8)]), cat
        if mode == 1:
            sq = int(rng.choice([4, 9, 16, 25]))
            return ("frac", ("sqrt", _ast_num(rng, sq, sq)), _ast_num(rng, 2, 6)), cat
        if mode == 2:
            return ("seq", [("sqrt", ("frac", _ast_var(rng, ("a", "x")), _ast_var(rng, ("b", "y", "z")))), "=", "c"]), cat
        return ("pow", ("paren", ("frac", _ast_var(rng, ("x", "a")), _ast_num(rng, 2, 5))), "2"), cat

    # calculus_trig
    mode = int(rng.integers(0, 6))
    v = _ast_var(rng, ("x", "y", "z"))
    trig = str(rng.choice([r"\sin", r"\cos", r"\tan"]))
    if mode == 0:
        # Definite trig or polynomial integral: \int_{0}^{\pi} \sin x dx, \int^{\pi/4} (3x^{2}+1)
        upper = r"\pi" if rng.random() < 0.4 else (
            ("frac", r"\pi", str(int(rng.choice([2, 3, 4])))) if rng.random() < 0.5 else _ast_num(rng, 2, 6)
        )
        lower = ("0" if rng.random() < 0.75 else "1") if rng.random() < 0.75 else None
        if rng.random() < 0.5:
            body = ("seq", [_ast_num(rng, 2, 5), trig, _ast_num(rng, 2, 4), v]) if rng.random() < 0.5 else ("seq", [trig, v])
        else:
            body = ("paren", ("seq", [_ast_num(rng, 2, 6), ("pow", v, "2"), "+", _ast_num(rng, 1, 5)]))
        diff = v if rng.random() < 0.65 else None
        return ("int", lower, upper, body, diff), cat

    if mode == 1:
        # Composite trig + rational integral like user's photo! \int^{\frac{\pi}{4}}(2\cos 2x + \frac{6x}{3x^{2}+1})
        low = "0" if rng.random() < 0.45 else None
        up = ("frac", r"\pi", str(int(rng.choice([2, 3, 4, 6]))))
        c1, k1 = _ast_num(rng, 2, 5), _ast_num(rng, 2, 4)
        c2, c3 = _ast_num(rng, 2, 8), _ast_num(rng, 2, 5)
        op_mid = str(rng.choice(["+", "-"]))
        frac_part = ("frac", ("seq", [c2, v]), ("seq", [c3, ("pow", v, "2"), "+", _ast_num(rng, 1, 4)]))
        body = ("paren", ("seq", [c1, str(rng.choice([r"\cos", r"\sin"])), k1, v, op_mid, frac_part]))
        diff = v if rng.random() < 0.50 else None
        return ("int", low, up, body, diff), cat

    if mode == 2:
        # Indefinite rational or ln integral: \int \frac{1}{x} dx, \int \ln(x+1)
        if rng.random() < 0.6:
            body = ("frac", _ast_num(rng, 1, 6), ("seq", [_ast_num(rng, 2, 5), ("pow", v, "2"), "+", "1"]))
        else:
            body = ("seq", [r"\ln", ("paren", ("seq", [v, "+", _ast_num(rng, 1, 5)]))])
        diff = v if rng.random() < 0.70 else None
        return ("int", None, None, body, diff), cat

    if mode == 3:
        # Integral with infinity limit: \int_{1}^{\infty} \frac{1}{x^{2}} dx
        return ("int", _ast_num(rng, 1, 3), r"\infty", ("frac", "1", ("pow", v, "2")), v), cat

    if mode == 4:
        # Standalone trig/log expressions & identities
        sub = int(rng.integers(0, 3))
        if sub == 0:
            return ("seq", [("pow", r"\sin", "2"), v, "+", ("pow", r"\cos", "2"), v, "=", "1"]), cat
        if sub == 1:
            return ("seq", [r"\ln", ("paren", ("seq", [_ast_num(rng, 2, 6), ("pow", v, "2"), "+", _ast_num(rng, 1, 5)]))]), cat
        return ("seq", [trig, ("paren", ("frac", r"\pi", str(int(rng.choice([2, 3, 4, 6])))))]), cat

    # mode 5: 2\cos 2x + 1 or \frac{\sin x}{\cos x}
    if rng.random() < 0.5:
        return ("frac", ("seq", [r"\sin", v]), ("seq", [r"\cos", v])), cat
    return ("seq", [_ast_num(rng, 2, 5), trig, _ast_num(rng, 2, 4), v, str(rng.choice(["+", "-"])), _ast_num(rng, 1, 6)]), cat


# ---------------------------------------------------------------------------
# Whole-Expression Augmentations & Rendering Helper
# ---------------------------------------------------------------------------

def _augment_expression_img(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply label-safe whole-expression geometric and stroke augmentations."""
    h, w = img.shape
    out = img.copy()

    # 1. Mild rotation (+/-8 deg) + shear (+/-0.10)
    angle = float(rng.uniform(-8.0, 8.0))
    shear = float(rng.uniform(-0.10, 0.10))
    pad_y, pad_x = 10, 16
    padded = cv2.copyMakeBorder(out, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0)
    ph, pw = padded.shape
    m_rot = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, 1.0)
    m_sh = np.array([[1.0, shear, -shear * ph / 2.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    m = (np.vstack([m_rot, [0, 0, 1]]) @ np.vstack([m_sh, [0, 0, 1]]))[:2, :]
    out = cv2.warpAffine(padded, m, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=0)

    # 2. Random stroke thickness variation (30% chance)
    r = rng.random()
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    if r < 0.18:
        out = cv2.dilate(out, k2, iterations=1)
    elif r < 0.30:
        out = cv2.erode(out, k2, iterations=1)

    # 3. Mild elastic distortion on ~35% of samples
    if rng.random() < 0.35:
        gy, gx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        dx = cv2.GaussianBlur(rng.normal(0.0, 1.0, (ph, pw)).astype(np.float32), (9, 9), 2.5) * rng.uniform(1.5, 3.0)
        dy = cv2.GaussianBlur(rng.normal(0.0, 1.0, (ph, pw)).astype(np.float32), (9, 9), 2.5) * rng.uniform(1.0, 2.2)
        out = cv2.remap(out, gx + dx, gy + dy, interpolation=cv2.INTER_LINEAR, borderValue=0)

    # 4. Pen ink-skip / broken strokes (22% chance, 1-3 tiny holes)
    if rng.random() < 0.22:
        ys, xs = np.where(out > 60)
        if len(xs) > 30:
            n_holes = int(rng.integers(1, 4))
            for _ in range(n_holes):
                pick = int(rng.integers(0, len(xs)))
                cv2.circle(out, (int(xs[pick]), int(ys[pick])), int(rng.integers(1, 4)), 0, thickness=-1)

    # 5. Stray notebook underline / pencil smudge beneath lower third of expression (18% chance)
    if rng.random() < 0.18:
        ys_u, xs_u = np.where(out > 60)
        if len(xs_u) > 40:
            xmin, xmax = int(xs_u.min()), int(xs_u.max())
            ymin, ymax = int(ys_u.min()), int(ys_u.max())
            span_w = max(12, xmax - xmin)
            ux0 = float(rng.integers(xmin, max(xmin + 1, xmax - min(span_w, 16))))
            uw = float(rng.uniform(14.0, min(55.0, float(span_w))))
            ux1 = min(float(pw - 3), ux0 + uw)
            uy = float(min(ph - 3, rng.uniform(ymin + 0.68 * (ymax - ymin), ymax + 3.0)))
            _draw_hand_stroke(
                out,
                (ux0, uy + rng.uniform(-2.0, 2.0)),
                (ux1, uy + rng.uniform(-3.0, 2.0)),
                rng,
                thickness=int(rng.integers(2, 5)),
                bend=0.05,
                tremor=0.5,
            )

    # 6. Subtle anti-aliasing / camera blur (25% chance)
    if rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.3, 0.75)))

    return out


def render_expression_sample(
    bank: GlyphBank,
    split: str,
    rng: np.random.Generator,
    augment: bool = False,
) -> tuple[np.ndarray, list[str], str]:
    """Generate one normalized (96, 384) expression image, canonical tokens, and category."""
    for _ in range(10):
        ast, cat = sample_expression_ast(rng)
        box = render_ast(ast, scale=1.0, bank=bank, split=split, rng=rng)
        if len(box.tokens) + 2 <= MAX_SEQ_LEN:
            break
    img = box.img
    if augment:
        img = _augment_expression_img(img, rng)
    norm = normalize_2d_expression(img, pad=6, rng=rng if augment else None)
    return norm, box.tokens, cat


# ---------------------------------------------------------------------------
# PyTorch Datasets (On-the-fly Train + Cached Deterministic Val/Test)
# ---------------------------------------------------------------------------

class Stage2TrainDataset(Dataset):
    """Generates fresh 2D handwritten math expressions on the fly every epoch."""

    def __init__(self, bank: GlyphBank, epoch_size: int = 24000, seed: int = 100):
        self.bank = bank
        self.epoch_size = epoch_size
        self.base_seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + self._epoch * 1_000_003 + idx)
        img, tokens, _ = render_expression_sample(self.bank, "train", rng, augment=True)
        ids = encode_tokens(tokens)
        padded = np.full(MAX_SEQ_LEN, PAD_ID, dtype=np.int64)
        padded[: len(ids)] = ids
        return image_2d_to_tensor(img), torch.from_numpy(padded)


class Stage2FixedDataset(Dataset):
    """Cached deterministic validation / test dataset."""

    def __init__(self, images: np.ndarray, token_ids: np.ndarray, categories: np.ndarray):
        self.images = images
        self.token_ids = token_ids
        self.categories = categories

    def __len__(self) -> int:
        return int(len(self.images))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return image_2d_to_tensor(self.images[idx]), torch.from_numpy(self.token_ids[idx].astype(np.int64))


def build_or_load_val_test(
    bank: GlyphBank | None = None,
    val_size: int = 1600,
    test_size: int = 1200,
    force_rebuild: bool = False,
    seed: int = 2025,
) -> tuple[Stage2FixedDataset, Stage2FixedDataset]:
    """Build or load fixed leak-free val & test expression splits."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if STAGE2_VAL_TEST_PATH.exists() and not force_rebuild:
        d = np.load(STAGE2_VAL_TEST_PATH, allow_pickle=False)
        val_ds = Stage2FixedDataset(d["val_images"], d["val_ids"], d["val_cats"])
        test_ds = Stage2FixedDataset(d["test_images"], d["test_ids"], d["test_cats"])
        return val_ds, test_ds

    if bank is None:
        bank = build_glyph_banks()

    rng = np.random.default_rng(seed)

    def _gen(split: str, count: int):
        imgs = np.zeros((count, IMG_H, IMG_W), dtype=np.uint8)
        ids = np.full((count, MAX_SEQ_LEN), PAD_ID, dtype=np.int16)
        cats: list[str] = []
        for i in range(count):
            img, toks, cat = render_expression_sample(bank, split, rng, augment=False)
            enc = encode_tokens(toks)
            imgs[i] = img
            ids[i, : len(enc)] = enc
            cats.append(cat)
        return imgs, ids, np.array(cats)

    print(f"[stage2 synth] Generating deterministic val ({val_size}) and test ({test_size}) 2D expressions...")
    val_imgs, val_ids, val_cats = _gen("val", val_size)
    test_imgs, test_ids, test_cats = _gen("test", test_size)

    np.savez_compressed(
        STAGE2_VAL_TEST_PATH,
        val_images=val_imgs,
        val_ids=val_ids,
        val_cats=val_cats,
        test_images=test_imgs,
        test_ids=test_ids,
        test_cats=test_cats,
    )
    return Stage2FixedDataset(val_imgs, val_ids, val_cats), Stage2FixedDataset(test_imgs, test_ids, test_cats)


def save_stage2_sample_grid(bank: GlyphBank, out_path: Path = STAGE2_GRID_PATH, seed: int = 99) -> Path:
    """Render 12 diverse 2D handwritten expressions + ground-truth LaTeX titles for visual review."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(4, 3, figsize=(14, 9), dpi=140)
    fig.patch.set_facecolor("#f6f4ee")

    for idx, ax in enumerate(axes.flat):
        split = "test" if idx % 2 == 0 else "train"
        img, tokens, cat = render_expression_sample(bank, split, rng, augment=(split == "train"))
        latex = tokens_to_latex(tokens)
        ax.imshow(255 - img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"[{cat}] {latex}", fontsize=9, fontfamily="monospace", pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#c5bfb0")
            sp.set_linewidth(0.9)

    fig.suptitle("Stage 2 — 96×384 2D Handwritten Math Training Samples", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    bank = build_glyph_banks()
    print(f"[stage2 synth] GlyphBank built in {time.perf_counter() - t0:.2f}s")
    grid_path = save_stage2_sample_grid(bank)
    print(f"[stage2 synth] Saved sample grid to {grid_path}")
    val_ds, test_ds = build_or_load_val_test(bank)
    print(f"[stage2 synth] Cached val={len(val_ds)}, test={len(test_ds)}")
