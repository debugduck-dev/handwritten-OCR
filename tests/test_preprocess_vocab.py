"""Preprocessing (shared by training and serving) and the Stage 2 LaTeX vocabulary."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ml.preprocess import IMG_SIZE, normalize_symbol_crop
from ml_stage2.preprocess_2d import IMG_H, IMG_W, image_2d_to_tensor, normalize_2d_expression
from ml_stage2.vocab import (
    BOS_ID,
    EOS_ID,
    MAX_SEQ_LEN,
    PAD_ID,
    decode_ids,
    encode_tokens,
    latex_to_tokens,
    tokens_to_latex,
)


def _ink_box(h: int, w: int, box: tuple[int, int, int, int], value: int = 200) -> np.ndarray:
    img = np.zeros((h, w), dtype=np.uint8)
    y0, y1, x0, x1 = box
    img[y0:y1, x0:x1] = value
    return img


# --- symbol crops (Stage 1.8) ---------------------------------------------------------------


def test_symbol_crop_shape_dtype_and_contrast() -> None:
    out = normalize_symbol_crop(_ink_box(200, 120, (20, 180, 40, 60)))
    assert out.shape == (IMG_SIZE, IMG_SIZE) and out.dtype == np.uint8
    assert out.max() == 255  # contrast stretched


def test_stroke_width_is_finite_for_solid_ink() -> None:
    from ml.preprocess import estimate_stroke_width

    solid = np.full((40, 20), 255, dtype=np.uint8)  # ink edge-to-edge, no background pixel
    width = estimate_stroke_width(solid)
    assert np.isfinite(width) and 10 <= width <= 25
    assert estimate_stroke_width(np.zeros((10, 10), dtype=np.uint8)) == 1.0


def test_symbol_crop_blank_input_is_blank_tile() -> None:
    out = normalize_symbol_crop(np.zeros((50, 50), dtype=np.uint8))
    assert out.shape == (IMG_SIZE, IMG_SIZE) and out.max() == 0


def test_symbol_crop_accepts_color_input() -> None:
    color = np.dstack([_ink_box(64, 64, (10, 50, 10, 50))] * 3)
    assert normalize_symbol_crop(color).shape == (IMG_SIZE, IMG_SIZE)


# --- 2D expressions (Stage 2/3) ------------------------------------------------------------


def test_2d_expression_fits_canvas_and_keeps_aspect_ratio() -> None:
    wide = normalize_2d_expression(_ink_box(300, 3000, (100, 200, 0, 3000)))
    assert wide.shape == (IMG_H, IMG_W) and wide.dtype == np.uint8
    ys, xs = np.where(wide > 15)
    ink_w, ink_h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    assert ink_w > 5 * ink_h  # a long flat stroke stays long and flat


def test_2d_expression_blank_and_color_inputs() -> None:
    assert normalize_2d_expression(np.zeros((40, 40), dtype=np.uint8)).max() == 0
    color = np.dstack([_ink_box(80, 200, (20, 60, 20, 180))] * 3)
    assert normalize_2d_expression(color).shape == (IMG_H, IMG_W)


def test_2d_jitter_is_deterministic_for_a_seed() -> None:
    img = _ink_box(60, 100, (10, 50, 10, 90))
    a = normalize_2d_expression(img, rng=np.random.default_rng(7))
    b = normalize_2d_expression(img, rng=np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_2d_tensor_range_and_shape() -> None:
    t = image_2d_to_tensor(np.full((IMG_H, IMG_W), 255, dtype=np.uint8))
    assert t.shape == (1, IMG_H, IMG_W) and t.dtype == torch.float32
    assert torch.allclose(t, torch.ones_like(t))
    assert torch.allclose(image_2d_to_tensor(np.zeros((IMG_H, IMG_W), dtype=np.uint8)), -torch.ones(1, IMG_H, IMG_W))


# --- vocabulary ----------------------------------------------------------------------------


def test_encode_adds_bos_eos_and_decode_strips_them() -> None:
    toks = latex_to_tokens(r"\frac{1}{2}")
    ids = encode_tokens(toks)
    assert BOS_ID in ids and EOS_ID in ids
    assert PAD_ID not in ids[: ids.index(EOS_ID)]
    assert decode_ids(ids) == toks


@pytest.mark.parametrize("latex", [r"\sqrt{x^{2}+1}", r"\int_{0}^{1}x dx", r"2\pi x=10", r"7z\cdot 3x"])
def test_latex_roundtrip_is_stable(latex: str) -> None:
    once = tokens_to_latex(latex_to_tokens(latex))
    assert tokens_to_latex(latex_to_tokens(once)) == once


@pytest.mark.parametrize("bad", ["", "   ", r"\alpha", "x&y", r"\frac{1}{2}^"])
def test_invalid_latex_raises_value_error(bad: str) -> None:
    with pytest.raises(ValueError):
        latex_to_tokens(bad)


def test_overlong_sequences_are_rejected() -> None:
    with pytest.raises(ValueError):
        latex_to_tokens("1+" * MAX_SEQ_LEN + "1")
    with pytest.raises(ValueError):
        encode_tokens(["1"] * MAX_SEQ_LEN)


def test_unknown_token_is_rejected() -> None:
    with pytest.raises(ValueError):
        encode_tokens(["x", r"\alpha"])
