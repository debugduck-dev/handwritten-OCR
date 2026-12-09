r"""Automated test suite for Stage 2: Vocab, LaTeX->SymPy solver, 2D recognition, and FastAPI routes."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np
import pytest

from ml_stage2.synth_2d import build_glyph_banks, render_ast
from ml_stage2.vocab import VOCAB_SIZE, decode_ids, encode_tokens, latex_to_tokens, tokens_to_latex
from pipeline.latex_solver import are_latex_equivalent, solve_latex


def test_vocab_roundtrip() -> None:
    assert VOCAB_SIZE == 42
    cases = [
        [r"\frac", "{", "x", "+", "3", "}", "{", "2", "}", "=", "5"],
        [r"\sqrt", "{", "x", "^", "{", "2", "}", "+", "y", "^", "{", "2", "}", "}"],
        ["2", r"\pi", "x", "=", "1", "0"],
        [r"\frac", "{", "2", "x", "^", "{", "2", "}", "}", "{", "6", "x", "^", "{", "2", "}", "y", "^", "{", "2", "}", "}", r"\cdot", "7", "z", "=", "0"],
        [r"\int", "_", "{", "0", "}", "^", "{", r"\pi", "}", r"\sin", "x", "d", "x"],
    ]
    for toks in cases:
        enc = encode_tokens(toks)
        dec = decode_ids(enc)
        assert dec == toks, f"Roundtrip failed: {toks} -> {enc} -> {dec}"
    assert tokens_to_latex(["2", r"\pi", "x"]) == r"2\pi x"
    assert tokens_to_latex(["7", "z", r"\cdot", "3", "x"]) == r"7z\cdot 3x"
    assert latex_to_tokens(r"\frac{2x^2}{6x^{2}y^2}\cdot 7z=0") == [
        r"\frac", "{", "2", "x", "^", "{", "2", "}", "}", "{", "6", "x", "^", "{", "2", "}", "y", "^", "{", "2", "}", "}",
        r"\cdot", "7", "z", "=", "0",
    ]
    assert latex_to_tokens(r"\int_0^\pi \sin x dx") == [r"\int", "_", "{", "0", "}", "^", "{", r"\pi", "}", r"\sin", "x", "d", "x"]
    print("  [PASS] Stage 3 vocab roundtrip & spacing checks (42 tokens)")


def test_latex_solver() -> None:
    cases = [
        (r"\frac{1}{2}+\frac{1}{3}", "evaluation", "5/6"),
        (r"\frac{x+3}{2}=5", "equation", "x = 7"),
        (r"\sqrt{x+4}=3", "equation", "x = 5"),
        (r"\sqrt{3^{2}+4^{2}}", "evaluation", "5"),
        (r"12x^{2}y-18xy^{2}", "factored", "6xy(2x - 3y)"),
        (r"2x+5=13", "equation", "x = 4"),
        (r"3y-7=8", "equation", "y = 5"),
        (r"x^{2}-9=0", "equation", "x = -3, x = 3"),
        (r"2\pi x=10", "equation", "x = 5/pi"),
        (r"(\frac{3}{2})^{2}", "evaluation", "9/4"),
        ("12x^{2}y-18xy^{2}\n= 6xy(2x - 3y)", "derivation", "Step Verified ✓ (Equal)"),
        (r"4(x-2)=12", "equation", "x = 5"),
        (r"\frac{2x^{2}}{6x^{2}y^{2}}\cdot 7z=0", "equation", "7*z/(3*y^2) = 0"),
        (r"\int_{0}^{\pi}\sin x dx", "evaluation", "2"),
        (r"\int (2\cos 2x + \frac{6x}{3x^{2}+1}) dx", "integral", "log(3*x^2 + 1) + sin(2*x) + C"),
        (r"\int_{0}^{\frac{\pi}{4}}(2\cos 2x+\frac{6x}{3x^{2}+1})dx", "evaluation", "1 + log(1 + 3*pi^2/16)"),
        (r"\sin^{2}x + \cos^{2}x = 1", "identity", "True (Identity ✓)"),
    ]
    for latex, expected_kind, expected_res in cases:
        res = solve_latex(latex)
        assert res.kind == expected_kind, f"{latex}: expected kind={expected_kind}, got {res.kind} (err={res.error})"
        assert res.result_text == expected_res, f"{latex}: expected {expected_res!r}, got {res.result_text!r}"

    assert are_latex_equivalent(r"\frac{x+3}{2}=5", r"\frac{3+x}{2}=5")
    assert are_latex_equivalent(r"2x+5=13", r"2x=8")
    assert not are_latex_equivalent(r"\frac{x+3}{2}=5", r"\frac{x+2}{2}=5")
    print(f"  [PASS] LaTeX -> SymPy solver: {len(cases)}/{len(cases)} cases + equivalence checks passed")


def _render_paper_png_bytes(img_white_on_black: np.ndarray) -> bytes:
    pad = 24
    padded = cv2.copyMakeBorder(img_white_on_black, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    paper = 255 - padded
    ok, buf = cv2.imencode(".png", paper)
    assert ok
    return buf.tobytes()


@pytest.mark.slow
def test_end_to_end_2d_recognition() -> None:
    from pipeline.recognizer_2d import MathRecognizer2D

    rec = MathRecognizer2D()
    assert rec.loaded, "Stage 2 checkpoint not found! Run `python -m ml_stage2.train` first."

    bank = build_glyph_banks(seed=42)
    rng = np.random.default_rng(2025)

    test_cases = [
        ("frac_eq", ("seq", [("frac", ("seq", ["x", "+", "3"]), "2"), "=", "5"]), "x = 7"),
        ("frac_sum", ("seq", [("frac", "1", "2"), "+", ("frac", "1", "3")]), "5/6"),
        ("sqrt_eq", ("seq", [("sqrt", ("seq", ["x", "+", "4"])), "=", "3"]), "x = 5"),
        ("poly_factor", ("seq", ["1", "2", ("pow", "x", "2"), "y", "-", "1", "8", "x", ("pow", "y", "2")]), "6xy(2x - 3y)"),
        ("touching_linear", ("seq", ["2", "x", "+", "5", "=", "1", "3"]), "x = 4"),
        ("combined_sqrt_frac", ("frac", ("sqrt", ("seq", ["1", "6"])), "2"), "2"),
        (
            "frac_cdot_z_eq_0",
            ("seq", [("frac", ("seq", ["2", ("pow", "x", "2")]), ("seq", ["6", ("pow", "x", "2"), ("pow", "y", "2")])), r"\cdot", "7", "z", "=", "0"]),
            "7*z/(3*y^2) = 0",
        ),
        (
            "int_sin_pi",
            ("int", "0", r"\pi", ("seq", [r"\sin", "x"]), "x"),
            "2",
        ),
        (
            "int_cos_frac",
            ("int", None, None, ("paren", ("seq", ["2", r"\cos", "2", "x", "+", ("frac", ("seq", ["6", "x"]), ("seq", ["3", ("pow", "x", "2"), "+", "1"]))])), "x"),
            "log(3*x^2 + 1) + sin(2*x) + C",
        ),
    ]

    passed = 0
    for name, ast, expected_ans in test_cases:
        box = render_ast(ast, scale=1.0, bank=bank, split="test", rng=rng)
        img = box.img
        if name == "touching_linear":
            # Squeeze characters horizontally slightly to simulate touching handwriting
            h, w = img.shape
            img = cv2.resize(img, (max(20, int(w * 0.88)), h), interpolation=cv2.INTER_AREA)
        png_bytes = _render_paper_png_bytes(img)
        res = rec.recognize(png_bytes, source_mode="canvas")
        ok = res["result_text"] == expected_ans
        passed += int(ok)
        print(f"    - {name:20s}: pred={res['latex']:22s} | ans={res['result_text']:16s} (exp {expected_ans}) [{'OK' if ok else 'FAIL'}]")

    assert passed >= 8, f"Only {passed}/9 end-to-end Stage 3 test expressions passed"
    print(f"  [PASS] End-to-end 2D Transformer recognition: {passed}/9 unseen test expressions passed")


@pytest.mark.slow
def test_fastapi_stage2_routes() -> None:
    import asyncio
    from io import BytesIO

    from fastapi import UploadFile

    from app.server import (
        SolveLatexRequest,
        Stage2FeedbackRequest,
        get_artifact,
        index,
        model_info,
        recognize_2d,
        save_stage2_feedback,
        solve_latex_override,
        stage2_info,
    )
    from ml_stage2.finetune_2d import USER_STAGE2_DIR

    resp = index()
    assert resp.status_code == 200 and str(resp.path).endswith("index.html")

    info = model_info()
    assert "stage2" in info and info["stage2"]["loaded"] is True
    s2 = stage2_info()
    assert s2["loaded"] is True
    assert s2["metrics"].get("grid_width") == 48
    assert s2["metrics"].get("visual_tokens") == 576

    solve_res = solve_latex_override(SolveLatexRequest(latex=r"\frac{x+3}{2}=5"))
    assert solve_res["result_text"] == "x = 7"

    art = get_artifact("stage2_curves.png")
    assert str(art.path).endswith("stage2_curves.png")

    bank = build_glyph_banks(seed=42)
    rng = np.random.default_rng(2025)
    box = render_ast(("seq", [("frac", ("seq", ["x", "+", "3"]), "2"), "=", "5"]), scale=1.0, bank=bank, split="test", rng=rng)
    png_bytes = _render_paper_png_bytes(box.img)
    upload = UploadFile(filename="eq.png", file=BytesIO(png_bytes))
    rec_res = asyncio.run(recognize_2d(file=upload, source_mode="canvas"))
    assert rec_res["engine"] == "stage2_transformer"
    assert rec_res["kind"] == "equation"
    assert rec_res["result_text"] == "x = 7"
    assert rec_res["normalized_2d_b64"].startswith("data:image/png;base64,")
    assert len(rec_res["tokens"]) >= 5

    # Test /api/stage2-feedback save & clean up temporary test artifact afterwards
    before_files = set(USER_STAGE2_DIR.glob("u2d_*")) if USER_STAGE2_DIR.exists() else set()
    try:
        fb_res = save_stage2_feedback(
            Stage2FeedbackRequest(normalized_2d_b64=rec_res["normalized_2d_b64"], latex=r"\frac{x+3}{2} = 5")
        )
        assert fb_res["saved"] == 1 and fb_res["canonical_latex"] == r"\frac{x+3}{2}=5"
    finally:
        if USER_STAGE2_DIR.exists():
            for p in USER_STAGE2_DIR.glob("u2d_*"):
                if p not in before_files:
                    p.unlink(missing_ok=True)

    print("  [PASS] FastAPI Stage 2 routes (/api/stage2-info, /api/recognize-2d, /api/solve-latex, /api/stage2-feedback)")


if __name__ == "__main__":
    print("=== Running Stage 2 Verification Suite ===")
    test_vocab_roundtrip()
    test_latex_solver()
    test_end_to_end_2d_recognition()
    test_fastapi_stage2_routes()
    print("=== ALL STAGE 2 CHECKS PASSED ===")
