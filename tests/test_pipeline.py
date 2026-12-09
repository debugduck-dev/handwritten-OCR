"""End-to-end verification tests for segmentation, MathSymbolCNN, SymPy solver, and FastAPI."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from ml.classes import CLASS_TO_IDX
from ml.dataset import build_or_load_dataset, synthesize_operator
from pipeline.recognizer import MathRecognizer
from pipeline.solver import TokenSpec, beam_decode_line, solve_symbol_sequence


def render_handwritten_equation(
    symbols: list[str],
    x_test: np.ndarray,
    y_test: np.ndarray,
    rng: np.random.Generator,
    photo_style: bool = False,
) -> bytes:
    """Compose a realistic handwritten equation PNG from untouched test digits + fresh operators."""
    tile_h = 84
    spacing = 24
    margin_x = 48
    margin_y = 60
    width = margin_x * 2 + len(symbols) * (tile_h + spacing)
    height = tile_h + margin_y * 2

    ink_canvas = np.zeros((height, width), dtype=np.uint8)
    cursor_x = margin_x

    for sym in symbols:
        if sym.isdigit():
            cls_idx = CLASS_TO_IDX[sym]
            candidates = np.where(y_test == cls_idx)[0]
            tile32 = x_test[int(rng.choice(candidates))]
        else:
            tile32 = synthesize_operator(sym, rng)

        # Trim 32x32 tile tightly and scale up to natural handwriting size
        ys, xs = np.where(tile32 > 15)
        tight = tile32[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        h, w = tight.shape

        # Scale operators slightly shorter than tall digits, just like real handwriting
        target_max = tile_h if sym not in ("sub", "eq", "add", "mul") else int(tile_h * 0.65)
        scale = target_max / float(max(h, w))
        nw = max(8, int(round(w * scale)))
        nh = max(6, int(round(h * scale)))
        resized = cv2.resize(tight, (nw, nh), interpolation=cv2.INTER_CUBIC)

        y0 = (height - nh) // 2 + int(rng.integers(-6, 7))
        ink_canvas[y0:y0 + nh, cursor_x:cursor_x + nw] = np.maximum(
            ink_canvas[y0:y0 + nh, cursor_x:cursor_x + nw], resized
        )
        cursor_x += nw + spacing + int(rng.integers(-3, 8))

    if not photo_style:
        # Clean dark ink on transparent PNG (identical to HTML canvas export!)
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[:, :, 0] = 24
        rgba[:, :, 1] = 24
        rgba[:, :, 2] = 27
        rgba[:, :, 3] = ink_canvas
        ok, buf = cv2.imencode(".png", rgba)
        assert ok
        return buf.tobytes()

    # Simulated phone photo: warm paper + lighting shadow gradient + mild camera noise
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    paper = 232.0 - 38.0 * (xx / width) - 18.0 * (yy / height)
    paper += rng.normal(0.0, 2.5, size=(height, width))
    ink_f = ink_canvas.astype(np.float32) / 255.0
    photo = np.clip(paper * (1.0 - 0.82 * ink_f), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", photo)
    assert ok
    return buf.tobytes()


def test_solver_logic() -> None:
    """Verify SymPy evaluation, equation solving, and mul-vs-x context rules."""
    cases = [
        (["1", "4", "add", "2", "8"], "42"),
        (["6", "mul", "7"], "42"),
        (["6", "x", "7"], "42"),  # x between digits -> multiply!
        (["1", "8", "div", "3"], "6"),
        (["9", "add", "5", "eq"], "14"),  # trailing '='
        (["3", "lparen", "4", "add", "2", "rparen"], "18"),
        (["2", "x", "add", "5", "eq", "1", "3"], "x = 4"),
        (["2", "mul", "add", "5", "eq", "1", "3"], "x = 4"),  # mul before '+' -> variable x!
        (["3", "lparen", "x", "sub", "2", "rparen", "eq", "9"], "x = 5"),
        (["3", "add", "4", "eq", "7"], "True (7 = 7)"),
    ]
    for seq, expected in cases:
        res = solve_symbol_sequence(seq)
        assert res.result_text == expected, f"Expected {expected!r} for {seq}, got {res.result_text!r} (err={res.error})"

    # Stage 1.5: y variable, superscripts, factoring, auto-close ')', and multi-line derivation
    poly_tokens = [
        TokenSpec("1"), TokenSpec("2"), TokenSpec("x"), TokenSpec("2", is_superscript=True), TokenSpec("y"),
        TokenSpec("sub"),
        TokenSpec("1"), TokenSpec("8"), TokenSpec("x"), TokenSpec("y"), TokenSpec("2", is_superscript=True),
    ]
    poly_res = solve_symbol_sequence(poly_tokens)
    assert poly_res.kind == "factored" and poly_res.result_text == "6xy(2x - 3y)", (
        f"Expected factored '6xy(2x - 3y)', got {poly_res}"
    )

    deriv_tokens = poly_tokens + [
        TokenSpec("eq", line_index=1),
        TokenSpec("6", line_index=1), TokenSpec("x", line_index=1), TokenSpec("y", line_index=1),
        TokenSpec("lparen", line_index=1),
        TokenSpec("2", line_index=1), TokenSpec("x", line_index=1),
        TokenSpec("sub", line_index=1),
        TokenSpec("3", line_index=1), TokenSpec("y", line_index=1),
        # Intentionally omit closing ')' to verify auto-close!
    ]
    deriv_res = solve_symbol_sequence(deriv_tokens)
    assert deriv_res.kind == "derivation" and "Step Verified" in deriv_res.result_text, (
        f"Expected derivation verified, got {deriv_res}"
    )
    print(f"[PASS] Solver logic ({len(cases) + 2}/{len(cases) + 2} cases, incl. superscripts, factoring & multi-line)")


def test_end_to_end_pipeline() -> None:
    """Run full Canvas/Photo -> OpenCV Segmenter -> MathSymbolCNN -> SymPy tests."""
    ds = build_or_load_dataset()
    x_test, y_test = ds["x_test"], ds["y_test"]
    rec = MathRecognizer()
    assert rec.loaded, "Trained checkpoint checkpoints/math_cnn.pt must exist!"

    rng = np.random.default_rng(2026)

    equations = [
        ("canvas", ["2", "4", "add", "1", "7"], "41"),
        ("canvas", ["8", "mul", "6", "eq"], "48"),
        ("canvas", ["3", "6", "div", "4"], "9"),
        ("canvas", ["lparen", "9", "sub", "3", "rparen", "mul", "5"], "30"),
        ("canvas", ["2", "x", "add", "5", "eq", "1", "3"], "x = 4"),
        ("canvas", ["3", "x", "sub", "6", "eq", "9"], "x = 5"),
        ("canvas", ["2", "y", "add", "4", "eq", "1", "0"], "y = 3"),
        ("photo", ["1", "5", "add", "2", "7"], "42"),
    ]

    passed = 0
    for mode, syms, expected in equations:
        img_bytes = render_handwritten_equation(syms, x_test, y_test, rng, photo_style=(mode == "photo"))
        out = rec.recognize(img_bytes, source_mode=mode)
        ok = out["result_text"] == expected
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] ({mode:6s}) expected={expected:<8s} | "
            f"expr='{out['display_expression']}' -> '{out['result_text']}' ({out['inference_ms']} ms)"
        )
        if ok:
            passed += 1

    assert passed == len(equations), f"Only {passed}/{len(equations)} end-to-end equations matched."
    print(f"[PASS] End-to-end pipeline ({passed}/{len(equations)} handwritten equations)")


def test_fastapi_routes() -> None:
    """Smoke-test FastAPI route handlers directly without extra HTTP test dependencies."""
    from app.server import SolveRequest, get_artifact, index, model_info, solve_override

    home_resp = index()
    assert str(home_resp.path).endswith("index.html")

    info = model_info()
    assert info["loaded"] is True
    assert len(info["classes"]) == 20

    solved = solve_override(SolveRequest(classes=["2", "x", "add", "5", "eq", "1", "3"]))
    assert solved["result_text"] == "x = 4"

    solved_toks = solve_override(
        SolveRequest(
            tokens=[
                {"class_name": "2", "line_index": 0, "is_superscript": False},
                {"class_name": "y", "line_index": 0, "is_superscript": False},
                {"class_name": "eq", "line_index": 0, "is_superscript": False},
                {"class_name": "8", "line_index": 0, "is_superscript": False},
            ]
        )
    )
    assert solved_toks["result_text"] == "y = 4"

    for art_name in ("confusion_matrix.png", "training_curves.png", "sample_grid.png"):
        art = get_artifact(art_name)
        assert str(art.path).endswith(art_name)

    print("[PASS] FastAPI route handlers (/, /api/model-info, /api/solve, /artifacts/*)")


def test_beam_search_and_noise() -> None:
    """Verify syntax-guided beam search rescues low-conf errors and 'noise' tokens are skipped."""
    # Simulated uncertain '=' (0.52) vs '+' (0.35) in "2 ? 5 = 7" -> beam search rescues "2 + 5 = 7"
    fake_top_k = [
        [{"class_name": "2", "confidence": 0.96}, {"class_name": "3", "confidence": 0.02}],
        [{"class_name": "eq", "confidence": 0.52}, {"class_name": "add", "confidence": 0.35}, {"class_name": "7", "confidence": 0.05}],
        [{"class_name": "5", "confidence": 0.95}, {"class_name": "3", "confidence": 0.02}],
        [{"class_name": "eq", "confidence": 0.94}, {"class_name": "sub", "confidence": 0.03}],
        [{"class_name": "7", "confidence": 0.96}, {"class_name": "1", "confidence": 0.02}],
    ]
    best_cls, notes = beam_decode_line(fake_top_k, [False] * 5)
    assert best_cls == ["2", "add", "5", "eq", "7"], f"Expected beam rescue to '+', got {best_cls}"
    assert notes, "Expected a beam search rescue note"

    # Noise tokens inside a sequence are safely ignored while keeping resolved_classes aligned
    res_noise = solve_symbol_sequence(["noise", "3", "add", "4", "noise"])
    assert res_noise.result_text == "7"
    assert res_noise.resolved_classes == ["noise", "3", "add", "4", "noise"]
    print("[PASS] Beam search rescue & 'noise' token handling")


def test_real_user_photo() -> None:
    """Optional test on a local notebook photo via HANDWRITTEN_MATH_TEST_PHOTO env var."""
    env_path = os.environ.get("HANDWRITTEN_MATH_TEST_PHOTO", "").strip()
    if not env_path:
        print("[SKIP] Set HANDWRITTEN_MATH_TEST_PHOTO to test on a local notebook photo.")
        return

    photo_path = Path(env_path)
    if not photo_path.exists():
        print(f"[SKIP] Photo not found: {photo_path}")
        return

    rec = MathRecognizer()
    img_bytes = photo_path.read_bytes()

    # 1. Uncropped (relies on auto border-clutter removal + multi-line + superscripts)
    out_full = rec.recognize(img_bytes, source_mode="photo")
    print(
        f"  [PHOTO FULL] syms={len(out_full['symbols'])} | "
        f"expr={out_full['display_expression']!r} -> {out_full['result_text']!r} ({out_full['inference_ms']} ms)"
    )

    # 2. Cropped to Line 1 + Line 2 math region
    out_crop = rec.recognize(img_bytes, source_mode="photo", crop_box=(0.16, 0.43, 0.62, 0.22))
    print(
        f"  [PHOTO CROP] syms={len(out_crop['symbols'])} | "
        f"expr={out_crop['display_expression']!r} -> {out_crop['result_text']!r} ({out_crop['inference_ms']} ms)"
    )

    for label, out in (("PHOTO FULL", out_full), ("PHOTO CROP", out_crop)):
        assert len(out["symbols"]) == 21, f"{label}: Expected 21 math symbols, got {len(out['symbols'])}"
        assert out["display_expression"] == "12x²y - 18xy²\n= 6xy(2x - 3y", (
            f"{label}: Unexpected expression {out['display_expression']!r}"
        )
        assert out["kind"] == "derivation" and "Step Verified" in out["result_text"], (
            f"{label}: Expected Step Verified derivation, got {out['kind']} / {out['result_text']!r}"
        )
    print("[PASS] Real user notebook photo (21/21 symbols, both full & cropped)")


if __name__ == "__main__":
    test_solver_logic()
    test_beam_search_and_noise()
    test_end_to_end_pipeline()
    test_fastapi_routes()
    test_real_user_photo()
    print("\nAll Stage 1.8 tests passed!")
