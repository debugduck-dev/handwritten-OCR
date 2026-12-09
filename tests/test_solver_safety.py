"""LaTeX solver edge cases and the time-limited solver worker (pipeline/safe_solve.py)."""

from __future__ import annotations

import time

import pytest

from pipeline.latex_solver import MAX_EXPONENT, solve_latex
from pipeline.safe_solve import MAX_LATEX_CHARS, solve_latex_safe, solve_symbol_sequence_safe
from pipeline.solver import TokenSpec

# --- latex_solver edge cases -------------------------------------------------------------


@pytest.mark.parametrize(
    ("latex", "error_fragment"),
    [
        (r"\frac{1}{0}", "Division by zero"),
        (r"9^{9^{9^{9}}}", "too large"),
        (r"(x+1)^{99999}", "too large"),
        (r"x^{-500}", "too large"),
        (r"\sin^{1000}x", "too large"),
        (r"\foo{x}", "Unsupported"),
        (r"\frac{1}", "Expected"),
    ],
)
def test_solver_rejects_bad_input_with_error(latex: str, error_fragment: str) -> None:
    res = solve_latex(latex)
    assert res.kind == "error"
    assert error_fragment.lower() in (res.error or "").lower()


def test_exponent_limit_is_inclusive() -> None:
    res = solve_latex(f"2^{{{MAX_EXPONENT}}}")
    assert res.kind == "evaluation" and res.error is None
    assert solve_latex(f"2^{{{MAX_EXPONENT + 1}}}").kind == "error"


@pytest.mark.parametrize("blank", ["", "   ", "\n\n"])
def test_empty_input_is_empty_not_error(blank: str) -> None:
    assert solve_latex(blank).kind == "empty"


def test_derivation_detects_non_equivalent_steps() -> None:
    res = solve_latex("x^{2}+2x+1\n= (x+2)^{2}")
    assert res.kind == "derivation"
    assert "Not Equivalent" in res.result_text


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        (r"x^{2}-5x+6=0", "x = 2, x = 3"),
        (r"\frac{6}{4}", "3/2"),
        (r"\sqrt{16}", "4"),
        (r"2\cdot 3+4", "10"),
        (r"(2+3)\times 4", "20"),
        (r"10\div 4", "5/2"),
    ],
)
def test_common_expressions(latex: str, expected: str) -> None:
    assert solve_latex(latex).result_text == expected


def test_symbol_path_caps_raised_exponents() -> None:
    from pipeline.solver import solve_symbol_sequence

    def raised(base: str, digits: str) -> list[TokenSpec]:
        return [TokenSpec(base)] + [TokenSpec(d, is_superscript=True) for d in digits]

    res = solve_symbol_sequence(raised("9", "99999"))
    assert res.kind == "error" and "too large" in (res.error or "")
    assert solve_symbol_sequence(raised("2", "10")).result_text == "1024"
    assert solve_symbol_sequence(raised("2", str(MAX_EXPONENT))).kind != "error"

    # A raised minus sign must not slip past the cap (the LaTeX path rejects x^{-500} too).
    negative = [TokenSpec("9"), TokenSpec("sub", is_superscript=True)] + [TokenSpec("9", is_superscript=True)] * 8
    res = solve_symbol_sequence(negative)
    assert res.kind == "error" and "too large" in (res.error or "")
    small = [TokenSpec("2"), TokenSpec("sub", is_superscript=True), TokenSpec("3", is_superscript=True)]
    assert solve_symbol_sequence(small).result_text == "1/8"


def test_symbol_syntax_check_never_evaluates() -> None:
    from pipeline.solver import _is_line_syntax_valid

    t0 = time.monotonic()
    # 9^(99999999) would take hours to evaluate; a beam candidate must be rejected at once.
    assert _is_line_syntax_valid(["9", "9", "9"], [False, True, True]) is True
    assert _is_line_syntax_valid(["9"] + ["9"] * 8, [False] + [True] * 8) is False
    assert time.monotonic() - t0 < 2.0


def test_symbol_syntax_check_rejects_what_the_real_solve_cannot_parse() -> None:
    from pipeline.solver import _is_line_syntax_valid

    # Unevaluated parsing accepts an empty raised bracket (it builds a tuple); the solver does not.
    assert _is_line_syntax_valid(["x", "lparen", "rparen"], [False, True, True]) is False
    assert _is_line_syntax_valid(["x", "1", "1"], [False, True, True]) is True
    assert _is_line_syntax_valid(["2", "x", "add", "3", "eq", "7"], [False] * 6) is True


def test_multi_digit_exponents_display_as_whole_superscripts() -> None:
    import sympy as sp

    from pipeline.solver import _pretty_sympy_str

    x = sp.Symbol("x")
    assert _pretty_sympy_str(x**12 - 1) == "x¹² - 1"
    assert _pretty_sympy_str(3 * x**2) == "3x²"


def test_false_identity_renders_neq_symbol() -> None:
    from pipeline.solver import solve_symbol_sequence

    res = solve_symbol_sequence(["3", "add", "4", "eq", "8"])
    assert res.exact_latex == r"7 \neq 8"  # a single backslash: KaTeX renders ≠


# --- safe_solve worker ---------------------------------------------------------------------


def test_safe_solve_matches_direct_solver() -> None:
    for latex in (r"\frac{x+3}{2}=5", r"\int_{0}^{\pi}\sin x dx", r"12x^{2}y-18xy^{2}"):
        direct, safe = solve_latex(latex), solve_latex_safe(latex)
        assert (safe.kind, safe.result_text) == (direct.kind, direct.result_text)


def test_safe_solve_rejects_overlong_input_without_solving() -> None:
    res = solve_latex_safe("1+" * MAX_LATEX_CHARS)
    assert res.kind == "error" and "too long" in res.error


def test_safe_solve_times_out_then_recovers() -> None:
    # A legal expression whose expansion is far too large to finish in time.
    t0 = time.monotonic()
    res = solve_latex_safe(r"(x+y+z+a+b+c+d)^{60}=1", timeout=1.5)
    elapsed = time.monotonic() - t0
    assert res.kind == "error" and "longer than" in res.error
    assert elapsed < 10, f"timeout took {elapsed:.1f}s"

    # The worker is restarted transparently for the next call.
    assert solve_latex_safe("2+3").result_text == "5"


def test_waiting_behind_another_solve_counts_toward_the_timeout() -> None:
    import threading

    slow = threading.Thread(target=solve_latex_safe, args=(r"(x+y+z+a+b+c+d)^{60}=1",), kwargs={"timeout": 3.0})
    slow.start()
    time.sleep(0.5)  # let the slow solve take the worker
    t0 = time.monotonic()
    res = solve_latex_safe("1+1", timeout=1.0)
    waited = time.monotonic() - t0
    slow.join()
    assert res.kind == "error" and "longer than" in res.error
    assert waited < 2.0, f"queued call waited {waited:.1f}s for a 1s limit"
    assert solve_latex_safe("1+1").result_text == "2"


def test_safe_symbol_solver_accepts_tokens_and_dicts() -> None:
    assert solve_symbol_sequence_safe(["3", "add", "4"]).result_text == "7"
    tokens = [TokenSpec("2"), TokenSpec("x"), TokenSpec("eq"), TokenSpec("8")]
    assert solve_symbol_sequence_safe(tokens).result_text == "x = 4"
    dicts = [{"class_name": c, "line_index": 0, "is_superscript": False} for c in ("6", "mul", "7")]
    assert solve_symbol_sequence_safe(dicts).result_text == "42"
