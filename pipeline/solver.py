"""Context-aware math expression parser, superscript builder, and SymPy solver.

Lesson note — Neural Perception + Symbolic Reasoning:
    A pixel classifier tells us WHAT each individual tile looks like ('2', 'x', 'y').
    Turning those raw predictions into valid algebra requires three symbolic layers:
      1. Context disambiguation: '×' vs 'x' from surrounding digits/variables.
      2. 2D geometry -> 1D syntax: raised smaller neighbors become exponents ('**(...)'),
         multi-line derivations starting with '=' verify step-by-step algebra, and
         missing trailing ')' are auto-closed safely.
      3. SymPy execution: evaluates arithmetic, factors polynomials (e.g.
         12x²y - 18xy² -> 6xy(2x - 3y)), and solves equations for x or y.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from ml.classes import CLASS_TO_DISPLAY, CLASS_TO_TOKEN, DIGIT_CLASSES, NOISE_CLASS, VARIABLE_CLASSES
from pipeline.latex_solver import MAX_EXPONENT

TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
X_SYM = sp.Symbol("x")
Y_SYM = sp.Symbol("y")
LOCAL_DICT = {"x": X_SYM, "y": Y_SYM}

SUPERSCRIPT_MAP: dict[str, str] = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "add": "⁺",
    "sub": "⁻",
    "lparen": "⁽",
    "rparen": "⁾",
    "x": "ˣ",
    "y": "ʸ",
}

_NEQ = r"\neq"  # kept outside f-strings: backslashes in f-string expressions need Python 3.12+


@dataclass
class TokenSpec:
    """One classified symbol with its reading line and superscript flag."""

    class_name: str
    line_index: int = 0
    is_superscript: bool = False


@dataclass
class SolveResult:
    """Structured result from parsing and solving a sequence of recognized symbols."""

    resolved_classes: list[str]
    display_expression: str
    sympy_expression: str
    kind: str  # "evaluation" | "equation" | "identity" | "simplified" | "factored" | "derivation" | "error" | "empty"
    result_text: str
    exact_latex: str
    decimal_value: str | None = None
    notes: list[str] | None = None
    error: str | None = None


def disambiguate_mul_vs_x(
    raw_classes: list[str],
    is_superscripts: Sequence[bool] | None = None,
) -> tuple[list[str], list[str]]:
    """Resolve 'mul' vs 'x' using surrounding math syntax context."""
    resolved = list(raw_classes)
    notes: list[str] = []
    n = len(resolved)

    for i, cls in enumerate(resolved):
        if cls not in ("mul", "x"):
            continue

        prev_c = resolved[i - 1] if i > 0 else None
        next_c = resolved[i + 1] if i + 1 < n else None
        next_is_sup = bool(is_superscripts[i + 1]) if (is_superscripts and i + 1 < n) else False

        # An exponent can only sit on a variable/digit, never on a binary '×' operator!
        if next_is_sup:
            if cls != "x":
                resolved[i] = "x"
                notes.append(f"Symbol #{i + 1}: interpreted as variable 'x' before exponent.")
            continue

        # Adjacent to 'y' (e.g., 6xy, 18xy²) -> almost certainly variable 'x', not '6*y'
        if prev_c == "y" or next_c == "y":
            if cls != "x":
                resolved[i] = "x"
                notes.append(f"Symbol #{i + 1}: interpreted as variable 'x' beside 'y'.")
            continue

        # Cannot be binary multiplication at start or right after an operator / '(' / '='
        if prev_c in (None, "add", "sub", "mul", "div", "lparen", "eq"):
            if cls != "x":
                resolved[i] = "x"
                notes.append(f"Symbol #{i + 1}: interpreted as variable 'x' from context.")
            continue

        # Cannot be binary multiplication at end or right before '+', '-', '÷', ')', '='
        if next_c in (None, "add", "sub", "div", "rparen", "eq"):
            if cls != "x":
                resolved[i] = "x"
                notes.append(f"Symbol #{i + 1}: interpreted as variable 'x' from context.")
            continue

        # Between two digits (e.g. '6 × 7') or ') × 3' -> multiplication
        if prev_c in (DIGIT_CLASSES | {"rparen"}) and next_c in DIGIT_CLASSES:
            if cls != "mul":
                resolved[i] = "mul"
                notes.append(f"Symbol #{i + 1}: interpreted as '×' between numbers.")
            continue

        if prev_c == "rparen" and next_c == "lparen":
            if cls != "mul":
                resolved[i] = "mul"
                notes.append(f"Symbol #{i + 1}: interpreted as '×' between groups.")

    return resolved, notes


def detect_superscripts(
    classes: Sequence[str],
    deskew_rects: Sequence[tuple[float, float, float, float]],
    line_indices: Sequence[int],
) -> list[bool]:
    """Detect raised exponent tokens (like x², y²) from deskewed bounding geometry."""
    n = len(classes)
    flags = [False] * n
    if n == 0:
        return flags

    # Group symbol indices by reading line
    lines: dict[int, list[int]] = {}
    for idx, line_idx in enumerate(line_indices):
        lines.setdefault(line_idx, []).append(idx)

    for idxs in lines.values():
        non_dash_heights = [
            deskew_rects[i][3] - deskew_rects[i][1]
            for i in idxs
            if classes[i] not in ("sub", "eq")
        ]
        all_heights = [deskew_rects[i][3] - deskew_rects[i][1] for i in idxs]
        if not non_dash_heights:
            non_dash_heights = all_heights
        sorted_h = sorted(non_dash_heights)
        line_med_h = max(10.0, float(sorted_h[len(sorted_h) // 2]))

        baseline_cys = [
            0.5 * (deskew_rects[i][1] + deskew_rects[i][3])
            for i in idxs
            if classes[i] not in ("sub", "eq", "y")
        ]
        if not baseline_cys:
            baseline_cys = [0.5 * (deskew_rects[i][1] + deskew_rects[i][3]) for i in idxs]
        sorted_cy = sorted(baseline_cys)
        line_med_cy = float(sorted_cy[len(sorted_cy) // 2])

        base_idx: int | None = None
        for pos, i in enumerate(idxs):
            cls = classes[i]
            left, t, r, b = deskew_rects[i]
            h = b - t
            cy = 0.5 * (t + b)

            if base_idx is None:
                base_idx = i
                continue

            base_cls = classes[base_idx]
            bl, bt, br, bb = deskew_rects[base_idx]
            bh = bb - bt
            bcy = 0.5 * (bt + bb)

            # Multi-character superscript continuation (e.g. x^12 or x^-2)
            prev_i = idxs[pos - 1]
            if flags[prev_i] and cls in (DIGIT_CLASSES | VARIABLE_CLASSES):
                pl, pt, pr, pb = deskew_rects[prev_i]
                ph = pb - pt
                pcy = 0.5 * (pt + pb)
                if (
                    abs(cy - pcy) < 0.45 * max(ph, 12.0)
                    and cy < bcy
                    and cy < line_med_cy - 0.25 * line_med_h
                    and h < 0.90 * line_med_h
                    and (left - pr) <= 1.2 * line_med_h
                ):
                    flags[i] = True
                    continue

            is_candidate_base = base_cls in (DIGIT_CLASSES | VARIABLE_CLASSES | {"rparen"})
            is_candidate_sup = cls in (DIGIT_CLASSES | VARIABLE_CLASSES | {"sub"})
            gap_x = left - br

            sub_ok = True
            if cls == "sub":
                sub_ok = gap_x <= 0.60 * line_med_h and cy < line_med_cy - 0.35 * line_med_h

            if (
                is_candidate_base
                and is_candidate_sup
                and sub_ok
                and left >= bl
                and gap_x <= 1.45 * line_med_h
                and cy < line_med_cy - 0.25 * line_med_h
                and cy < bt + 0.35 * bh
                and b < bcy + 0.18 * bh
                and (h < 0.88 * line_med_h or cy < bt)
            ):
                flags[i] = True
                continue

            base_idx = i

    return flags


def _format_sympy_value(val: sp.Expr) -> tuple[str, str | None]:
    """Return (clean_exact_string, optional_decimal_string)."""
    simplified = sp.simplify(val)
    exact_str = _pretty_sympy_str(simplified)
    dec_str: str | None = None

    if simplified.is_number and not simplified.is_Integer:
        try:
            fval = float(simplified.evalf())
            if abs(fval) < 1e12:
                dec_str = f"{fval:.6g}"
        except Exception:
            dec_str = None
    return exact_str, dec_str


_SUPERSCRIPT_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _pretty_sympy_str(expr: sp.Expr) -> str:
    """Format a SymPy expression cleanly for display (e.g. 6*x*y*(2*x - 3*y) -> 6xy(2x - 3y))."""
    s = str(expr)
    # Replace '**2', '**12', etc. with Unicode superscripts (whole numbers at once) before stripping '*'
    s = re.sub(r"\*\*(\d+)", lambda m: m.group(1).translate(_SUPERSCRIPT_DIGITS), s)
    s = s.replace("**", "^").replace("*", "")
    return s


def _line_to_display(tokens: list[TokenSpec]) -> str:
    """Format one line's TokenSpecs into human-friendly math with Unicode superscripts."""
    out: list[str] = []
    spaced = {"add", "sub", "mul", "div", "eq"}
    for i, tok in enumerate(tokens):
        c = tok.class_name
        if tok.is_superscript:
            out.append(SUPERSCRIPT_MAP.get(c, CLASS_TO_DISPLAY[c]))
            continue

        sym = CLASS_TO_DISPLAY[c]
        if c in spaced:
            prev_c = tokens[i - 1].class_name if i > 0 else None
            if c == "sub" and (i == 0 or prev_c in ("lparen", "eq", "add", "sub", "mul", "div")):
                out.append("-")
            else:
                out.append(f" {sym} ")
        else:
            out.append(sym)
    return "".join(out).strip()


def _line_to_sympy_str(tokens: list[TokenSpec], notes: list[str], line_label: str = "") -> str:
    """Convert one line's TokenSpecs to a SymPy-parseable expression string."""
    working = list(tokens)
    # Auto-close unclosed parentheses if the user forgot a trailing ')'
    open_cnt = sum(1 for t in working if not t.is_superscript and t.class_name == "lparen")
    close_cnt = sum(1 for t in working if not t.is_superscript and t.class_name == "rparen")
    if open_cnt > close_cnt:
        missing = open_cnt - close_cnt
        for _ in range(missing):
            working.append(TokenSpec("rparen", line_index=working[0].line_index if working else 0))
        prefix = f"{line_label}: " if line_label else ""
        notes.append(f"{prefix}Auto-closed {missing} unclosed parenthesis ')'.")

    parts: list[str] = []
    i = 0
    n = len(working)
    while i < n:
        tok = working[i]
        if tok.is_superscript:
            sup_buf: list[str] = []
            while i < n and working[i].is_superscript:
                sup_buf.append(CLASS_TO_TOKEN[working[i].class_name])
                i += 1
            exponent = "".join(sup_buf)
            # Same cap as the LaTeX solver: SymPy would compute 9**(99999999) exactly and hang.
            # Checked per number, so signed or bracketed exponents (9^-99999999) are covered too.
            for digits in re.findall(r"\d+", exponent):
                if int(digits) > MAX_EXPONENT:
                    raise ValueError(f"Exponent {exponent} is too large (max {MAX_EXPONENT}).")
            parts.append(f"**({exponent})")
            # Insert explicit '*' after exponent if followed by digit, variable, or '('
            if i < n and working[i].class_name in (DIGIT_CLASSES | VARIABLE_CLASSES | {"lparen"}):
                parts.append("*")
            continue

        c = tok.class_name
        parts.append(CLASS_TO_TOKEN[c])

        # Insert explicit '*' between adjacent variables (xy -> x*y) or var/rparen -> var/'('/digit
        if i + 1 < n and not working[i + 1].is_superscript:
            nxt = working[i + 1].class_name
            if c in VARIABLE_CLASSES and nxt in (VARIABLE_CLASSES | DIGIT_CLASSES | {"lparen"}):
                parts.append("*")
            elif c == "rparen" and nxt in (DIGIT_CLASSES | VARIABLE_CLASSES | {"lparen"}):
                parts.append("*")
            elif c in DIGIT_CLASSES and nxt in (VARIABLE_CLASSES | {"lparen"}):
                parts.append("*")
        i += 1

    return "".join(parts)


def _solve_single_line(
    tokens: list[TokenSpec],
    resolved_all: list[str],
    display_expr: str,
    notes: list[str],
) -> SolveResult:
    """Parse and solve or simplify a single math line."""
    working = list(tokens)
    if working and working[-1].class_name == "eq" and sum(1 for t in working if t.class_name == "eq") == 1:
        working = working[:-1]
        notes.append("Ignored trailing '=' to evaluate the expression.")

    try:
        token_str = _line_to_sympy_str(working, notes)
    except ValueError as exc:
        return SolveResult(
            resolved_classes=resolved_all,
            display_expression=display_expr,
            sympy_expression="",
            kind="error",
            result_text="",
            exact_latex="",
            notes=notes,
            error=str(exc),
        )
    if not token_str:
        return SolveResult(
            resolved_classes=resolved_all,
            display_expression=display_expr,
            sympy_expression="",
            kind="error",
            result_text="",
            exact_latex="",
            notes=notes,
            error="Nothing to evaluate.",
        )

    try:
        # Case A: Equation with '='
        if "=" in token_str:
            parts = token_str.split("=")
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                return SolveResult(
                    resolved_classes=resolved_all,
                    display_expression=display_expr,
                    sympy_expression=token_str,
                    kind="error",
                    result_text="",
                    exact_latex="",
                    notes=notes,
                    error="Expected a left-hand side and right-hand side around '='.",
                )

            lhs = parse_expr(parts[0], local_dict=LOCAL_DICT, transformations=TRANSFORMS)
            rhs = parse_expr(parts[1], local_dict=LOCAL_DICT, transformations=TRANSFORMS)
            sympy_str = f"{lhs} = {rhs}"
            free = lhs.free_symbols | rhs.free_symbols

            # Solve for x (if only x) or y (if y is present)
            target_sym = Y_SYM if Y_SYM in free else (X_SYM if X_SYM in free else None)
            if target_sym is not None:
                eq = sp.Eq(lhs, rhs)
                sols = sp.solve(eq, target_sym)
                sym_name = str(target_sym)
                if not sols:
                    diff = sp.simplify(lhs - rhs)
                    if diff == 0:
                        return SolveResult(
                            resolved_classes=resolved_all,
                            display_expression=display_expr,
                            sympy_expression=sympy_str,
                            kind="equation",
                            result_text=f"True for all {sym_name}",
                            exact_latex=rf"\forall {sym_name} \in \mathbb{{R}}",
                            notes=notes,
                        )
                    return SolveResult(
                        resolved_classes=resolved_all,
                        display_expression=display_expr,
                        sympy_expression=sympy_str,
                        kind="equation",
                        result_text="No solution",
                        exact_latex=r"\varnothing",
                        notes=notes,
                    )

                formatted = []
                dec_out = None
                for s in sols:
                    ex_s, dec_s = _format_sympy_value(s)
                    formatted.append(f"{sym_name} = {ex_s}")
                    if dec_s and len(sols) == 1:
                        dec_out = dec_s
                latex_sol = ",\\; ".join(f"{sym_name} = {sp.latex(sp.simplify(s))}" for s in sols)
                return SolveResult(
                    resolved_classes=resolved_all,
                    display_expression=display_expr,
                    sympy_expression=sympy_str,
                    kind="equation",
                    result_text=", ".join(formatted),
                    exact_latex=latex_sol,
                    decimal_value=dec_out,
                    notes=notes,
                )

            # Check numeric equality True / False
            lhs_v = sp.simplify(lhs)
            rhs_v = sp.simplify(rhs)
            is_true = bool(sp.simplify(lhs_v - rhs_v) == 0)
            rel = "=" if is_true else "≠"
            return SolveResult(
                resolved_classes=resolved_all,
                display_expression=display_expr,
                sympy_expression=sympy_str,
                kind="identity",
                result_text=f"{'True' if is_true else 'False'} ({lhs_v} {rel} {rhs_v})",
                exact_latex=f"{sp.latex(lhs_v)} {'=' if is_true else _NEQ} {sp.latex(rhs_v)}",
                notes=notes,
            )

        # Case B: Expression without '='
        expr = parse_expr(token_str, local_dict=LOCAL_DICT, transformations=TRANSFORMS)
        simplified = sp.simplify(expr)

        if simplified.free_symbols:
            factored = sp.factor(simplified)
            expanded = sp.expand(simplified)
            if factored != expanded and isinstance(factored, (sp.Mul, sp.Pow)):
                pretty_fact = _pretty_sympy_str(factored)
                pretty_exp = _pretty_sympy_str(expanded)
                if pretty_fact != pretty_exp:
                    notes.append(f"Expanded form: {pretty_exp}")
                return SolveResult(
                    resolved_classes=resolved_all,
                    display_expression=display_expr,
                    sympy_expression=str(expr),
                    kind="factored",
                    result_text=pretty_fact,
                    exact_latex=sp.latex(factored),
                    notes=notes,
                )

            pretty = _pretty_sympy_str(simplified)
            return SolveResult(
                resolved_classes=resolved_all,
                display_expression=display_expr,
                sympy_expression=str(expr),
                kind="simplified",
                result_text=pretty,
                exact_latex=sp.latex(simplified),
                notes=notes,
            )

        exact_str, dec_str = _format_sympy_value(simplified)
        return SolveResult(
            resolved_classes=resolved_all,
            display_expression=display_expr,
            sympy_expression=str(expr),
            kind="evaluation",
            result_text=exact_str,
            exact_latex=sp.latex(simplified),
            decimal_value=dec_str,
            notes=notes,
        )

    except ZeroDivisionError:
        return SolveResult(
            resolved_classes=resolved_all,
            display_expression=display_expr,
            sympy_expression=token_str,
            kind="error",
            result_text="",
            exact_latex="",
            notes=notes,
            error="Division by zero.",
        )
    except Exception as exc:
        return SolveResult(
            resolved_classes=resolved_all,
            display_expression=display_expr,
            sympy_expression=token_str,
            kind="error",
            result_text="",
            exact_latex="",
            notes=notes,
            error=f"Could not parse '{display_expr}': {exc}",
        )


def solve_symbol_sequence(raw_input: Sequence[str | TokenSpec | dict]) -> SolveResult:
    """Parse a sequence of symbols (single-line or multi-line, with superscripts) via SymPy."""
    if not raw_input:
        return SolveResult(
            resolved_classes=[],
            display_expression="",
            sympy_expression="",
            kind="empty",
            result_text="",
            exact_latex="",
            notes=[],
        )

    # Normalize input into TokenSpec list while keeping original indices for noise alignment
    tokens: list[TokenSpec] = []
    for item in raw_input:
        if isinstance(item, TokenSpec):
            tokens.append(TokenSpec(item.class_name, item.line_index, item.is_superscript))
        elif isinstance(item, dict):
            tokens.append(
                TokenSpec(
                    str(item["class_name"]),
                    int(item.get("line_index", 0)),
                    bool(item.get("is_superscript", False)),
                )
            )
        else:
            tokens.append(TokenSpec(str(item), 0, False))

    resolved_all: list[str] = [t.class_name for t in tokens]

    # Group non-noise tokens by line_index in order of appearance
    line_order: list[int] = []
    lines_map: dict[int, list[tuple[int, TokenSpec]]] = {}
    for orig_idx, tok in enumerate(tokens):
        if tok.class_name == NOISE_CLASS:
            continue
        if tok.line_index not in lines_map:
            line_order.append(tok.line_index)
            lines_map[tok.line_index] = []
        lines_map[tok.line_index].append((orig_idx, tok))

    if not line_order:
        return SolveResult(
            resolved_classes=resolved_all,
            display_expression="",
            sympy_expression="",
            kind="empty",
            result_text="",
            exact_latex="",
            notes=["All detected regions were marked as non-math noise."],
        )

    # Disambiguate 'mul' vs 'x' per line so line boundaries act as natural resets
    notes: list[str] = []
    line_displays: list[str] = []
    clean_lines: dict[int, list[TokenSpec]] = {}
    for l_idx in line_order:
        indexed_toks = lines_map[l_idx]
        line_toks = [t for _, t in indexed_toks]
        line_cls = [t.class_name for t in line_toks]
        line_sups = [t.is_superscript for t in line_toks]
        res_cls, l_notes = disambiguate_mul_vs_x(line_cls, is_superscripts=line_sups)
        notes.extend(l_notes)
        for (orig_idx, t), rc in zip(indexed_toks, res_cls):
            t.class_name = rc
            resolved_all[orig_idx] = rc
        clean_lines[l_idx] = line_toks
        line_displays.append(_line_to_display(line_toks))

    full_display = "\n".join(line_displays)

    # Single-line case
    if len(line_order) == 1:
        return _solve_single_line(clean_lines[line_order[0]], resolved_all, full_display, notes)

    # Multi-line case: check if Line 2 starts with '=' (algebraic derivation step!)
    line0 = clean_lines[line_order[0]]
    line1 = clean_lines[line_order[1]]
    if len(line_order) >= 2 and line1 and line1[0].class_name == "eq":
        try:
            s0 = _line_to_sympy_str(line0, notes, "Line 1")
            s1 = _line_to_sympy_str(line1[1:], notes, "Line 2")
            if not s0 or not s1:
                raise ValueError("Missing expression on one of the derivation lines.")

            e0 = parse_expr(s0, local_dict=LOCAL_DICT, transformations=TRANSFORMS)
            e1 = parse_expr(s1, local_dict=LOCAL_DICT, transformations=TRANSFORMS)
            is_equal = bool(sp.simplify(e0 - e1) == 0)
            factored0 = sp.factor(sp.simplify(e0))
            notes.append(f"Factored: {_pretty_sympy_str(factored0)}")

            return SolveResult(
                resolved_classes=resolved_all,
                display_expression=full_display,
                sympy_expression=f"{e0} == {e1}",
                kind="derivation",
                result_text="Step Verified ✓  (Equal)" if is_equal else "Step Mismatch ✗  (Not Equal)",
                exact_latex=f"{sp.latex(e0)} {'=' if is_equal else _NEQ} {sp.latex(e1)}",
                notes=notes,
            )
        except Exception as exc:
            return SolveResult(
                resolved_classes=resolved_all,
                display_expression=full_display,
                sympy_expression="",
                kind="error",
                result_text="",
                exact_latex="",
                notes=notes,
                error=f"Could not verify multi-line step: {exc}",
            )

    # Otherwise, solve each line independently and summarize
    results_txt: list[str] = []
    sympy_exprs: list[str] = []
    for k, l_idx in enumerate(line_order):
        sub = _solve_single_line(clean_lines[l_idx], resolved_all, line_displays[k], notes)
        if sub.error:
            return SolveResult(
                resolved_classes=resolved_all,
                display_expression=full_display,
                sympy_expression=sub.sympy_expression,
                kind="error",
                result_text="",
                exact_latex="",
                notes=notes,
                error=f"Line {k + 1}: {sub.error}",
            )
        results_txt.append(f"L{k + 1}: {sub.result_text}")
        sympy_exprs.append(sub.sympy_expression)

    return SolveResult(
        resolved_classes=resolved_all,
        display_expression=full_display,
        sympy_expression=" | ".join(sympy_exprs),
        kind="evaluation",
        result_text="   ".join(results_txt),
        exact_latex="",
        notes=notes,
    )


def _is_line_syntax_valid(
    classes: list[str],
    sups: Sequence[bool],
    is_continuation_line: bool = False,
) -> bool:
    """Return True if a candidate symbol sequence is syntactically valid SymPy algebra."""
    if not classes:
        return False

    res_cls, _ = disambiguate_mul_vs_x(list(classes), is_superscripts=sups)
    work_cls = list(res_cls)
    work_sups = list(sups)

    # Allow continuation lines like '= 6xy(2x - 3y'
    if is_continuation_line and work_cls and work_cls[0] == "eq":
        work_cls = work_cls[1:]
        work_sups = work_sups[1:]
        if not work_cls:
            return False

    # Allow optional trailing '=' on single line
    if work_cls and work_cls[-1] == "eq" and work_cls.count("eq") == 1:
        work_cls = work_cls[:-1]
        work_sups = work_sups[:-1]
        if not work_cls:
            return False

    if work_cls.count("eq") > 1:
        return False

    bin_ops = {"add", "mul", "div", "eq"}
    all_ops = {"add", "sub", "mul", "div", "eq"}

    # Check leading/trailing/adjacent operators & balanced parentheses
    if work_cls[0] in bin_ops or work_cls[-1] in all_ops or work_cls[-1] == "lparen":
        return False

    open_cnt = 0
    for i, c in enumerate(work_cls):
        if work_sups[i]:
            continue
        if c == "lparen":
            open_cnt += 1
        elif c == "rparen":
            open_cnt -= 1
            if open_cnt < 0:
                return False

        if i > 0 and not work_sups[i - 1]:
            prev = work_cls[i - 1]
            if c in bin_ops and prev in (all_ops | {"lparen"}):
                return False
            if c == "sub" and prev in ("add", "sub", "mul", "div"):
                return False
            if c == "rparen" and prev in (all_ops | {"lparen"}):
                return False

    toks = [TokenSpec(c, 0, bool(s)) for c, s in zip(work_cls, work_sups)]
    try:
        sympy_str = _line_to_sympy_str(toks, [])
    except ValueError:  # e.g. an exponent over MAX_EXPONENT: not a reading worth keeping
        return False
    if not sympy_str:
        return False

    # This only checks syntax, and it runs in the server process for every beam candidate, so never
    # let SymPy evaluate (an unevaluated 9**(99999999) parses instantly; evaluating it can take hours).
    try:
        if "=" in sympy_str:
            parts = sympy_str.split("=")
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                return False
            sides = parts
        else:
            sides = [sympy_str]
        return all(_parses_as_expression(side) for side in sides)
    except Exception:
        return False


def _parses_as_expression(sympy_str: str) -> bool:
    """Parse without evaluating; True only for a real expression.

    Unevaluated parsing is more lenient than a real solve: e.g. 'x**(())' builds Pow(x, Tuple())
    where evaluation would fail, so anything containing a non-expression node is rejected.
    """
    # (No warnings.catch_warnings() here: it is not thread-safe, and this runs in request threads.)
    expr = parse_expr(sympy_str, local_dict=LOCAL_DICT, transformations=TRANSFORMS, evaluate=False)
    return isinstance(expr, sp.Expr) and all(isinstance(node, sp.Expr) for node in sp.preorder_traversal(expr))


def beam_decode_line(
    line_top_k: list[list[dict]],
    line_sups: Sequence[bool],
    beam_width: int = 16,
    is_continuation_line: bool = False,
) -> tuple[list[str], list[str]]:
    """Use top-k CNN probabilities + SymPy syntax checks to rescue low-confidence errors."""
    if not line_top_k:
        return [], []

    # Build greedy baseline (replacing top-1 'noise' with highest non-noise candidate if present)
    greedy: list[str] = []
    top1_confs: list[float] = []
    for cands in line_top_k:
        non_noise = [c for c in cands if c["class_name"] != NOISE_CLASS]
        pick = non_noise[0] if (cands[0]["class_name"] == NOISE_CLASS and non_noise) else cands[0]
        greedy.append(pick["class_name"])
        top1_confs.append(float(pick["confidence"]))

    if _is_line_syntax_valid(greedy, line_sups, is_continuation_line=is_continuation_line):
        return greedy, []

    # Expand up to top-3 non-noise alternatives ONLY on the 5 most uncertain positions (< 0.85)
    uncertain = sorted(
        [i for i, conf in enumerate(top1_confs) if conf < 0.85],
        key=lambda i: top1_confs[i],
    )[:5]
    if not uncertain:
        return greedy, []
    uncertain_set = set(uncertain)

    beams: list[tuple[float, list[str]]] = [(0.0, [])]
    for i, cands in enumerate(line_top_k):
        if i in uncertain_set:
            options = [c for c in cands if c["class_name"] != NOISE_CLASS and float(c["confidence"]) >= 0.03][:3]
            if not options:
                options = [{"class_name": greedy[i], "confidence": top1_confs[i]}]
        else:
            options = [{"class_name": greedy[i], "confidence": top1_confs[i]}]

        next_beams: list[tuple[float, list[str]]] = []
        for score, seq in beams:
            for opt in options:
                p = max(float(opt["confidence"]), 1e-6)
                next_beams.append((score + math.log(p), seq + [opt["class_name"]]))
        next_beams.sort(key=lambda b: b[0], reverse=True)
        beams = next_beams[:beam_width]

    for _, seq in beams:
        if _is_line_syntax_valid(seq, line_sups, is_continuation_line=is_continuation_line):
            notes = []
            for idx, (g_cls, b_cls) in enumerate(zip(greedy, seq)):
                if g_cls != b_cls:
                    notes.append(
                        f"Beam search rescued Symbol #{idx + 1} "
                        f"('{CLASS_TO_DISPLAY[g_cls]}' → '{CLASS_TO_DISPLAY[b_cls]}') for valid syntax."
                    )
            return seq, notes

    return greedy, []
