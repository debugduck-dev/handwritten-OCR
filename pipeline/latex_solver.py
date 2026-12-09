r"""Zero-dependency recursive-descent LaTeX -> SymPy parser and algebraic solver for Stage 2.

Supports canonical Stage 2 LaTeX:
  - Fractions: \frac{A}{B}
  - Square roots: \sqrt{A}
  - Powers: x^{2}, (x+1)^{3}
  - Constants & variables: \pi, x, y, a, b, c
  - Operations & implicit multiplication: +, -, \times, \div, =, 2x, 6xy, 2\sqrt{x}
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sympy as sp

SYMBOLS: dict[str, sp.Symbol] = {name: sp.Symbol(name) for name in ("x", "y", "z", "a", "b", "c")}


@dataclass
class LatexSolveResult:
    latex: str
    sympy_expression: str
    kind: str                  # "evaluation" | "equation" | "identity" | "simplified" | "factored" | "derivation" | "error" | "empty"
    result_text: str
    result_latex: str = ""
    decimal_value: str | None = None
    notes: list[str] | None = None
    error: str | None = None


def _normalize_latex_input(raw: str) -> tuple[str, list[str]]:
    """Normalize whitespace/unicode shortcuts and auto-close unmatched braces/parens."""
    notes: list[str] = []
    s = raw.strip()
    if not s:
        return "", notes

    s = (
        s.replace("×", r"\times ")
        .replace("·", r"\cdot ")
        .replace("⋅", r"\cdot ")
        .replace("÷", r"\div ")
        .replace("π", r"\pi ")
        .replace("−", "-")
        .replace("²", "^{2}")
        .replace("³", "^{3}")
    )

    # Auto-close missing '}' or ')' safely
    open_braces = s.count("{") - s.count("}")
    if open_braces > 0:
        s += "}" * open_braces
        notes.append("Auto-closed missing '}'.")
    open_parens = s.count("(") - s.count(")")
    if open_parens > 0:
        s += ")" * open_parens
        notes.append("Auto-closed trailing ')'.")
    return s, notes


_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(\d+(?:\.\d+)?)"               # 1: number
    r"|(\\[a-zA-Z]+)"                 # 2: LaTeX command (\frac, \sqrt, \pi, \times, \div)
    r"|([a-zA-Z])"                    # 3: single-letter variable
    r"|([+\-*/^=(){},])"              # 4: operator / delimiter
    r")"
)


def _tokenize_latex(s: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(s):
        m = _TOKEN_RE.match(s, pos)
        if not m:
            ch = s[pos]
            if ch.isspace():
                pos += 1
                continue
            raise ValueError(f"Unexpected character {ch!r} in LaTeX.")
        pos = m.end()
        if m.group(1) is not None:
            tokens.append(("NUM", m.group(1)))
        elif m.group(2) is not None:
            tokens.append(("CMD", m.group(2)))
        elif m.group(3) is not None:
            tokens.append(("VAR", m.group(3)))
        elif m.group(4) is not None:
            tokens.append(("OP", m.group(4)))
    return tokens


class _LatexParser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect_op(self, val: str) -> None:
        tok = self.peek()
        if tok != ("OP", val):
            raise ValueError(f"Expected {val!r}, got {tok!r}.")
        self.consume()

    def parse_expr(self) -> sp.Expr:
        left = self.parse_term()
        while (tok := self.peek()) is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
            op = self.consume()[1]
            right = self.parse_term()
            left = left + right if op == "+" else left - right
        return left

    def _can_start_implicit_factor(self, prev_was_num: bool) -> bool:
        tok = self.peek()
        if tok is None:
            return False
        kind, val = tok
        if kind == "VAR":
            return True
        if kind == "CMD" and val in (r"\pi", r"\sqrt", r"\frac"):
            return True
        if kind == "OP" and val == "(":
            return True
        if kind == "NUM" and not prev_was_num:
            return True
        return False

    def parse_term(self) -> sp.Expr:
        left, prev_num = self.parse_power()
        while True:
            tok = self.peek()
            if tok is not None and (
                (tok == ("OP", "*"))
                or (tok == ("OP", "/"))
                or (tok == ("CMD", r"\times"))
                or (tok == ("CMD", r"\cdot"))
                or (tok == ("CMD", r"\div"))
            ):
                kind, val = self.consume()
                right, prev_num = self.parse_power()
                if val in ("*", r"\times", r"\cdot"):
                    left = left * right
                else:
                    if right == 0:
                        raise ZeroDivisionError("Division by zero.")
                    left = left / right
            elif self._can_start_implicit_factor(prev_num):
                right, prev_num = self.parse_power()
                left = left * right
            else:
                break
        return left

    def parse_power(self) -> tuple[sp.Expr, bool]:
        base, is_num = self.parse_unary()
        if self.peek() == ("OP", "^"):
            self.consume()
            if self.peek() == ("OP", "{"):
                self.consume()
                exp = self.parse_expr()
                self.expect_op("}")
            else:
                exp, _ = self.parse_power()
            return sp.Pow(base, exp), False
        return base, is_num

    def parse_unary(self) -> tuple[sp.Expr, bool]:
        tok = self.peek()
        if tok is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
            op = self.consume()[1]
            val, is_num = self.parse_unary()
            return (val if op == "+" else -val), is_num
        return self.parse_primary()

    def _parse_group(self) -> sp.Expr:
        self.expect_op("{")
        expr = self.parse_expr()
        self.expect_op("}")
        return expr

    def parse_primary(self) -> tuple[sp.Expr, bool]:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of LaTeX expression.")
        kind, val = tok

        if kind == "NUM":
            self.consume()
            if "." in val:
                return sp.Rational(val), True
            return sp.Integer(int(val)), True

        if kind == "VAR":
            self.consume()
            if val not in SYMBOLS:
                SYMBOLS[val] = sp.Symbol(val)
            return SYMBOLS[val], False

        if kind == "CMD":
            self.consume()
            if val == r"\pi":
                return sp.pi, False
            if val == r"\frac":
                num = self._parse_group()
                den = self._parse_group()
                if den == 0:
                    raise ZeroDivisionError("Division by zero in fraction.")
                return num / den, False
            if val == r"\sqrt":
                inner = self._parse_group()
                return sp.sqrt(inner), False
            raise ValueError(f"Unsupported LaTeX command {val!r}.")

        if kind == "OP" and val == "(":
            self.consume()
            inner = self.parse_expr()
            self.expect_op(")")
            return inner, False

        if kind == "OP" and val == "{":
            return self._parse_group(), False

        raise ValueError(f"Unexpected token {val!r}.")


def latex_to_sympy(latex: str) -> tuple[sp.Expr | None, sp.Expr | None, list[str]]:
    """Parse canonical Stage 2 LaTeX into (lhs, rhs_or_None, notes)."""
    norm, notes = _normalize_latex_input(latex)
    if not norm:
        return None, None, notes

    if "=" in norm:
        parts = [p.strip() for p in norm.split("=")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError("Equations must have one expression on each side of '='.")
        lhs = _parse_single_side(parts[0])
        rhs = _parse_single_side(parts[1])
        return lhs, rhs, notes

    return _parse_single_side(norm), None, notes


def _parse_single_side(side: str) -> sp.Expr:
    tokens = _tokenize_latex(side)
    if not tokens:
        raise ValueError("Empty expression side.")
    parser = _LatexParser(tokens)
    expr = parser.parse_expr()
    if parser.peek() is not None:
        raise ValueError(f"Unexpected trailing token {parser.peek()!r}.")
    return expr


def _format_sympy_val(val: sp.Expr) -> tuple[str, str, str | None]:
    simplified = sp.simplify(val)
    text = str(simplified).replace("**", "^").replace("*", "")
    # Keep readable '*' between numbers if any remain
    text = re.sub(r"(\d)\s*\*", r"\1*", str(simplified).replace("**", "^"))
    latex_str = sp.latex(simplified)
    decimal = None
    if simplified.is_number and (isinstance(simplified, sp.Rational) and not simplified.is_Integer or simplified.has(sp.pi, sp.sqrt, sp.Pow)):
        try:
            num_f = complex(simplified.evalf(8))
            if abs(num_f.imag) < 1e-9:
                decimal = f"{num_f.real:.6g}"
        except (TypeError, ValueError):
            pass
    return text, latex_str, decimal


def solve_latex(raw_latex: str) -> LatexSolveResult:
    """Parse and evaluate/solve a single or multi-line Stage 2 LaTeX string."""
    stripped = raw_latex.strip()
    if not stripped:
        return LatexSolveResult(latex="", sympy_expression="", kind="empty", result_text="—")

    # Handle multi-line derivation steps if separated by newline
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) >= 2:
        try:
            parsed_lines = []
            for ln in lines:
                clean = ln[1:].strip() if ln.startswith("=") else ln
                lhs, rhs, _ = latex_to_sympy(clean)
                if lhs is None:
                    continue
                if rhs is not None:
                    return solve_latex(clean)
                parsed_lines.append((ln, lhs))
            if len(parsed_lines) >= 2:
                all_equal = all(sp.simplify(parsed_lines[0][1] - parsed_lines[i][1]) == 0 for i in range(1, len(parsed_lines)))
                if all_equal:
                    factored = sp.factor(parsed_lines[0][1])
                    return LatexSolveResult(
                        latex=stripped,
                        sympy_expression=f"{parsed_lines[0][1]} == {parsed_lines[-1][1]}",
                        kind="derivation",
                        result_text="Step Verified ✓ (Equal)",
                        result_latex=r"\text{Step Verified } \checkmark",
                        notes=[f"SymPy checked all {len(parsed_lines)} lines: {factored}."],
                    )
                return LatexSolveResult(
                    latex=stripped,
                    sympy_expression=f"{parsed_lines[0][1]} != {parsed_lines[-1][1]}",
                    kind="derivation",
                    result_text="Lines Not Equivalent",
                    notes=["Line 1 and Line 2 evaluate to different algebraic expressions."],
                )
        except Exception:
            pass

    try:
        lhs, rhs, notes = latex_to_sympy(stripped)
        if lhs is None:
            return LatexSolveResult(latex="", sympy_expression="", kind="empty", result_text="—")

        # 1. Equation
        if rhs is not None:
            diff = sp.simplify(lhs - rhs)
            if diff == 0:
                return LatexSolveResult(
                    latex=stripped,
                    sympy_expression=f"{lhs} = {rhs}",
                    kind="identity",
                    result_text="True (Identity ✓)",
                    result_latex=r"\text{True (Identity)}",
                    notes=notes,
                )
            free = sorted(diff.free_symbols, key=lambda s: s.name)
            if not free:
                return LatexSolveResult(
                    latex=stripped,
                    sympy_expression=f"{lhs} = {rhs}",
                    kind="identity",
                    result_text="False (LHS ≠ RHS)",
                    result_latex=r"\text{False}",
                    notes=notes,
                )
            if len(free) == 1:
                sym = free[0]
                sols = sp.solve(sp.Eq(lhs, rhs), sym)
                if not sols:
                    return LatexSolveResult(
                        latex=stripped,
                        sympy_expression=f"Eq({lhs}, {rhs})",
                        kind="equation",
                        result_text="No solution",
                        notes=notes,
                    )
                sol_texts = [f"{sym.name} = {_format_sympy_val(s)[0]}" for s in sols]
                sol_latex = ",\\; ".join(f"{sym.name} = {sp.latex(sp.simplify(s))}" for s in sols)
                dec = _format_sympy_val(sols[0])[2] if len(sols) == 1 else None
                return LatexSolveResult(
                    latex=stripped,
                    sympy_expression=f"Eq({lhs}, {rhs})",
                    kind="equation",
                    result_text=", ".join(sol_texts),
                    result_latex=sol_latex,
                    decimal_value=dec,
                    notes=notes,
                )

            # Multi-variable equation
            return LatexSolveResult(
                latex=stripped,
                sympy_expression=f"Eq({lhs}, {rhs})",
                kind="equation",
                result_text=f"{lhs} = {rhs}".replace("**", "^"),
                result_latex=f"{sp.latex(lhs)} = {sp.latex(rhs)}",
                notes=notes + ["Multi-variable equation parsed cleanly."],
            )

        # 2. Pure numeric evaluation
        if not lhs.free_symbols:
            text, res_ltx, dec = _format_sympy_val(lhs)
            return LatexSolveResult(
                latex=stripped,
                sympy_expression=str(lhs),
                kind="evaluation",
                result_text=text,
                result_latex=res_ltx,
                decimal_value=dec,
                notes=notes,
            )

        # 3. Symbolic expression (factor or simplify)
        simp = sp.simplify(lhs)
        fact = sp.factor(simp)
        if fact != lhs and isinstance(fact, (sp.Mul, sp.Pow)) and not isinstance(lhs, (sp.Mul, sp.Pow)):
            return LatexSolveResult(
                latex=stripped,
                sympy_expression=str(lhs),
                kind="factored",
                result_text=str(fact).replace("**", "^").replace("*", ""),
                result_latex=sp.latex(fact),
                notes=notes,
            )
        return LatexSolveResult(
            latex=stripped,
            sympy_expression=str(lhs),
            kind="simplified",
            result_text=str(simp).replace("**", "^").replace("*", ""),
            result_latex=sp.latex(simp),
            notes=notes,
        )
    except Exception as exc:
        return LatexSolveResult(
            latex=stripped,
            sympy_expression="",
            kind="error",
            result_text="",
            error=str(exc),
        )


def are_latex_equivalent(pred_latex: str, gt_latex: str) -> bool:
    """Return True if two LaTeX strings represent the same mathematical expression or equation."""
    p_str = pred_latex.strip()
    g_str = gt_latex.strip()
    if p_str == g_str:
        return True
    try:
        p_lhs, p_rhs, _ = latex_to_sympy(p_str)
        g_lhs, g_rhs, _ = latex_to_sympy(g_str)
        if p_lhs is None or g_lhs is None:
            return False
        if (p_rhs is None) != (g_rhs is None):
            return False
        if p_rhs is None:
            return sp.simplify(p_lhs - g_lhs) == 0

        d_p = sp.simplify(p_lhs - p_rhs)
        d_g = sp.simplify(g_lhs - g_rhs)
        if sp.simplify(d_p - d_g) == 0 or sp.simplify(d_p + d_g) == 0:
            return True
        if d_p.free_symbols == d_g.free_symbols and len(d_p.free_symbols) == 1:
            sym = next(iter(d_p.free_symbols))
            return set(sp.solve(sp.Eq(p_lhs, p_rhs), sym)) == set(sp.solve(sp.Eq(g_lhs, g_rhs), sym))
        return False
    except Exception:
        return False


if __name__ == "__main__":
    cases = [
        (r"\frac{1}{2}+\frac{1}{3}", "5/6"),
        (r"\frac{x+3}{2}=5", "x = 7"),
        (r"\sqrt{x+4}=3", "x = 5"),
        (r"\sqrt{3^{2}+4^{2}}", "5"),
        (r"12x^{2}y-18xy^{2}", "6xy(2x - 3y)"),
        (r"2\pi x=10", "x = 5/pi"),
    ]
    for ltx, expected in cases:
        res = solve_latex(ltx)
        print(f"{ltx:28s} -> {res.result_text:18s} | latex={res.result_latex}")
    assert are_latex_equivalent(r"\frac{x+3}{2}=5", r"\frac{3+x}{2}=5")
    assert are_latex_equivalent(r"2x+5=13", r"2x=8")
    assert not are_latex_equivalent(r"\frac{x+3}{2}=5", r"\frac{x+2}{2}=5")
    print("latex_solver self-tests passed!")
