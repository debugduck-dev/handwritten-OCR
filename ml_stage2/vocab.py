r"""Canonical 32-token LaTeX vocabulary and sequence encoding/decoding helpers for Stage 2.

Lesson note — Why Tokenization & Structural Tokens Matter:
    In Stage 1, our CNN predicted 1D symbol classes and heuristic code guessed
    where superscripts were. In Stage 2, the Transformer Decoder emits a formal
    LaTeX token stream: `\frac`, `{`, `x`, `+`, `3`, `}`, `{`, `2`, `}`.
    Keeping LaTeX braces `{` and `}` explicit makes nested 2D structure
    unambiguous (e.g. `\sqrt{x^{2}+y^{2}}` vs `\sqrt{x}+y`).
"""

from __future__ import annotations

import re

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"

VOCAB: list[str] = [
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    # Digits (10)
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    # Variables & constants (7)
    "x", "y", "z", "a", "b", "c", r"\pi",
    # Operators & delimiters (9)
    "+", "-", r"\times", r"\cdot", r"\div", "=", "(", ")", ".",
    # 2D structure tokens (5)
    r"\frac", r"\sqrt", "^", "{", "}",
]

PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
VOCAB_SIZE: int = len(VOCAB)  # 34
MAX_SEQ_LEN: int = 64

TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
ID_TO_TOKEN: dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB)}

_NEEDS_SPACE_AFTER_BEFORE_ALPHA = {r"\pi", r"\times", r"\cdot", r"\div"}


def encode_tokens(tokens: list[str]) -> list[int]:
    """Convert a list of canonical LaTeX tokens into [<bos>, ..., <eos>] integer IDs."""
    ids = [BOS_ID]
    for tok in tokens:
        if tok not in TOKEN_TO_ID:
            raise ValueError(f"Unknown Stage 2 LaTeX token: {tok!r}")
        ids.append(TOKEN_TO_ID[tok])
    ids.append(EOS_ID)
    if len(ids) > MAX_SEQ_LEN:
        raise ValueError(f"Sequence length {len(ids)} exceeds MAX_SEQ_LEN={MAX_SEQ_LEN}")
    return ids


def decode_ids(ids: list[int]) -> list[str]:
    """Convert integer IDs back into canonical LaTeX tokens, stopping at <eos>."""
    out: list[str] = []
    for idx in ids:
        if idx == EOS_ID:
            break
        if idx in (PAD_ID, BOS_ID):
            continue
        tok = ID_TO_TOKEN.get(int(idx))
        if tok is not None:
            out.append(tok)
    return out


def tokens_to_latex(tokens: list[str]) -> str:
    """Format a token list into clean, valid LaTeX text."""
    parts: list[str] = []
    for i, tok in enumerate(tokens):
        if i > 0:
            prev = tokens[i - 1]
            # Avoid merging command names like \pi + x -> \pix or \times + a -> \timesa
            if prev in _NEEDS_SPACE_AFTER_BEFORE_ALPHA and (tok.isalpha() or tok.isdigit()):
                parts.append(" ")
            elif prev in _NEEDS_SPACE_AFTER_BEFORE_ALPHA and tok in ("(", r"\frac", r"\sqrt", r"\pi"):
                parts.append(" ")
        parts.append(tok)
    return "".join(parts)


_VOCAB_LATEX_RE = re.compile(r"\s*(?:(\\[a-zA-Z]+)|([0-9a-zA-Z+\-=().^{}]))")


def latex_to_tokens(latex: str) -> list[str]:
    """Parse canonical Stage 2 LaTeX into a validated list of VOCAB tokens."""
    s = latex.strip()
    if not s:
        raise ValueError("LaTeX expression cannot be empty.")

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

    raw_tokens: list[str] = []
    pos = 0
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = _VOCAB_LATEX_RE.match(s, pos)
        if not m:
            raise ValueError(f"Unsupported symbol {s[pos]!r} for Stage 2 vocabulary.")
        pos = m.end()
        tok = m.group(1) if m.group(1) is not None else m.group(2)
        if tok not in TOKEN_TO_ID:
            raise ValueError(f"Unsupported Stage 2 token {tok!r}.")
        raw_tokens.append(tok)

    # Canonicalize bare single-token exponents (e.g. x^2 -> x^{2})
    tokens: list[str] = []
    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i]
        tokens.append(tok)
        if tok == "^":
            if i + 1 >= len(raw_tokens):
                raise ValueError("Exponent '^' missing target.")
            if raw_tokens[i + 1] != "{":
                tokens.extend(["{", raw_tokens[i + 1], "}"])
                i += 2
                continue
        i += 1

    if len(tokens) + 2 > MAX_SEQ_LEN:
        raise ValueError(f"Expression has {len(tokens)} tokens (max {MAX_SEQ_LEN - 2}).")
    return tokens


if __name__ == "__main__":
    sample = [r"\frac", "{", "x", "+", "3", "}", "{", "2", "}", "=", "5"]
    enc = encode_tokens(sample)
    dec = decode_ids(enc)
    assert dec == sample
    assert VOCAB_SIZE == 34
    assert tokens_to_latex(["7", "z", r"\cdot", "3", "x"]) == r"7z\cdot 3x"
    assert latex_to_tokens(r"\frac{2x^2}{6x^{2}y^2} \cdot 7z = 0") == [
        r"\frac", "{", "2", "x", "^", "{", "2", "}", "}", "{", "6", "x", "^", "{", "2", "}", "y", "^", "{", "2", "}", "}",
        r"\cdot", "7", "z", "=", "0",
    ]
    print(f"VOCAB_SIZE={VOCAB_SIZE} | encoded={enc} | latex={tokens_to_latex(dec)}")
