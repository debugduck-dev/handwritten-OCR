"""Turn the page reader's raw LaTeX into one entry per handwritten line.

The vision-language model wraps its answer differently on every page (code fences, ``tabular``,
``align*``, ``$...$`` or nothing at all). This module only removes that wrapping. It must never
change the maths: a student's mistake has to reach the screen as it was read.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

# Environments that only lay out lines. Others (cases, matrices, ruled arrays) are part of the maths.
_LAYOUT_ENVS = {
    "align", "aligned", "alignat", "gather", "gathered", "split", "equation", "displaymath", "math", "flalign",
    "multline", "tabular", "center", "document", "itemize", "enumerate",
}  # fmt: skip
_BEGIN = re.compile(r"\\begin\s*\{\s*([a-zA-Z]+)\*?\s*\}(?:\s*\[[^\]]*\])?")
_END = re.compile(r"\\end\s*\{\s*([a-zA-Z]+)\*?\s*\}")
_COLUMNS = re.compile(r"\s*\{([^{}]*)\}")
_ROW_END = re.compile(r"\\\\(?:\[\s*-?\d+(?:\.\d+)?\s*(?:pt|em|ex|mm|cm)\s*\])?")  # not "\\[2(3)]^5"
_DROP = re.compile(r"\\(?:hline|noindent|item|displaystyle)(?![a-zA-Z])")
_FENCE = re.compile(r"```[a-zA-Z]*")

_TEXT_CMD = r"\\(?:text|textbf|textit|textrm|mathrm|mbox)\s*\{[^{}]*\}"
_SPACE_CMD = r"\\(?:qquad|quad|,|;|:|!| )"
_LABEL = re.compile(
    r"\\(?:text|textbf|textrm|mathrm|mathbf)\s*\{\s*(\(?(?:\d{1,2}|[a-z])\s*[.)])\s*\}"
    # "2. 3 = 6" may be a product, so a plain "2." before a digit is left alone.
    r"|((?:\d{1,2}|[a-z])(?:\)(?=\s|\$)|\.(?=\s*\$|\s*\\q?quad|\s+[^\s\d])))"
)
_WORDS = re.compile(
    rf"(?P<keep>{_TEXT_CMD}|\\(?:begin|end)\s*\{{[^}}]*\}}(?:\s*\{{[^}}]*\}})?|\\[a-zA-Z]+|\\.)"
    r"|(?P<words>[^\W\d_]{4,}(?:[ ,.:?]+[^\W\d_]{2,})*[.:?]*)"
)


@dataclass
class PageLine:
    latex: str
    kind: str  # "math" (may include some words) or "words" (no maths on the line)
    label: str = ""  # question number such as "3." or "a)"
    confidence: float | None = None  # the model's least certain token on this line


def _is_layout(match: re.Match[str], text: str, current: str) -> bool:
    if current.strip(" $&\t"):  # e.g. "\left\{ \begin{array}...": belongs to the expression before it
        return False
    env = match.group(1)
    if env in _LAYOUT_ENVS:
        return True
    if env != "array":
        return False
    columns = _COLUMNS.match(text, match.end())
    end = text.find(r"\end", match.end())
    body = text[match.end() : end if end >= 0 else len(text)]
    spec = re.sub(r"\s", "", columns.group(1)) if columns else ""
    return re.fullmatch(r"[lcr]{1,2}", spec) is not None and r"\hline" not in body


def _split(text: str) -> list[tuple[str, int, int]]:
    """Cut the raw answer into (line, start, end) without cutting inside cases, matrices or braces."""
    out: list[tuple[str, int, int]] = []
    buf: list[str] = []
    start = 0
    envs: list[bool] = []  # open environments; True = part of the maths
    braces = 0
    i = 0

    def flush(end: int, following: int) -> None:
        nonlocal start, braces
        out.append(("".join(buf), start, end))
        buf.clear()
        start, braces = following, 0

    while i < len(text):
        inside = any(envs)
        if m := _FENCE.match(text, i):
            flush(i, m.end())
            i = m.end()
        elif m := _BEGIN.match(text, i):
            layout = not inside and _is_layout(m, text, "".join(buf))
            envs.append(not layout)
            end = m.end()
            if layout:
                if m.group(1) in ("array", "tabular", "alignat") and (c := _COLUMNS.match(text, end)):
                    end = c.end()
                flush(i, end)
            else:
                buf.append(m.group())
            i = end
        elif m := _END.match(text, i):
            if envs and envs.pop():
                buf.append(m.group())
            else:
                flush(i, m.end())
            i = m.end()
        elif not inside and braces <= 0 and (m := _ROW_END.match(text, i)):
            flush(i, m.end())
            i = m.end()
        elif not inside and (text[i] == "\n" or text.startswith(("$$", r"\[", r"\]"), i)):
            step = 1 if text[i] == "\n" else 2
            flush(i, i + step)
            i += step
        elif not inside and (m := _DROP.match(text, i)):
            buf.append(" ")
            i = m.end()
        elif text[i] == "\\":
            pair = text[i : i + 2]
            buf.append("$" if pair in (r"\(", r"\)") else pair)
            i += 2
        else:
            ch = text[i]
            braces += (ch == "{") - (ch == "}")
            buf.append(" " if ch == "&" and not inside else ch)
            i += 1
    flush(len(text), len(text))
    return out


def _trim(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(rf"^(?:\s*{_SPACE_CMD}(?![a-zA-Z]))+", "", s)
    return re.sub(r"(?:\s*\\q?quad)+$", "", s).strip()


def _wrap_words(s: str) -> str:
    """Put plain words into \\text{} so they are not shown as a product of letters."""

    def repl(m: re.Match[str]) -> str:
        words = m.group("words")
        if words is None or words.isupper():  # "ABCD" is a shape, not a word
            return m.group()
        return rf"\text{{ {words} }}"

    return _WORDS.sub(repl, s)


def _drop_dollars(s: str) -> str:
    """Join text and $maths$ into one LaTeX maths string."""
    parts = re.split(r"(?<!\\)\$", s)
    if len(parts) == 1 or len(parts) % 2 == 0:  # no $, or an unmatched one: cannot tell text from maths
        return _wrap_words(" ".join(parts))
    out = []
    for k, part in enumerate(parts):
        if k % 2 == 0 and re.search(r"[^\W\d_]{2,}", part) and not re.search(r"[\\=^_{}$]", part):
            out.append(r"\text{" + re.sub(r"([%#&])", r"\\\1", part) + "}")
        else:
            out.append(_wrap_words(part) if k % 2 == 0 else part)
    return " ".join(p for p in out if p.strip())


def _kind(latex: str) -> str:
    rest = re.sub(_TEXT_CMD, " ", latex)
    if rest == latex:
        return "math"
    rest = re.sub(_SPACE_CMD, " ", rest)
    return "math" if re.search(r"[=<>^_+]|\\[a-zA-Z]+|\d\s*[-*/]\s*\d", rest) else "words"


def parse_page(text: str, token_spans: Sequence[tuple[int, int, float]] = ()) -> list[PageLine]:
    """Split a raw answer into lines. ``token_spans`` holds (start, end, probability) per output token."""
    lines: list[PageLine] = []
    for raw, start, end in _split(text):
        s = _trim(raw)
        label = ""
        if m := _LABEL.match(s):
            label = re.sub(r"\s", "", m.group(1) or m.group(2))
            s = _trim(s[m.end() :])
        latex = _trim(_drop_dollars(s))
        if not latex and not label:
            continue
        probs = [p for a, b, p in token_spans if a < end and b > start and text[max(a, start) : min(b, end)].strip()]
        kind = _kind(latex) if latex else "words"
        lines.append(PageLine(latex, kind, label, min(probs) if probs else None))
    return lines
