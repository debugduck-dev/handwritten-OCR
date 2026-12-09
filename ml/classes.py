"""Canonical symbol classes and metadata for Stage 1 handwritten math recognition.

Lesson note:
    A classifier maps an input image to an integer class index 0..(NUM_CLASSES - 1).
    Keeping a single source of truth for class order prevents subtle bugs where
    training uses one index ordering and inference uses another!
"""

from __future__ import annotations

# Order matters: index i in this list corresponds to output neuron i of our CNN.
CLASSES: list[str] = [
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "add",     # +
    "sub",     # -
    "mul",     # ×
    "div",     # ÷
    "lparen",  # (
    "rparen",  # )
    "eq",      # =
    "x",       # x (algebraic variable)
    "y",       # y (algebraic variable)
    "noise",   # non-math clutter / smudges / fragments
]

NUM_CLASSES: int = len(CLASSES)
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(CLASSES)}

# Pretty Unicode symbol shown in the UI and visualizations
CLASS_TO_DISPLAY: dict[str, str] = {
    **{str(d): str(d) for d in range(10)},
    "add": "+",
    "sub": "-",
    "mul": "×",
    "div": "÷",
    "lparen": "(",
    "rparen": ")",
    "eq": "=",
    "x": "x",
    "y": "y",
    "noise": "∅",
}

# ASCII / SymPy-friendly token used by the expression parser
CLASS_TO_TOKEN: dict[str, str] = {
    **{str(d): str(d) for d in range(10)},
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "lparen": "(",
    "rparen": ")",
    "eq": "=",
    "x": "x",
    "y": "y",
    "noise": "",
}

NOISE_CLASS: str = "noise"
DIGIT_CLASSES: set[str] = {str(d) for d in range(10)}
VARIABLE_CLASSES: set[str] = {"x", "y"}
OPERATOR_CLASSES: set[str] = {"add", "sub", "mul", "div", "lparen", "rparen", "eq", "x", "y"}
