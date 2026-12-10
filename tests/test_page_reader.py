"""Page reader: splitting the model's answer into lines, and the HTTP route (with a stand-in model)."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from app import server
from pipeline.page_lines import parse_page
from pipeline.page_reader import MAX_SIDE, PageReader, PageReaderUnavailable, _open_photo


def _latex(text: str) -> list[str]:
    return [line.latex for line in parse_page(text)]


@pytest.mark.parametrize(
    "raw",
    [
        "x + 1 = 3\nx = 2",
        "$x + 1 = 3$\n\n$x = 2$",
        "```latex\nx + 1 = 3 \\\\\nx = 2\n```",
        "$$x + 1 = 3$$\n$$x = 2$$",
        r"\[x + 1 = 3\] \[x = 2\]",
        "\\begin{align*}\nx + 1 &= 3 \\\\\n&x = 2\n\\end{align*}",
        "\\begin{tabular}{|l|}\n\\hline\n$x + 1 = 3$ \\\\\n\\hline\n$x = 2$ \\\\\n\\end{tabular}",
        r"\begin{array} { r l } x + 1 = 3 \\ x = 2 \end{array}",
    ],
)
def test_every_wrapping_gives_the_same_lines(raw: str) -> None:
    assert _latex(raw) == ["x + 1 = 3", "x = 2"]


def test_wrong_maths_is_left_wrong() -> None:
    assert _latex("2 + 2 = 5\n\\frac{6}{4} = 3") == ["2 + 2 = 5", r"\frac{6}{4} = 3"]


@pytest.mark.parametrize(
    "block",
    [
        r"\begin{cases} x + y = 1 \\ x - y = 3 \end{cases}",
        r"\left\{ \begin{array}{l} x + y = 1 \\ x - y = 3 \end{array} \right.",
        r"\begin{array}{c|cc} 1 & 2 & 3 \\ \hline & 2 & 5 \end{array}",
        r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}",
    ],
)
def test_blocks_that_are_maths_stay_whole(block: str) -> None:
    assert _latex(f"{block}\nx = 2") == [block, "x = 2"]


def test_bracket_after_a_row_end_is_not_eaten() -> None:
    assert _latex(r"x = 1 \\[2(3)]^2 \\[4pt] y = 2") == ["x = 1", "[2(3)]^2", "y = 2"]


@pytest.mark.parametrize(
    ("raw", "label", "latex"),
    [
        ("3. $x = 2$", "3.", "x = 2"),
        (r"\textbf{4.} $x = 2$", "4.", "x = 2"),
        (r"\text{a.} \quad x = 2", "a.", "x = 2"),
        ("b) x = 2", "b)", "x = 2"),
        ("2. 3 = 6", "", "2. 3 = 6"),  # could be a product
        ("2.5 = x", "", "2.5 = x"),
        ("(2) (3) = 6", "", "(2) (3) = 6"),
    ],
)
def test_question_numbers(raw: str, label: str, latex: str) -> None:
    (line,) = parse_page(raw)
    assert (line.label, line.latex) == (label, latex)


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        ("Answer the question", "words"),
        (r"\text{Solution}", "words"),
        ("Find $x$ when $x + 1 = 3$", "math"),
        ("x = 5 metres", "math"),
        ("ABCD", "math"),
        ("24abc", "math"),
        ("12ab - 3ab", "math"),
    ],
)
def test_only_lines_without_maths_count_as_words(raw: str, kind: str) -> None:
    assert [line.kind for line in parse_page(raw)] == [kind]


def test_confidence_is_the_weakest_token_on_that_line() -> None:
    # tokens: "x=" "2" "\n" "y=" "3"; the newline's own probability belongs to neither line
    spans = [(0, 2, 0.9), (2, 3, 0.4), (3, 4, 0.1), (4, 6, 0.95), (6, 7, 0.8)]
    assert [line.confidence for line in parse_page("x=2\ny=3", spans)] == [0.4, 0.8]


@pytest.mark.parametrize("raw", ["", "```latex\n```", r"\begin{cases} x", "}}{{", "$", "\\", r"\end{align}"])
def test_broken_answers_do_not_crash(raw: str) -> None:
    parse_page(raw)


def _photo(width: int = 300, height: int = 200, orientation: int | None = None) -> bytes:
    buf = io.BytesIO()
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    Image.new("RGB", (width, height), "white").save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def test_photo_is_turned_upright_and_shrunk() -> None:
    assert _open_photo(_photo(orientation=6)).size == (200, 300)
    assert max(_open_photo(_photo(4000, 1000)).size) == MAX_SIDE


@pytest.fixture()
def fake_reader(monkeypatch: pytest.MonkeyPatch) -> PageReader:
    reader = PageReader()
    reader._model = object()
    text = "x=2\ny=3"
    spans = [(0, 3, 0.2), (3, 4, 1.0), (4, 7, 0.99)]
    monkeypatch.setattr(reader, "_generate", lambda photo: (text, spans, False))
    monkeypatch.setattr(server, "page_reader", reader)
    return reader


def test_read_page_route(client, fake_reader: PageReader) -> None:
    res = client.post("/api/read-page", files={"file": ("p.jpg", _photo(), "image/jpeg")})
    assert res.status_code == 200, res.text
    body = res.json()
    assert [(x["latex"], x["unsure"]) for x in body["lines"]] == [("x=2", True), ("y=3", False)]
    assert body["cut_off"] is False


def test_read_page_rejects_non_images(client, fake_reader: PageReader) -> None:
    assert client.post("/api/read-page", files={"file": ("p.jpg", b"nope", "image/jpeg")}).status_code == 400
    cut = _photo()[:200]
    assert client.post("/api/read-page", files={"file": ("p.jpg", cut, "image/jpeg")}).status_code == 400


def test_missing_model_says_what_to_do(client, monkeypatch: pytest.MonkeyPatch) -> None:
    reader = PageReader()
    monkeypatch.setattr(reader, "problem", lambda: "Run the download.")
    monkeypatch.setattr(server, "page_reader", reader)
    assert client.get("/api/page-reader-info").json() == {
        "available": False,
        "loaded": False,
        "problem": "Run the download.",
    }
    res = client.post("/api/read-page", files={"file": ("p.jpg", _photo(), "image/jpeg")})
    assert res.status_code == 503 and res.json()["detail"] == "Run the download."
    with pytest.raises(PageReaderUnavailable):
        reader.read(_photo())
