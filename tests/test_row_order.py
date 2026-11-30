"""Tests for the row-order check: when extracted text splits a row apart, the PDF stays.

The text extractor can put every label of a two-column table first and every value after
them. All the words are there, so the coverage check cannot see that anything is wrong.

An original can also be kept for other reasons (such as "no estimated gain"), so these tests
check the recorded reason, and that the same file IS replaced with the check turned off.

JS analogy: regression tests for a bug, plus unit tests for the small function behind the fix.
"""

# F811: pytest passes the imported `fake` fixture in by argument name, which the linter
# reads as defining the name twice.
# ruff: noqa: F811

import io
import random
from collections.abc import Callable
from pathlib import Path

import pdfplumber
import pytest
import respx
from fastapi.testclient import TestClient
from reportlab.lib import colors
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Table
from test_pdf_analysis import (  # noqa: F401
    HEIGHT,
    SENTENCE,
    WIDTH,
    analyze,
    build,
    detail,
    document,
    fixtures_dir,
    post,
    request_with,
    text,
    viewed,
)
from test_pdf_optimizer import QUESTION, decisions, forwarded
from test_pipeline import fake, records  # noqa: F401

from llm_interceptor_proxy.optimizers import pdf
from llm_interceptor_proxy.policy import AppConfig, PdfRules

WORDS = "report value region budget team result quarter review plan market cost growth".split()
NAMES = "alpha bravo carol delta echo fjord golf hotel india julia".split()
PAIRS = [(name, f"V{101 + index * 7}") for index, name in enumerate(NAMES)]
GRID = [("GRID", (0, 0), (-1, -1), 0.5, colors.black)]
MODES = {
    "balanced": {},
    "aggressive": {"X-Optimize-Level": "aggressive"},
    "text-only": {"X-PDF-Mode": "text-only"},
}


# --- pages ----------------------------------------------------------------------------------


def prose(canvas: Canvas, words: int, top: float = 790, width: float = 475) -> float:
    """Draw wrapped filler text and return the height where it ended."""
    rng = random.Random(7)
    filler = " ".join(rng.choice(WORDS) for _ in range(words))
    canvas.setFont("Helvetica", 10)
    for line in simpleSplit(filler, "Helvetica", 10, width):
        canvas.drawString(60, top, line)
        top -= 13
    return top


def pairs_page(kind: str, words: int = 320) -> Callable[[Canvas], None]:
    """Ten label and value pairs in two columns, below some ordinary text."""

    def draw(canvas: Canvas) -> None:
        top = prose(canvas, words) - 20 if words else 760
        canvas.setFont("Helvetica", 10)
        if kind == "invoice":
            for index, (label, value) in enumerate(PAIRS):
                canvas.drawString(80, top - index * 18, label)
                canvas.drawString(430, top - index * 18, value)
            return
        style = GRID if kind == "ruled" else []
        table = Table([list(pair) for pair in PAIRS], colWidths=[220, 220], style=style)
        _, height = table.wrapOn(canvas, WIDTH, HEIGHT)
        table.drawOn(canvas, (WIDTH - 440) / 2, top - height)

    return draw


LAYOUTS = {
    "ruled table": pairs_page("ruled"),
    "unruled table": pairs_page("unruled"),
    "invoice lines": pairs_page("invoice"),
    "short invoice": pairs_page("invoice", words=0),
}


def headings_with_dates(canvas: Canvas) -> None:
    """A date at the right of each heading: side by side, but still read together."""
    top = 790.0
    for index in range(4):
        canvas.setFont("Helvetica", 12)
        canvas.drawString(60, top, f"Section {NAMES[index]}")
        canvas.drawRightString(535, top, f"2026-0{index + 1}-15")
        top = prose(canvas, 80, top=top - 18) - 14


def words_apart(gap: float) -> Callable[[Canvas], None]:
    """Two 10 pt words on one line with `gap` points of space between them."""

    def draw(canvas: Canvas) -> None:
        canvas.setFont("Helvetica", 10)
        canvas.drawString(72, 700, "left")
        canvas.drawString(72 + canvas.stringWidth("left", "Helvetica", 10) + gap, 700, "right")

    return draw


def rows_of(data: bytes, zone: float = 0.08) -> list[list[str]]:
    """The visual rows the check finds on the first page."""
    with pdfplumber.open(io.BytesIO(data)) as document:
        page = document.pages[0]
        return pdf.visual_rows(page, page.extract_words(), zone)


# --- the problem, and the fix ---------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_split_label_and_value_rows_keep_the_original(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, layout: str, mode: str
) -> None:
    block = document(build(LAYOUTS[layout]), cache_control={"type": "ephemeral"})
    post(client, request_with(block), **MODES[mode])
    assert forwarded(fake) == [block, QUESTION]
    [decision] = decisions(tmp_path)
    assert (decision["action"], decision["reason"]) == (
        "passthrough",
        "extracted text splits rows apart on page(s) 1, so the original is kept",
    )
    [page] = decision["details"]["pages"]
    assert page["features"]["split_rows"] == len(PAIRS)
    # The page text is still saved, so the split can be looked at.
    assert decision["artifacts"] == ["originals/m0.b0.pdf", "optimized/m0.b0/page-001.md"]
    [folder] = (tmp_path / "debug").iterdir()
    saved = (folder / "optimized/m0.b0/page-001.md").read_text(encoding="utf-8")
    assert all(label in saved and value in saved for label, value in PAIRS)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_same_pages_are_replaced_with_the_check_off(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, layout: str, mode: str
) -> None:
    app = client.app
    app.state.config = AppConfig(pdf=PdfRules(row_order_check=False))  # type: ignore[union-attr]
    post(client, request_with(document(build(LAYOUTS[layout]))), **MODES[mode])
    [decision] = decisions(tmp_path)
    assert decision["action"] == "optimized"
    assert decision["details"]["pages"][0]["features"]["split_rows"] is None


def test_one_split_page_keeps_the_whole_file(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    block = document(build(text(*[SENTENCE] * 5), LAYOUTS["invoice lines"]))
    post(client, request_with(block))
    assert forwarded(fake) == [block, QUESTION]
    [decision] = decisions(tmp_path)
    assert decision["reason"] == (
        "extracted text splits rows apart on page(s) 2, so the original is kept"
    )
    assert [p["features"]["split_rows"] for p in decision["details"]["pages"]] == [0, 10]


def test_a_long_list_of_pages_is_cut_short_in_the_reason() -> None:
    result = analyze(build(*[LAYOUTS["short invoice"]] * 7))
    assert result.keep_reason == (
        "extracted text splits rows apart on page(s) 1, 2, 3, 4, 5 and 2 more, "
        "so the original is kept"
    )


def test_a_removed_header_cannot_hide_a_split_row() -> None:
    """A repeated header holds the first pair on one line. It is removed from the page text,
    so it must not count as that pair's row being together."""

    def with_header(body: Callable[[Canvas], None]) -> Callable[[Canvas], None]:
        def draw(canvas: Canvas) -> None:
            body(canvas)
            canvas.setFont("Helvetica", 10)
            canvas.drawString(72, HEIGHT - 30, " ".join(PAIRS[0]))

        return draw

    plain = with_header(text(*[SENTENCE] * 5))
    result = analyze(build(with_header(LAYOUTS["short invoice"]), plain, plain))
    assert " ".join(PAIRS[0]) in result.pages[0].removed_lines
    assert result.pages[0].features.split_rows == len(PAIRS)


# --- the rule itself, on plain text ---------------------------------------------------------

TWO = [["alpha", "V101"], ["bravo", "V108"]]
MISLEADING = {
    "value shares a line with the next label": (TWO, "alpha\nV101 bravo\nV108"),
    "values swapped": (TWO, "alpha\nV108\nbravo\nV101"),
    "all labels, then all values": (TWO, "alpha\nbravo\nV101\nV108"),
    "same, with equal values": (
        [["alpha", "Paid"], ["bravo", "Paid"]],
        "alpha\nbravo\nPaid\nPaid",
    ),
    "next line only starts like the value": ([["alpha", "1"]], "alpha\n12 units"),
    "value lands after the wrong label": ([["alpha", "V101"]], "alpha\nbravo\nV101"),
    "two blocks side by side": (
        [["north", "red"], ["south", "blue"]],
        "north\nsouth\nred\nblue",
    ),
    "other text before the value": ([["alpha", "V101"]], "alpha\nnot V101"),
    "other text after the label": ([["alpha", "V101"]], "alpha total\nV101"),
    "wrong order on one line": ([["alpha", "V101"]], "V101 alpha"),
    "value missing": ([["alpha", "V101"]], "alpha"),
    "only the last of three pieces is apart": (
        [["alpha", "mid", "V101"]],
        "alpha mid\nother\nV101",
    ),
}
CONNECTED = {
    "same line": (TWO, "alpha V101\nbravo V108"),
    "same table row": (TWO, "| alpha | V101 |\n| --- | --- |\n| bravo | V108 |"),
    "other text between them on one line": ([["alpha", "V101"]], "alpha is V101 today"),
    "value is the whole next line": (TWO, "alpha\nV101\n\nbravo\nV108"),
    "label ends its line": ([["July 2023", "Developer"]], "Since July 2023\nDeveloper\nmore"),
    "spacing and case differ": ([["Alpha one", "V 101"]], "alphaone\nv101"),
    "a row with one piece": ([["alpha"]], "something else"),
}


@pytest.mark.parametrize("name", MISLEADING)
def test_misleading_text_counts_as_split(name: str) -> None:
    rows, markdown = MISLEADING[name]
    assert pdf.count_split_rows(rows, markdown) >= 1


@pytest.mark.parametrize("name", CONNECTED)
def test_connected_text_does_not_count_as_split(name: str) -> None:
    rows, markdown = CONNECTED[name]
    assert pdf.count_split_rows(rows, markdown) == 0


@pytest.mark.parametrize(("gap", "pieces"), [(9.0, 1), (11.0, 2)])
def test_a_row_is_cut_only_at_a_gap_wider_than_the_text_is_tall(gap: float, pieces: int) -> None:
    expected = ["left right"] if pieces == 1 else ["left", "right"]
    assert rows_of(build(words_apart(gap))) == [expected]


# --- what must still be replaced ------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_headings_with_dates_are_still_replaced(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, mode: str
) -> None:
    data = build(headings_with_dates, headings_with_dates)
    post(client, request_with(document(data)), **MODES[mode])
    [decision] = decisions(tmp_path)
    assert decision["action"] == "optimized"
    assert [p["features"]["split_rows"] for p in decision["details"]["pages"]] == [0, 0]


def test_ordinary_text_is_still_replaced(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path
) -> None:
    data = (fixtures_dir / "text_only.pdf").read_bytes()
    post(client, request_with(document(data)))
    [decision] = decisions(tmp_path)
    assert decision["action"] == "optimized"
    assert [p["features"]["split_rows"] for p in decision["details"]["pages"]] == [0] * 12


@pytest.mark.parametrize("place", [HEIGHT - 30, 30], ids=["header area", "footer area"])
def test_rows_in_the_header_and_footer_areas_are_not_checked(place: float) -> None:
    def draw(canvas: Canvas) -> None:
        prose(canvas, 100, top=700)
        canvas.drawString(72, place, "left side")
        canvas.drawString(400, place - 1, "right side")

    assert ["left side", "right side"] not in rows_of(build(draw))
    assert ["left side", "right side"] in rows_of(build(draw), zone=0.0)


# --- which pages are checked ----------------------------------------------------------------


def test_a_page_sent_only_as_a_picture_is_not_checked() -> None:
    data = build(LAYOUTS["invoice lines"])
    forced = analyze(data, force_image_pages=(1,))
    assert forced.pages[0].page_class == "FORCED_IMAGE"
    assert (forced.pages[0].features.split_rows, forced.keep_reason) == (None, None)


def test_the_same_page_is_checked_when_its_text_is_sent_instead() -> None:
    data = build(LAYOUTS["invoice lines"])
    # Forcing is ignored in text-only mode, so the text is what would be sent.
    forced = analyze(data, mode="text-only", force_image_pages=(1,))
    assert forced.pages[0].page_class == "FORCED_IMAGE"
    assert forced.pages[0].features.split_rows == len(PAIRS)
    assert forced.keep_reason is not None


@pytest.mark.parametrize(
    ("mode", "strategy", "checked"),
    [
        ("hybrid", "image+text", True),
        ("hybrid", "image-only", False),
        ("text-only", "image-only", True),
    ],
)
def test_a_complex_page_is_checked_only_when_its_text_is_sent(
    fixtures_dir: Path, mode, strategy, checked: bool
) -> None:
    result = analyze((fixtures_dir / "two_column.pdf").read_bytes(), mode, strategy)
    assert {page.page_class for page in result.pages} == {"COMPLEX"}
    assert all((page.features.split_rows is not None) == checked for page in result.pages)
    assert (result.keep_reason is not None) == checked


# --- the benchmark file, the debug viewer and the setting -----------------------------------


def test_the_mixed_benchmark_pdf_is_kept_because_of_its_narrow_table(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path
) -> None:
    block = document((fixtures_dir / "mixed.pdf").read_bytes())
    post(client, request_with(block))
    assert forwarded(fake) == [block, QUESTION]
    [decision] = decisions(tmp_path)
    assert decision["reason"] == (
        "extracted text splits rows apart on page(s) 4, so the original is kept"
    )
    assert [p["features"]["split_rows"] for p in decision["details"]["pages"]] == [
        0,
        0,
        0,
        1,
        0,
        None,
    ]


def test_viewer_shows_the_split_row_count(client: TestClient, fake: respx.MockRouter) -> None:
    html = detail(client, viewed(client, build(LAYOUTS["invoice lines"])))
    assert "extracted text splits rows apart on page(s) 1" in html
    assert "split_rows" in html
