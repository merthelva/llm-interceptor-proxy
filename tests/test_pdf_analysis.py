"""Tests for PDF analysis: each page's class, the reason for it, and what stays unchanged.

A right label for the wrong reason would pass a label-only test, so reasons are checked too.

JS analogy: unit tests for a classifier, plus integration tests with a mocked API.
"""

# F811: pytest passes the imported `fake` fixture in by argument name, which the linter
# reads as defining the name twice.
# ruff: noqa: F811

import base64
import importlib
import io
import json
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
import respx
from fastapi.testclient import TestClient
from pdfplumber.page import Page
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Table
from test_pipeline import COUNT_ONLY, failed, fake, records  # noqa: F401
from test_proxy_passthrough import BODY

from llm_interceptor_proxy import pipeline
from llm_interceptor_proxy.debug import routes
from llm_interceptor_proxy.optimizers import pdf
from llm_interceptor_proxy.policy import (
    ComplexStrategy,
    PdfMode,
    PdfRules,
    build_policy,
    load_config,
)

PROJECT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = A4
PDF_NAMES = (
    "text_only.pdf",
    "mixed.pdf",
    "two_column.pdf",
    "complex_table.pdf",
    "scanned.pdf",
)
SENTENCE = "The team reviewed the results and noted steady progress."


@pytest.fixture(scope="module")
def fixtures_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("pdf-fixtures")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(PROJECT / "scripts"))
        make = importlib.import_module("make_fixtures")
        for name in PDF_NAMES:
            make.FILES[name](folder / name)
    return folder


def build(*pages: Callable[[Canvas], None]) -> bytes:
    """A PDF with one page for each drawing function."""
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=A4, invariant=1)
    for draw in pages:
        draw(canvas)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def text(*lines: str) -> Callable[[Canvas], None]:
    def draw(canvas: Canvas) -> None:
        for index, line in enumerate(lines):
            canvas.drawString(72, 700 - index * 30, line)

    return draw


def pictures(*boxes: tuple[float, float, float, float]) -> Callable[[Canvas], None]:
    """A line of text plus a picture in each (x, y, width, height) box."""
    image = ImageReader(Image.new("RGB", (40, 40), "navy"))

    def draw(canvas: Canvas) -> None:
        canvas.drawString(72, 750, SENTENCE)
        for x, y, width, height in boxes:
            canvas.drawImage(image, x, y, width=width, height=height)

    return draw


def short_cell_table(canvas: Canvas) -> None:
    rows = [[f"v{r}-{c}" for c in range(4)] for r in range(25)]
    table = Table(rows, colWidths=[110] * 4, style=[("GRID", (0, 0), (-1, -1), 0.5, colors.black)])
    _, height = table.wrapOn(canvas, WIDTH, HEIGHT)
    table.drawOn(canvas, 70, HEIGHT - 100 - height)


def line_grid(count: int) -> bytes:
    """`count` horizontal lines crossing `count` vertical ones, on a page big enough."""
    size = count * 6 + 40
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(size, size), invariant=1)
    canvas.drawString(20, size - 12, SENTENCE)
    for index in range(count):
        at = 20 + index * 6
        canvas.line(20, at, size - 20, at)
        canvas.line(at, 20, at, size - 20)
    canvas.save()
    return buffer.getvalue()


def analyze(
    data: bytes, mode: PdfMode = "hybrid", strategy: ComplexStrategy = "image+text", **rules
) -> pdf.PdfAnalysis:
    return pdf.analyze_pdf(data, PdfRules(**rules), mode, strategy)


def classes(analysis: pdf.PdfAnalysis) -> list[str]:
    return [page.page_class for page in analysis.pages]


# --- the fixtures: class AND reason --------------------------------------------------------


def test_text_only_pages_are_text_and_lose_header_and_footer(fixtures_dir: Path) -> None:
    result = analyze((fixtures_dir / "text_only.pdf").read_bytes())
    assert classes(result) == ["TEXT"] * 12
    for page in result.pages:
        assert page.reason == "no figures and no complex condition"
        # Pages 10-12 matter: their footer has one digit more than the others.
        assert page.removed_lines == ["ACME Corp - Internal Report", f"Page {page.page} of 12"]
        assert "ACME Corp" not in page.markdown and f"Page {page.page} of 12" not in page.markdown
        assert page.features.coverage >= 0.9
    assert "BLUE HERON" in result.pages[6].markdown


def test_mixed_pages(fixtures_dir: Path) -> None:
    result = analyze((fixtures_dir / "mixed.pdf").read_bytes())
    assert classes(result) == ["TEXT", "TEXT_WITH_FIGURES", "TEXT", "TEXT", "COMPLEX", "BLANK"]
    p1, p2, _, p4, p5, p6 = result.pages
    assert p1.features.tables_total == 0 and p1.features.figures == 0
    assert p2.reason == "1 figure(s) and no complex condition"
    assert (p2.features.image_count, p2.features.figures) == (1, 1)
    assert p2.features.image_area_ratio == pytest.approx(400 * 250 / (WIDTH * HEIGHT), rel=0.01)
    assert (p4.features.tables_total, p4.features.tables_valid) == (1, 1)
    assert p4.features.vector_objects == 0  # the table's own lines do not count
    assert "Widget B" in p4.markdown and "340" in p4.markdown
    assert p5.reason == "272 vector objects (>= 200)"  # and nothing else
    assert p6.reason == "0 letters or digits (< 5), no images, 0 vector objects (< 5)"


def test_two_columns_is_the_only_reason(fixtures_dir: Path) -> None:
    data = (fixtures_dir / "two_column.pdf").read_bytes()
    result = analyze(data)
    assert [(p.page_class, p.reason) for p in result.pages] == [
        ("COMPLEX", "two-column layout")
    ] * 3
    assert classes(analyze(data, two_column_detection=False)) == ["TEXT"] * 3


def test_invalid_table_is_the_only_reason(fixtures_dir: Path) -> None:
    data = (fixtures_dir / "complex_table.pdf").read_bytes()
    [page] = analyze(data).pages
    assert (page.page_class, page.reason) == ("COMPLEX", "1 of 1 table(s) invalid")
    assert not page.features.two_column
    assert classes(analyze(data, table_validation=False)) == ["TEXT"]
    # The same table passes once the limits allow its 13% of merged cells.
    assert classes(analyze(data, table_max_none_ratio=0.2)) == ["TEXT"]


def test_scanned_pages(fixtures_dir: Path) -> None:
    result = analyze((fixtures_dir / "scanned.pdf").read_bytes())
    assert [(p.page_class, p.reason) for p in result.pages] == [
        ("SCANNED", "0 letters or digits (< 20) with 1 image(s) and 0 vector objects")
    ] * 2


def test_a_table_of_short_cells_still_counts_as_two_columns() -> None:
    """A known false positive that the user chose to keep until after Step 11."""
    [page] = analyze(build(short_cell_table)).pages
    assert (page.page_class, page.reason) == ("COMPLEX", "two-column layout")
    assert page.features.tables_valid == 1


# --- the other rules -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("draw", "expected"),
    [
        (text("ab12"), "BLANK"),
        (text("ab123"), "TEXT"),  # 5 characters is no longer blank, and nothing is drawn
        (lambda c: [c.line(50, 100 + i * 20, 90, 100 + i * 20) for i in range(4)], "BLANK"),
        (lambda c: [c.line(50, 100 + i * 20, 90, 100 + i * 20) for i in range(5)], "SCANNED"),
        (pictures((100, 100, 300, 300)), "TEXT_WITH_FIGURES"),
    ],
    ids=["4-chars", "5-chars", "4-lines", "5-lines", "figure"],
)
def test_blank_and_scanned_boundaries(draw: Callable[[Canvas], None], expected: str) -> None:
    assert classes(analyze(build(draw))) == [expected]


@pytest.mark.parametrize(
    ("box", "figures"),
    [
        ((100, 100, 101, 101), 1),  # just over 2% of the page
        ((100, 100, 99, 99), 0),  # just under
        ((20, 100, 550, 19), 0),  # large enough, but under 20 points high
        ((20, 100, 19, 700), 0),  # large enough, but under 20 points wide
        ((WIDTH - 15, 100, 400, 400), 0),  # almost all of it is off the page
        ((WIDTH - 100, 100, 400, 400), 1),
    ],
)
def test_what_counts_as_a_figure(box: tuple, figures: int) -> None:
    [page] = analyze(build(pictures(box))).pages
    assert (page.features.image_count, page.features.figures) == (1, figures)


def test_too_many_figures_is_complex() -> None:
    boxes = [(40 + i * 105, 200, 100, 150) for i in range(5)]
    [page] = analyze(build(pictures(*boxes))).pages
    assert (page.page_class, page.reason) == ("COMPLEX", "5 figures (> 4)")


def test_low_text_coverage_is_complex(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf, "_page_markdown", lambda reader, index: "The team")
    [page] = analyze(build(text(SENTENCE))).pages
    assert page.page_class == "COMPLEX"
    assert page.reason == "Markdown keeps only 15% of the text (< 90%)"


def test_every_complex_condition_is_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf, "_page_markdown", lambda reader, index: "")
    boxes = [(40 + i * 105, 200, 100, 150) for i in range(5)]
    [page] = analyze(build(pictures(*boxes))).pages
    assert page.reason.split("; ") == [
        "5 figures (> 4)",
        "Markdown keeps only 0% of the text (< 90%)",
    ]


# --- forced pages and planned output -------------------------------------------------------


def test_forced_pages_win_and_missing_pages_are_recorded() -> None:
    data = build(text(SENTENCE), lambda c: None, text(SENTENCE))
    result = analyze(data, force_image_pages=(2, 3, 9))
    assert classes(result) == ["TEXT", "FORCED_IMAGE", "FORCED_IMAGE"]  # even the blank page
    assert result.pages[1].reason == "page 2 is in the forced image pages"
    assert result.pages[1].output == "page image"
    assert result.ignored_forced_pages == [9]


def test_text_only_mode_says_forcing_is_ignored() -> None:
    [page] = analyze(build(text(SENTENCE)), mode="text-only", force_image_pages=(1,)).pages
    assert page.page_class == "FORCED_IMAGE"
    assert page.output == "markdown"
    assert page.reason.endswith("; forcing is ignored in text-only mode")


@pytest.mark.parametrize(
    ("page_class", "hybrid_both", "hybrid_image", "text_only"),
    [
        ("FORCED_IMAGE", "page image", "page image", "markdown"),
        ("BLANK", "dropped", "dropped", "dropped"),
        (
            "SCANNED",
            "page image",
            "page image",
            "[Page 3: no text layer; omitted in text-only mode]",
        ),
        ("COMPLEX", "page image + markdown", "page image", "markdown"),
        (
            "TEXT_WITH_FIGURES",
            "markdown + one cropped image per figure",
            "markdown + one cropped image per figure",
            "markdown + [Figure omitted] per figure",
        ),
        ("TEXT", "markdown", "markdown", "markdown"),
    ],
)
def test_planned_output(page_class, hybrid_both, hybrid_image, text_only) -> None:
    assert pdf._planned_output(page_class, 3, "hybrid", "image+text") == hybrid_both
    assert pdf._planned_output(page_class, 3, "hybrid", "image-only") == hybrid_image
    assert pdf._planned_output(page_class, 3, "text-only", "image+text") == text_only


# --- headers and footers -------------------------------------------------------------------


def page_with(
    number: int, *body: str, header: str = "", footer: str | None = None
) -> Callable[[Canvas], None]:
    def draw(canvas: Canvas) -> None:
        if header:
            canvas.drawString(72, HEIGHT - 30, header)
        text(*body)(canvas)
        canvas.drawString(300, 30, str(number) if footer is None else footer)

    return draw


@pytest.mark.parametrize("total", [3, 30])
def test_a_page_number_footer_never_takes_a_number_from_the_body(total: int) -> None:
    body = (SENTENCE, "North", "340", "South", "75", "7")
    result = analyze(build(*[page_with(n, *body) for n in range(1, total + 1)]))
    for page in result.pages:
        assert page.removed_lines == [str(page.page)]
        left = [line.strip() for line in page.markdown.splitlines() if line.strip()]
        assert left[-5:] == ["North", "340", "South", "75", "7"]


def test_a_page_without_the_footer_keeps_its_body_numbers() -> None:
    pages: list[Callable[[Canvas], None]] = [page_with(n, SENTENCE) for n in (1, 2, 3)]
    pages.append(text(SENTENCE, "340"))  # no footer on this page
    last = analyze(build(*pages)).pages[3]
    assert last.removed_lines == []
    assert "340" in last.markdown


def test_a_body_copy_of_the_header_stays() -> None:
    header = "ACME Report"
    pages = [page_with(n, SENTENCE, header, header=header) for n in (1, 2, 3)]
    for page in analyze(build(*pages)).pages:
        assert page.removed_lines.count(header) == 1
        assert page.markdown.count(header) == 1
        assert page.markdown.index(SENTENCE) < page.markdown.index(header)  # the body one


@pytest.mark.parametrize(
    ("with_header", "total", "removed"),
    [(2, 4, True), (1, 4, False), (2, 2, False)],
    ids=["half the pages", "a quarter", "under 3 pages"],
)
def test_when_a_line_counts_as_repeated(with_header: int, total: int, removed: bool) -> None:
    pages = [
        page_with(n, SENTENCE, header="Confidential" if n <= with_header else "", footer="")
        for n in range(1, total + 1)
    ]
    first = analyze(build(*pages)).pages[0]
    assert first.removed_lines == (["Confidential"] if removed else [])


@pytest.mark.parametrize("shift", [500, -500])
def test_zones_work_when_the_page_does_not_start_at_zero(shift: int) -> None:
    pages = [page_with(n, SENTENCE, header="Confidential") for n in (1, 2, 3)]
    writer = PdfWriter(clone_from=io.BytesIO(build(*pages)))
    for page in writer.pages:
        # Move the content and the page by the same amount: it looks exactly the same.
        page.add_transformation((1, 0, 0, 1, 0, shift))
        page.mediabox = RectangleObject((0, shift, WIDTH, HEIGHT + shift))
    out = io.BytesIO()
    writer.write(out)
    moved = out.getvalue()
    assert float(PdfReader(io.BytesIO(moved)).pages[0].mediabox.bottom) == shift
    assert [p.removed_lines for p in analyze(moved).pages] == [
        ["Confidential", str(n)] for n in (1, 2, 3)
    ]


# --- the limit on table searching ----------------------------------------------------------


def test_dense_line_grids_skip_the_table_search(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_run(self, *args, **kwargs):
        raise AssertionError("the table search ran")

    monkeypatch.setattr(Page, "find_tables", must_not_run)
    # MarkItDown has its own PDF code, which does not search for tables this way.
    [page] = analyze(line_grid(71), vector_object_threshold=10_000).pages
    assert page.page_class == "COMPLEX"
    assert page.reason == (
        "too many lines to check for tables (71 horizontal x 71 vertical positions > 5000)"
    )
    assert (page.features.tables_total, page.features.tables_valid) == (None, None)


@pytest.mark.parametrize(("limit", "searched"), [(100, True), (99, False)])
def test_the_line_limit_comes_from_the_rules(limit: int, searched: bool) -> None:
    [page] = analyze(line_grid(10), table_search_max_grid=limit).pages  # 10 x 10 = 100
    assert (page.features.tables_total is not None) == searched


def test_the_toml_file_matches_the_built_in_pdf_rules() -> None:
    assert load_config(PROJECT / "optimizer.toml").pdf == PdfRules()
    assert build_policy({}, load_config(PROJECT / "optimizer.toml")).pdf_rules == PdfRules()


# --- files that are not analyzed -----------------------------------------------------------


def encrypted(user_password: str, algorithm: str) -> bytes:
    writer = PdfWriter(clone_from=io.BytesIO(build(text(SENTENCE))))
    writer.encrypt(user_password, owner_password="owner", algorithm=algorithm)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.fixture
def no_pdfplumber(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_open(*args, **kwargs):
        raise AssertionError("pdfplumber opened a file that must be left alone")

    monkeypatch.setattr(pdf.pdfplumber, "open", must_not_open)


@pytest.mark.parametrize("algorithm", ["RC4-128", "AES-256"])
@pytest.mark.parametrize("password", ["secret", ""])
def test_encrypted_pdfs_are_left_alone(password: str, algorithm: str, no_pdfplumber) -> None:
    result = analyze(encrypted(password, algorithm))
    assert (result.skip_reason, result.pages) == ("encrypted PDF", [])


def test_over_600_pages_is_left_alone(no_pdfplumber) -> None:
    result = analyze(build(*[lambda c: None] * 601))
    assert (result.skip_reason, result.page_count) == ("too many pages", 601)


def test_exactly_the_page_limit_is_analyzed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf, "MAX_PAGE", 2)  # analyzing a real 600 would slow every test run
    assert len(analyze(build(text("one"), text("two"))).pages) == 2
    assert analyze(build(text("1"), text("2"), text("3"))).skip_reason == "too many pages"


def test_a_pdf_without_pages() -> None:
    out = io.BytesIO()
    PdfWriter().write(out)
    assert analyze(out.getvalue()).skip_reason == "PDF has no pages"


GOOD = build(text(SENTENCE))


@pytest.mark.parametrize(
    "data",
    [b"", b"not a pdf" * 20, b"%PDF-1.4\n", GOOD[: len(GOOD) // 2], GOOD[:-60]],
    ids=["empty", "garbage", "header only", "cut in half", "end missing"],
)
def test_broken_files_raise(data: bytes) -> None:
    with pytest.raises(Exception):  # noqa: B017 - the libraries raise many different types
        analyze(data)


def test_libraries_that_disagree_on_page_count_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    real_open = pdf.pdfplumber.open
    monkeypatch.setattr(pdf.pdfplumber, "open", lambda _: real_open(io.BytesIO(GOOD)))
    with pytest.raises(ValueError, match="disagree on the page count: 2 and 1"):
        analyze(build(text("one"), text("two")))


# --- in the pipeline: decisions only -------------------------------------------------------


def document(data: bytes, **extra) -> dict:
    encoded = base64.b64encode(data).decode("ascii")
    source = {"type": "base64", "media_type": "application/pdf", "data": encoded}
    return {"type": "document", "source": source, **extra}


def request_with(*blocks: dict) -> dict:
    content = [*blocks, {"type": "text", "text": "Summarize"}]
    return {**BODY, "messages": [{"role": "user", "content": content}]}


def post(client: TestClient, body: dict, **headers: str):
    response = client.post("/v1/messages", json=body, headers=headers)
    assert response.status_code == 200
    return response


@pytest.fixture
def analyzed(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Records every call to the analyzer, and the thread it ran on."""
    threads: list[int] = []
    real = pipeline.analyze_pdf

    def spy(*args):
        threads.append(threading.get_ident())
        return real(*args)

    monkeypatch.setattr(pipeline, "analyze_pdf", spy)
    return threads


@pytest.mark.parametrize("level", ["balanced", "aggressive"])
def test_the_pdf_is_forwarded_unchanged(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path, level: str
) -> None:
    data = (fixtures_dir / "mixed.pdf").read_bytes()
    block = document(data, title="Mixed", cache_control={"type": "ephemeral"})
    body = request_with(block)
    post(client, body, **{"X-Optimize-Level": level, "X-PDF-Force-Image-Pages": "1"})
    for route in ("messages", "count"):
        for call in fake[route].calls:
            assert json.loads(call.request.content)["messages"] == body["messages"]
    [decision] = records(tmp_path)[0]["decisions"]
    assert (decision["id"], decision["kind"], decision["action"], decision["reason"]) == (
        "m0.b0",
        "pdf",
        "passthrough",
        "analysis only (Step 6)",
    )
    assert decision["before"]["pages"] == 6 and decision["before"]["bytes"] == len(data)
    pages = decision["details"]["pages"]
    assert [p["class"] for p in pages][:2] == ["FORCED_IMAGE", "TEXT_WITH_FIGURES"]
    assert set(pages[0]) == {
        "page",
        "class",
        "output",
        "reason",
        "features",
        "removed_lines",
        "artifacts",
    }
    complex_output = "page image" if level == "aggressive" else "page image + markdown"
    assert pages[4]["output"] == complex_output


def test_count_only_analyzes_without_calling_messages(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, analyzed: list[int]
) -> None:
    post(client, request_with(document(GOOD)), **COUNT_ONLY)
    assert len(analyzed) == 1
    assert not fake["messages"].called


def test_analysis_runs_off_the_event_loop_thread(
    client: TestClient, fake: respx.MockRouter, analyzed: list[int], monkeypatch
) -> None:
    loop_threads: list[int] = []
    real = pipeline._optimize

    async def spy(*args):
        loop_threads.append(threading.get_ident())
        return await real(*args)

    monkeypatch.setattr(pipeline, "_optimize", spy)
    post(client, request_with(document(GOOD)), **COUNT_ONLY)
    assert analyzed and loop_threads and analyzed[0] != loop_threads[0]


@pytest.mark.parametrize(
    ("headers", "extra", "reason"),
    [
        ({"X-PDF-Mode": "passthrough"}, {}, "PDF mode is passthrough"),
        (
            {},
            {"citations": {"enabled": True}},
            "citations enabled; document block must be preserved",
        ),
    ],
    ids=["mode", "citations"],
)
def test_pdfs_that_are_never_opened(
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    analyzed: list[int],
    headers: dict,
    extra: dict,
    reason: str,
) -> None:
    body = request_with(document(GOOD, **extra))
    post(client, body, **headers)
    [decision] = records(tmp_path)[0]["decisions"]
    assert (decision["action"], decision["reason"], decision["details"]) == (
        "passthrough",
        reason,
        {},
    )
    assert analyzed == []
    assert json.loads(fake["messages"].calls.last.request.content) == body


def test_citations_switched_off_are_analyzed(
    client: TestClient, fake: respx.MockRouter, analyzed: list[int]
) -> None:
    post(client, request_with(document(GOOD, citations={"enabled": False})), **COUNT_ONLY)
    assert len(analyzed) == 1


def test_level_off_records_nothing(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, analyzed: list[int]
) -> None:
    post(client, request_with(document(GOOD)), **{"X-Optimize-Level": "off"})
    assert analyzed == [] and records(tmp_path)[0]["decisions"] == []


@pytest.mark.parametrize(
    ("data", "action", "reason"),
    [
        (encrypted("secret", "AES-256"), "passthrough", "encrypted PDF"),
        (b"not a pdf" * 20, "error", "PdfStreamError: Stream has ended unexpectedly"),
    ],
    ids=["encrypted", "broken"],
)
def test_unreadable_pdfs_still_reach_the_api(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, data, action, reason
) -> None:
    body = request_with(document(data))
    post(client, body)
    [decision] = records(tmp_path)[0]["decisions"]
    assert (decision["action"], decision["reason"]) == (action, reason)
    assert json.loads(fake["messages"].calls.last.request.content) == body


@pytest.mark.parametrize("crash", [RecursionError("too deep"), MemoryError()])
def test_a_crashing_analyzer_never_fails_the_request(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, monkeypatch, crash
) -> None:
    def explode(*args):
        raise crash

    monkeypatch.setattr(pipeline, "analyze_pdf", explode)
    body = request_with(document(GOOD))
    post(client, body)
    [decision] = records(tmp_path)[0]["decisions"]
    assert decision["action"] == "error"
    assert decision["reason"].startswith(type(crash).__name__)
    assert json.loads(fake["messages"].calls.last.request.content) == body


def test_a_pdf_inside_a_tool_result(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    result = {"type": "tool_result", "tool_use_id": "t1", "content": [document(GOOD)]}
    post(client, request_with(result), **COUNT_ONLY)
    [decision] = records(tmp_path)[0]["decisions"]
    assert (decision["id"], decision["before"]["pages"]) == ("m0.b0.t0", 1)
    assert len(list((tmp_path / "debug").glob("*/optimized/m0.b0.t0/page-001.md"))) == 1


def test_page_text_goes_into_files_not_into_the_log(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path
) -> None:
    data = (fixtures_dir / "text_only.pdf").read_bytes()
    request_id = post(client, request_with(document(data)), **COUNT_ONLY).json()["request_id"]
    saved = tmp_path / "debug" / request_id / "optimized" / "m0.b0"
    assert sorted(p.name for p in saved.iterdir()) == [f"page-{n:03}.md" for n in range(1, 13)]
    page_seven = (saved / "page-007.md").read_text(encoding="utf-8")
    assert "BLUE HERON" in page_seven and "ACME Corp" not in page_seven
    log = (tmp_path / "logs" / "requests.jsonl").read_text(encoding="utf-8")
    assert "BLUE HERON" not in log
    [decision] = records(tmp_path)[0]["decisions"]
    assert decision["details"]["pages"][6]["artifacts"] == ["optimized/m0.b0/page-007.md"]
    assert "optimized/m0.b0/page-007.md" in decision["artifacts"]


def test_no_files_are_named_when_debug_files_are_off(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    config = client.app.state.config  # type: ignore[attr-defined]
    general = config.general.model_copy(update={"debug_artifacts": False})
    client.app.state.config = config.model_copy(update={"general": general})  # type: ignore[attr-defined]
    post(client, request_with(document(GOOD)), **COUNT_ONLY)
    [decision] = records(tmp_path)[0]["decisions"]
    assert decision["artifacts"] == [] and decision["details"]["pages"][0]["artifacts"] == []
    assert not (tmp_path / "debug").exists()


def test_a_failed_count_leaves_savings_empty(client: TestClient, fake: respx.MockRouter) -> None:
    fake["count"].mock(return_value=failed(400))
    result = post(client, request_with(document(GOOD)), **COUNT_ONLY).json()
    assert result["tokens_before_estimated"] and result["saved_tokens"] is None


# --- the debug viewer ----------------------------------------------------------------------


def viewed(client: TestClient, data: bytes, **headers: str) -> str:
    response = post(client, request_with(document(data)), **COUNT_ONLY, **headers)
    return response.json()["request_id"]


def detail(client: TestClient, request_id: str) -> str:
    response = client.get(f"/_debug/{request_id}")
    assert response.status_code == 200
    return response.text


def test_viewer_shows_pages(client: TestClient, fake: respx.MockRouter, fixtures_dir: Path) -> None:
    data = (fixtures_dir / "mixed.pdf").read_bytes()
    html = detail(client, viewed(client, data, **{"X-PDF-Force-Image-Pages": "1,40"}))
    for expected in (
        "FORCED_IMAGE",
        "TEXT_WITH_FIGURES",
        "272 vector objects (&gt;= 200)",
        "page image + markdown",
        "<summary>page Markdown</summary>",
        "Widget B",
        "forced pages that this PDF does not have: 40",
    ):
        assert expected in html


def test_viewer_escapes_text_from_the_pdf(client: TestClient, fake: respx.MockRouter) -> None:
    attack = "<script>alert(1)</script>"
    pages = [page_with(n, SENTENCE, "body " + attack, header=attack) for n in (1, 2, 3)]
    html = detail(client, viewed(client, build(*pages)))
    assert "<script>" not in html
    assert "removed header/footer lines" in html
    assert html.count("&lt;script&gt;") >= 6  # page text and removed lines, on 3 pages


def edit_log(root: Path, change: Callable[[dict], None]) -> None:
    [record] = records(root)
    change(record["decisions"][0])
    (root / "logs" / "requests.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    "name",
    ["../../outside.md", "optimized/../../../outside.md", "{outside}", "original_request.json"],
)
def test_viewer_reads_only_page_files_of_this_request(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, name: str
) -> None:
    request_id = viewed(client, GOOD)
    outside = tmp_path / "outside.md"
    outside.write_text("TOP-SECRET", encoding="utf-8")
    (tmp_path / "debug" / request_id / "original_request.json").write_text("TOP-SECRET")

    def point_elsewhere(decision: dict) -> None:
        decision["details"]["pages"][0]["artifacts"] = [name.format(outside=outside)]

    edit_log(tmp_path, point_elsewhere)
    html = detail(client, request_id)
    assert "TOP-SECRET" not in html
    assert "Markdown: not available" in html


@pytest.mark.parametrize(
    "details",
    [
        {"pages": 5},
        {"pages": [1, "x", None]},
        {"pages": [{"features": "x", "removed_lines": 3, "artifacts": 7}]},
        {"pages": [{"artifacts": [None, 4]}], "ignored_forced_pages": 9},
    ],
)
def test_viewer_survives_a_damaged_log(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, details: dict
) -> None:
    request_id = viewed(client, GOOD)
    edit_log(tmp_path, lambda decision: decision.update(details=details))
    detail(client, request_id)


def test_viewer_shortens_long_page_text(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    request_id = viewed(client, GOOD)
    saved = tmp_path / "debug" / request_id / "optimized" / "m0.b0" / "page-001.md"
    saved.write_text("a" * routes.PAGE_TEXT_LIMIT + "PAST-THE-LIMIT", encoding="utf-8")
    html = detail(client, request_id)
    assert "shortened by the viewer" in html and "PAST-THE-LIMIT" not in html


def test_viewer_says_when_tables_were_not_searched(
    client: TestClient, fake: respx.MockRouter
) -> None:
    html = detail(client, viewed(client, line_grid(71)))
    assert "tables_total: not checked" in html
    assert "too many lines to check for tables" in html
