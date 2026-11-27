"""Looks at each page of a PDF and decides what should be sent for it (spec 7.2).

Step 6 only decides: nothing here changes a request. A PDF comes from a client, so it is not
trusted. Anything that cannot be read raises, and the pipeline then keeps the original.

JS analogy: a pure function that takes a file and returns a typed report, like a linter.
"""

import io
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Literal

import pdfplumber
from markitdown import MarkItDown, StreamInfo
from pdfplumber.page import Page
from pdfplumber.utils.clustering import cluster_list
from pypdf import PdfReader, PdfWriter

from llm_interceptor_proxy.policy import MAX_PAGE, ComplexStrategy, PdfMode, PdfRules

PageClass = Literal["FORCED_IMAGE", "BLANK", "SCANNED", "COMPLEX", "TEXT_WITH_FIGURES", "TEXT"]

# Fixed numbers from the spec that `optimizer.toml` does not expose.
_SCANNED_MAX_ALNUM = 20
_MIN_OBJECTS_FOR_CONTENT = 5
_MIN_FIGURE_SIDE = 20  # in points: 72 points are one inch
_MIN_WORDS_FOR_COLUMNS = 40
# The distance within which table finding treats two lines as one (pdfplumber's default).
_SNAP_POINTS = 3

# What Markdown can put in front of a line: headings, list items, quotes, table rows.
_MARKDOWN_PREFIX = "#*->| "


@dataclass
class PageFeatures:
    alnum: int
    coverage: float
    tables_total: int | None  # None: the table search was skipped
    tables_valid: int | None
    image_count: int
    figures: int
    image_area_ratio: float
    vector_objects: int
    two_column: bool


@dataclass
class _Page:
    """What was read from one page, before it is classified."""

    features: PageFeatures
    markdown: str
    skipped_search: str | None  # why tables were not searched for
    header_lines: list[str] = field(default_factory=list)  # normalized, one per line found
    footer_lines: list[str] = field(default_factory=list)


@dataclass
class PageDecision:
    page: int  # counted from 1
    page_class: PageClass
    output: str  # what Step 7 will send for this page
    reason: str
    features: PageFeatures
    removed_lines: list[str]
    markdown: str  # with repeated header and footer lines already removed


@dataclass
class PdfAnalysis:
    page_count: int | None  # None: the document could not be opened far enough to count
    skip_reason: str | None  # set when the whole document is left alone without analysis
    pages: list[PageDecision] = field(default_factory=list)
    ignored_forced_pages: list[int] = field(default_factory=list)


def _alnum(text: str) -> int:
    return sum(character.isalnum() for character in text)


# --- per-page features (7.2.2) ------------------------------------------------------------


def _zones(item: dict[str, Any], page: Page, zone: float) -> tuple[bool, bool]:
    """Is this word or line in the header zone, and is it in the footer zone?"""
    offset = page.bbox[1]  # a page does not have to start at height 0
    in_header = item["top"] - offset < zone * page.height
    in_footer = item["bottom"] - offset > (1 - zone) * page.height
    return in_header, in_footer


def is_two_column(page: Page, zone: float) -> bool:
    """Is there a nearly empty vertical strip near the middle, with text on both sides (7.2.3)?"""
    words = [word for word in page.extract_words() if not any(_zones(word, page, zone))]
    if len(words) < _MIN_WORDS_FOR_COLUMNS:
        return False
    left_edge = page.bbox[0]
    bin_width = page.width / 100
    for index in range(35, 66):
        start = left_edge + index * bin_width
        end = start + bin_width
        overlap = sum(word["x0"] < end and word["x1"] > start for word in words)
        if overlap > max(1, 0.02 * len(words)):
            continue
        left = sum(word["x1"] <= start for word in words)
        right = sum(word["x0"] >= end for word in words)
        if left >= 0.3 * len(words) and right >= 0.3 * len(words):
            return True
    return False


def _line_grid(page: Page) -> tuple[int, int]:
    """How many distinct horizontal and vertical line positions the page has."""
    edges = page.edges
    across = [edge["top"] for edge in edges if edge["orientation"] == "h"]
    down = [edge["x0"] for edge in edges if edge["orientation"] == "v"]
    return (
        len(cluster_list(across, tolerance=_SNAP_POINTS)),
        len(cluster_list(down, tolerance=_SNAP_POINTS)),
    )


def _is_valid_table(rows: list[list[str | None]], rules: PdfRules) -> bool:
    columns = max((len(row) for row in rows), default=0)
    if len(rows) < 2 or columns < 2:
        return False
    cells = [cell for row in rows for cell in row]
    none_ratio = sum(cell is None for cell in cells) / len(cells)
    empty_ratio = sum(cell is None or not cell.strip() for cell in cells) / len(cells)
    return none_ratio <= rules.table_max_none_ratio and empty_ratio <= rules.table_max_empty_ratio


def _is_inside(item: dict[str, Any], box: tuple[float, float, float, float]) -> bool:
    x0, top, x1, bottom = box
    return item["x0"] >= x0 and item["x1"] <= x1 and item["top"] >= top and item["bottom"] <= bottom


def _image_sizes(page: Page) -> list[tuple[float, float]]:
    """Width and height of the part of each picture that is on the page."""
    left, top, right, bottom = page.bbox
    return [
        (
            max(0.0, min(image["x1"], right) - max(image["x0"], left)),
            max(0.0, min(image["bottom"], bottom) - max(image["top"], top)),
        )
        for image in page.images
    ]


@cache  # built once, on the first PDF: loading it takes a while
def _converter() -> MarkItDown:
    return MarkItDown(enable_plugins=False)


def _page_markdown(reader: PdfReader, index: int) -> str:
    writer = PdfWriter()
    writer.add_page(reader.pages[index])
    single_page = io.BytesIO()
    writer.write(single_page)
    single_page.seek(0)
    info = StreamInfo(extension=".pdf", mimetype="application/pdf")
    return _converter().convert_stream(single_page, stream_info=info).markdown


def _read_page(page: Page, markdown: str, rules: PdfRules) -> _Page:
    area = page.width * page.height
    alnum = _alnum(page.extract_text() or "")

    # Table finding compares every line with every other, so a tiny file full of crossing
    # lines can keep it busy for minutes. A thread cannot be stopped, so check first.
    across, down = _line_grid(page)
    skipped_search = None
    tables = []
    valid: int | None = None
    if across * down > rules.table_search_max_grid:
        skipped_search = (
            f"too many lines to check for tables ({across} horizontal x {down} vertical "
            f"positions > {rules.table_search_max_grid})"
        )
    else:
        tables = page.find_tables()
        valid = sum(
            not rules.table_validation or _is_valid_table(table.extract(), rules)
            for table in tables
        )

    vector_objects = sum(
        not any(_is_inside(item, table.bbox) for table in tables)
        for item in [*page.curves, *page.rects, *page.lines]
    )
    sizes = _image_sizes(page)
    figures = sum(
        width * height / area >= rules.figure_min_area_ratio
        and width >= _MIN_FIGURE_SIDE
        and height >= _MIN_FIGURE_SIDE
        for width, height in sizes
    )
    markdown_alnum = _alnum(markdown)
    features = PageFeatures(
        alnum=alnum,
        coverage=min(1.0, markdown_alnum / alnum) if alnum else 1.0,
        tables_total=None if skipped_search else len(tables),
        tables_valid=valid,
        image_count=len(sizes),
        figures=figures,
        image_area_ratio=sum(width * height for width, height in sizes) / area,
        vector_objects=vector_objects,
        two_column=rules.two_column_detection and is_two_column(page, rules.header_footer_zone),
    )

    found = _Page(features=features, markdown=markdown, skipped_search=skipped_search)
    for line in page.extract_text_lines():
        in_header, in_footer = _zones(line, page, rules.header_footer_zone)
        if in_header:
            found.header_lines.append(normalize_line(line["text"]))
        elif in_footer:
            found.footer_lines.append(normalize_line(line["text"]))
    return found


# --- repeated headers and footers (7.2.4) -------------------------------------------------


def normalize_line(text: str) -> str:
    """Make "Page 9 of 12" and "Page 10 of 12" equal: each whole number becomes one "#"."""
    return re.sub(r"\d+", "#", " ".join(text.split()))


def _repeated_lines(pages: list[_Page], min_ratio: float) -> set[str]:
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update(set(page.header_lines + page.footer_lines))  # once per page
    return {
        line for line, found_on in counts.items() if line and found_on >= min_ratio * len(pages)
    }


def _remove_repeated(page: _Page, repeated: set[str]) -> tuple[str, list[str]]:
    """Remove this page's own header and footer lines from its Markdown.

    A body line can look exactly like a footer (a lone number, say). So a line is removed only
    as many times as this page really has it in a zone, starting from that end of the page.
    """
    lines = page.markdown.splitlines()
    removed: set[int] = set()  # positions in `lines`
    top_down = range(len(lines))
    for zone_lines, order in (
        (page.header_lines, top_down),
        (page.footer_lines, reversed(top_down)),
    ):
        allowed = Counter(line for line in zone_lines if line in repeated)
        for position in order:
            key = normalize_line(lines[position].lstrip(_MARKDOWN_PREFIX))
            if position not in removed and allowed[key] > 0:
                allowed[key] -= 1
                removed.add(position)
    kept = [line for position, line in enumerate(lines) if position not in removed]
    return "\n".join(kept).strip(), [lines[position] for position in sorted(removed)]


# --- classification (7.2.5) and planned output (7.2.6) ------------------------------------


def _complex_reasons(page: _Page, rules: PdfRules) -> list[str]:
    """Every condition that makes this page too complex to send as text alone."""
    features = page.features
    reasons = []
    if features.two_column:
        reasons.append("two-column layout")
    if page.skipped_search:
        reasons.append(page.skipped_search)
    elif features.tables_total is not None and features.tables_valid is not None:
        invalid = features.tables_total - features.tables_valid
        if invalid:
            reasons.append(f"{invalid} of {features.tables_total} table(s) invalid")
    if features.vector_objects >= rules.vector_object_threshold:
        reasons.append(
            f"{features.vector_objects} vector objects (>= {rules.vector_object_threshold})"
        )
    if features.figures > rules.max_figures_per_page:
        reasons.append(f"{features.figures} figures (> {rules.max_figures_per_page})")
    if features.coverage < rules.min_text_coverage:
        reasons.append(
            f"Markdown keeps only {features.coverage:.0%} of the text "
            f"(< {rules.min_text_coverage:.0%})"
        )
    return reasons


def _classify(number: int, page: _Page, rules: PdfRules) -> tuple[PageClass, str]:
    """The first rule that matches wins, so the order here matters."""
    features = page.features
    drawn = features.vector_objects
    if number in rules.force_image_pages:
        return "FORCED_IMAGE", f"page {number} is in the forced image pages"
    if (
        features.alnum < rules.blank_max_alnum
        and features.image_count == 0
        and drawn < _MIN_OBJECTS_FOR_CONTENT
    ):
        return "BLANK", (
            f"{features.alnum} letters or digits (< {rules.blank_max_alnum}), no images, "
            f"{drawn} vector objects (< {_MIN_OBJECTS_FOR_CONTENT})"
        )
    if features.alnum < _SCANNED_MAX_ALNUM and (
        features.image_count >= 1 or drawn >= _MIN_OBJECTS_FOR_CONTENT
    ):
        return "SCANNED", (
            f"{features.alnum} letters or digits (< {_SCANNED_MAX_ALNUM}) with "
            f"{features.image_count} image(s) and {drawn} vector objects"
        )
    reasons = _complex_reasons(page, rules)
    if reasons:
        return "COMPLEX", "; ".join(reasons)
    if features.figures >= 1:
        return "TEXT_WITH_FIGURES", f"{features.figures} figure(s) and no complex condition"
    return "TEXT", "no figures and no complex condition"


def _planned_output(
    page_class: PageClass, number: int, mode: PdfMode, strategy: ComplexStrategy
) -> str:
    if page_class == "BLANK":
        return "dropped"
    if page_class == "TEXT":
        return "markdown"
    if mode == "text-only":
        if page_class == "SCANNED":
            return f"[Page {number}: no text layer; omitted in text-only mode]"
        if page_class == "TEXT_WITH_FIGURES":
            return "markdown + [Figure omitted] per figure"
        return "markdown"
    if page_class == "TEXT_WITH_FIGURES":
        return "markdown + one cropped image per figure"
    if page_class == "COMPLEX" and strategy == "image+text":
        return "page image + markdown"
    return "page image"


# --- the whole document -------------------------------------------------------------------


def analyze_pdf(
    data: bytes, rules: PdfRules, mode: PdfMode, strategy: ComplexStrategy
) -> PdfAnalysis:
    """Decide what to send for every page. Raises if the file cannot be read.

    `mode` is "hybrid" or "text-only": for "passthrough" the pipeline does not call this.
    """
    reader = PdfReader(io.BytesIO(data))
    # Checked before pdfplumber, which can open a PDF whose password is empty.
    if reader.is_encrypted:
        return PdfAnalysis(page_count=None, skip_reason="encrypted PDF")
    count = len(reader.pages)
    if count > MAX_PAGE:
        return PdfAnalysis(page_count=count, skip_reason="too many pages")
    if count == 0:
        return PdfAnalysis(page_count=0, skip_reason="PDF has no pages")

    read = []
    with pdfplumber.open(io.BytesIO(data)) as document:  # `with` closes it, even on errors
        if len(document.pages) != count:
            raise ValueError(
                f"PDF libraries disagree on the page count: {count} and {len(document.pages)}"
            )
        for index, page in enumerate(document.pages):
            read.append(_read_page(page, _page_markdown(reader, index), rules))
            page.close()  # frees the page's parsed objects, so memory does not pile up

    repeated = _repeated_lines(read, rules.header_footer_min_page_ratio) if count >= 3 else set()
    analysis = PdfAnalysis(
        page_count=count,
        skip_reason=None,
        ignored_forced_pages=[number for number in rules.force_image_pages if number > count],
    )
    for number, page in enumerate(read, start=1):
        page_class, reason = _classify(number, page, rules)
        if page_class == "FORCED_IMAGE" and mode == "text-only":
            reason += "; forcing is ignored in text-only mode"
        markdown, removed = _remove_repeated(page, repeated)
        analysis.pages.append(
            PageDecision(
                page=number,
                page_class=page_class,
                output=_planned_output(page_class, number, mode, strategy),
                reason=reason,
                features=page.features,
                removed_lines=removed,
                markdown=markdown,
            )
        )
    return analysis
