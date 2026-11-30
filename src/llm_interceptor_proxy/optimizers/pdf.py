"""Decides what to send for each page of a PDF, then builds it (spec 7.2).

Nothing here touches a request: the pipeline decides whether the result replaces the PDF. A
PDF comes from a client, so it is not trusted. Anything that cannot be read or drawn raises,
and the pipeline then keeps the original.

JS analogy: pure functions that take a file and return a typed report, then the new content.
"""

import io
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cache
from itertools import pairwise
from typing import Any, Literal

import pdfplumber
from markitdown import MarkItDown, StreamInfo
from pdfplumber.page import Page
from pdfplumber.utils.clustering import cluster_list, cluster_objects
from PIL import Image
from pypdf import PdfReader, PdfWriter

from llm_interceptor_proxy.optimizers.image import ImageResult, optimize_image
from llm_interceptor_proxy.policy import (
    MAX_PAGE,
    ComplexStrategy,
    ImageConfig,
    PdfMode,
    PdfRules,
)
from llm_interceptor_proxy.providers.base import ImagePart, Part, TextPart
from llm_interceptor_proxy.tokens import Tier

PageClass = Literal["FORCED_IMAGE", "BLANK", "SCANNED", "COMPLEX", "TEXT_WITH_FIGURES", "TEXT"]

# Fixed numbers from the spec that `optimizer.toml` does not expose.
_SCANNED_MAX_ALNUM = 20
_MIN_OBJECTS_FOR_CONTENT = 5
_MIN_FIGURE_SIDE = 20  # in points: 72 points are one inch
_MIN_WORDS_FOR_COLUMNS = 40
# For the row-order check. Words whose tops are this close, in points, are on one visual row.
_SAME_ROW_POINTS = 3
# A space wider than this many times the text's height separates two pieces of a row.
_PIECE_GAP_HEIGHTS = 1
_MAX_PAGES_IN_REASON = 5
# The distance within which table finding treats two lines as one (pdfplumber's default).
_SNAP_POINTS = 3

# What Markdown can put in front of a line: headings, list items, quotes, table rows.
_MARKDOWN_PREFIX = "#*->| "

# Page pictures: the API fits PDF page images within these standard-tier limits (spec 7.2.6).
_PAGE_PICTURE_EDGE = 1568
_PAGE_PICTURE_TOKENS = 1568
# Cutting out a figure first draws the whole page. This caps that drawing's longest side, so
# a huge page cannot ask for gigabytes of memory.
_MAX_RENDER_EDGE = 4000
# PDFium, which draws the pages, must not be used by two threads at once.
_RENDER_LOCK = threading.Lock()

# Annotations that show no text of their own on the page. Any other kind (form field, note,
# stamp ...) can show text that is missing from the extracted Markdown.
_HARMLESS_ANNOTATIONS = ("/Link", "/Popup")

# Used by the no-gain guard (7.2.8): rough costs, not real counts.
_CHARS_PER_TOKEN = 4
_API_PAGE_IMAGE_TOKENS = 1568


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
    # Rows the page text splits apart. None: not checked, because the check is off or this
    # page's text is not sent.
    split_rows: int | None = None


@dataclass
class _Page:
    """What was read from one page, before it is classified."""

    features: PageFeatures
    markdown: str
    skipped_search: str | None  # why tables were not searched for
    header_lines: list[str] = field(default_factory=list)  # normalized, one per line found
    footer_lines: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)  # see visual_rows


@dataclass
class PageDecision:
    page: int  # counted from 1
    page_class: PageClass
    output: str  # what is built for this page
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
    # Set when the pages were analyzed, but the original must be sent all the same.
    keep_reason: str | None = None


def _alnum(text: str) -> int:
    return sum(character.isalnum() for character in text)


# --- per-page features (7.2.2) ------------------------------------------------------------


def _zones(item: dict[str, Any], page: Page, zone: float) -> tuple[bool, bool]:
    """Is this word or line in the header zone, and is it in the footer zone?"""
    offset = page.bbox[1]  # a page does not have to start at height 0
    in_header = item["top"] - offset < zone * page.height
    in_footer = item["bottom"] - offset > (1 - zone) * page.height
    return in_header, in_footer


def is_two_column(page: Page, words: list[dict[str, Any]], zone: float) -> bool:
    """Is there a nearly empty vertical strip near the middle, with text on both sides (7.2.3)?"""
    words = [word for word in words if not any(_zones(word, page, zone))]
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


# --- the row-order check ------------------------------------------------------------------
# Not in the spec. The text extractor can write one column of a table in full and then the
# next, which separates every label from its value. The coverage check cannot see this,
# because no letter is missing. So the rows as drawn are compared with the page text.


def visual_rows(page: Page, words: list[dict[str, Any]], zone: float) -> list[list[str]]:
    """The rows a reader sees outside the header and footer areas, each cut into the pieces
    that wide spaces separate."""
    words = [word for word in words if not any(_zones(word, page, zone))]
    rows = []
    for row in cluster_objects(words, "top", _SAME_ROW_POINTS):
        row = sorted(row, key=lambda word: word["x0"])
        pieces = [[row[0]["text"]]]
        for before, word in pairwise(row):
            if word["x0"] - before["x1"] > _PIECE_GAP_HEIGHTS * (word["bottom"] - word["top"]):
                pieces.append([])
            pieces[-1].append(word["text"])
        rows.append([" ".join(piece) for piece in pieces])
    return rows


def _letters_and_digits(text: str) -> str:
    """So that spacing, capitals and Markdown marks make no difference."""
    return "".join(character for character in text.casefold() if character.isalnum())


def count_split_rows(rows: list[list[str]], markdown: str) -> int:
    """How many rows have two neighbouring pieces that the page text does not keep together.

    Two pieces are together if one line holds both, in order. They are also together if a
    line ENDS with the first and the whole next line is the second, as with a date and the
    heading beside it. Anything looser would accept a value next to the wrong label.
    This is a warning sign only: it cannot prove that the text reads correctly.
    """
    lines = [key for line in markdown.splitlines() if (key := _letters_and_digits(line))]
    lines_before: defaultdict[str, list[str]] = defaultdict(list)  # by the line that follows
    for earlier, later in pairwise(lines):
        lines_before[later].append(earlier)

    def together(first: str, second: str) -> bool:
        if any(line.endswith(first) for line in lines_before.get(second, [])):
            return True
        for line in lines:
            at = line.find(first)
            if at >= 0 and line.find(second, at + len(first)) >= 0:
                return True
        return False

    split = 0
    for row in rows:
        keys = [key for piece in row if (key := _letters_and_digits(piece))]
        split += not all(together(first, second) for first, second in pairwise(keys))
    return split


def _split_rows_reason(numbers: list[int]) -> str:
    shown = ", ".join(map(str, numbers[:_MAX_PAGES_IN_REASON]))
    more = len(numbers) - _MAX_PAGES_IN_REASON
    if more > 0:
        shown += f" and {more} more"
    return f"extracted text splits rows apart on page(s) {shown}, so the original is kept"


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


Box = tuple[float, float, float, float]  # left, top, right, bottom


def _image_boxes(page: Page) -> list[Box]:
    """The part of each picture that is on the page."""
    left, top, right, bottom = page.bbox
    boxes = []
    for image in page.images:
        x0, y0 = max(image["x0"], left), max(image["top"], top)
        x1, y1 = min(image["x1"], right), min(image["bottom"], bottom)
        boxes.append((x0, y0, max(x0, x1), max(y0, y1)))
    return boxes


def _figure_boxes(page: Page, rules: PdfRules) -> list[Box]:
    """The pictures big enough to be worth keeping, from top to bottom, then left to right."""
    area = page.width * page.height
    figures = [
        (x0, top, x1, bottom)
        for x0, top, x1, bottom in _image_boxes(page)
        if (x1 - x0) * (bottom - top) / area >= rules.figure_min_area_ratio
        and x1 - x0 >= _MIN_FIGURE_SIDE
        and bottom - top >= _MIN_FIGURE_SIDE
    ]
    return sorted(figures, key=lambda box: (box[1], box[0]))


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
    boxes = _image_boxes(page)
    words = page.extract_words()  # used by both the column check and the row-order check
    markdown_alnum = _alnum(markdown)
    features = PageFeatures(
        alnum=alnum,
        coverage=min(1.0, markdown_alnum / alnum) if alnum else 1.0,
        tables_total=None if skipped_search else len(tables),
        tables_valid=valid,
        image_count=len(boxes),
        figures=len(_figure_boxes(page, rules)),
        image_area_ratio=sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes) / area,
        vector_objects=vector_objects,
        two_column=rules.two_column_detection
        and is_two_column(page, words, rules.header_footer_zone),
    )

    found = _Page(features=features, markdown=markdown, skipped_search=skipped_search)
    if rules.row_order_check:
        found.rows = visual_rows(page, words, rules.header_footer_zone)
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


@dataclass(frozen=True)
class _Plan:
    """What one page turns into. The label and the built content both come from this."""

    output: str  # the label shown in the log and the debug viewer
    markdown: bool = False
    picture: Literal["page", "figures"] | None = None
    placeholder: str | None = None  # text that stands in for the whole page
    mark_omitted_figures: bool = False
    dropped: bool = False


def _plan(page_class: PageClass, number: int, mode: PdfMode, strategy: ComplexStrategy) -> _Plan:
    if page_class == "BLANK":
        return _Plan("dropped", dropped=True)
    if page_class == "TEXT":
        return _Plan("markdown", markdown=True)
    if mode == "text-only":
        if page_class == "SCANNED":
            placeholder = f"[Page {number}: no text layer; omitted in text-only mode]"
            return _Plan(placeholder, placeholder=placeholder)
        if page_class == "TEXT_WITH_FIGURES":
            return _Plan(
                "markdown + [Figure omitted] per figure", markdown=True, mark_omitted_figures=True
            )
        return _Plan("markdown", markdown=True)
    if page_class == "TEXT_WITH_FIGURES":
        return _Plan("markdown + one cropped image per figure", markdown=True, picture="figures")
    if page_class == "COMPLEX" and strategy == "image+text":
        return _Plan("page image + markdown", markdown=True, picture="page")
    return _Plan("page image", picture="page")


def _planned_output(
    page_class: PageClass, number: int, mode: PdfMode, strategy: ComplexStrategy
) -> str:
    return _plan(page_class, number, mode, strategy).output


def count_new_images(analysis: PdfAnalysis, mode: PdfMode, strategy: ComplexStrategy) -> int:
    """How many images the replacement would hold. Known before anything is drawn."""
    total = 0
    for page in analysis.pages:
        picture = _plan(page.page_class, page.page, mode, strategy).picture
        if picture == "page":
            total += 1
        elif picture == "figures":
            total += page.features.figures
    return total


# --- the whole document -------------------------------------------------------------------


def _annotated_page(reader: PdfReader) -> tuple[int, str] | None:
    """The first page with an annotation that can show text, and the annotation's kind."""
    for number, page in enumerate(reader.pages, start=1):
        annotations = page.get("/Annots")
        if annotations is None:
            continue
        # get_object() follows a reference to the object it points at. A damaged list raises,
        # and then the original PDF is kept.
        for item in annotations.get_object() or []:
            annotation = item.get_object()
            if annotation is None:
                continue
            kind = str(annotation.get("/Subtype"))
            if kind not in _HARMLESS_ANNOTATIONS:
                return number, kind
    return None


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
    found = _annotated_page(reader)
    if found:
        return PdfAnalysis(
            page_count=count,
            skip_reason=(
                f"page {found[0]} has a {found[1][:40]} annotation (such as a form field or "
                "note) whose text cannot be extracted"
            ),
        )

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
        # Only text that would be sent is checked, after the repeated lines are gone.
        if rules.row_order_check and _plan(page_class, number, mode, strategy).markdown:
            page.features.split_rows = count_split_rows(page.rows, markdown)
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
    split = [decision.page for decision in analysis.pages if decision.features.split_rows]
    if split:
        analysis.keep_reason = _split_rows_reason(split)
    return analysis


# --- building the output (7.2.6 - 7.2.8) --------------------------------------------------


@dataclass
class PdfPicture:
    page: int
    filename: str  # "page-003.jpg" or "page-002-fig-1.jpg"
    image: ImageResult


@dataclass
class PdfOutput:
    parts: list[Part]  # what would take the PDF's place, in order
    pictures: list[PdfPicture]
    pages_kept: int
    bytes_after: int  # text and image bytes, before base64
    estimate_before: int
    estimate_after: int

    @property
    def has_gain(self) -> bool:
        return self.estimate_after < self.estimate_before


def _draw(page: Page, resolution: float) -> Image.Image:
    with _RENDER_LOCK:  # one drawing at a time, across all requests
        return page.to_image(resolution=resolution).original


def _page_pictures(
    page: Page, plan: _Plan, rules: PdfRules, params: ImageConfig, tier: Tier
) -> list[ImageResult]:
    if plan.picture == "page":
        # The resolution (dots per inch) that makes the longest side come out at 1568 px.
        resolution = _PAGE_PICTURE_EDGE / (max(page.width, page.height) / 72)
        page_params = ImageConfig(
            max_long_edge=_PAGE_PICTURE_EDGE,
            max_tokens=_PAGE_PICTURE_TOKENS,
            jpeg_quality=params.jpeg_quality,
            crop_borders=False,
        )
        return [optimize_image(_draw(page, resolution), None, page_params, tier)]
    if plan.picture == "figures":
        resolution = min(
            rules.figure_render_dpi, _MAX_RENDER_EDGE * 72 / max(page.width, page.height)
        )
        return [
            optimize_image(_draw(page.crop(box), resolution), None, params, tier)
            for box in _figure_boxes(page, rules)
        ]
    return []


def _page_text(number: int, page: PageDecision, plan: _Plan) -> str:
    if plan.picture == "page" and not plan.markdown:
        return f"--- Page {number} (image) ---"
    body = [plan.placeholder or ""]
    if plan.markdown:
        body = [page.markdown]
        if plan.mark_omitted_figures:
            body += ["[Figure omitted]"] * page.features.figures
    return "\n".join([f"--- Page {number} ---", *[line for line in body if line]])


def build_output(
    data: bytes,
    analysis: PdfAnalysis,
    rules: PdfRules,
    mode: PdfMode,
    strategy: ComplexStrategy,
    image_params: ImageConfig,
    tier: Tier,
    title: str,
    context: str | None,
) -> PdfOutput:
    """Draw the pictures and put the parts in page order. Raises if any page cannot be drawn:
    a document with a page missing must never be sent."""
    opening = f'<document title="{title}" pages="{analysis.page_count}" mode="{mode}">'
    parts: list[Part] = [TextPart(f"{opening}\n{context}" if context else opening)]
    pictures: list[PdfPicture] = []
    pages_kept = 0
    with pdfplumber.open(io.BytesIO(data)) as document:
        for decision, page in zip(analysis.pages, document.pages, strict=True):
            plan = _plan(decision.page_class, decision.page, mode, strategy)
            if plan.dropped:
                continue
            pages_kept += 1
            parts.append(TextPart(_page_text(decision.page, decision, plan)))
            made = _page_pictures(page, plan, rules, image_params, tier)
            for index, image in enumerate(made, start=1):
                extension = "png" if image.media_type == "image/png" else "jpg"
                figure = f"-fig-{index}" if plan.picture == "figures" else ""
                filename = f"page-{decision.page:03}{figure}.{extension}"
                pictures.append(PdfPicture(decision.page, filename, image))
                parts.append(ImagePart(image.data, image.media_type))
            page.close()
    parts.append(TextPart("</document>"))

    text = [part.text for part in parts if isinstance(part, TextPart)]
    # Before: roughly what the API charges for the PDF, text plus one picture for every page.
    before = sum(
        p.features.alnum / _CHARS_PER_TOKEN + _API_PAGE_IMAGE_TOKENS for p in analysis.pages
    )
    after = sum(map(len, text)) / _CHARS_PER_TOKEN + sum(p.image.est_tokens for p in pictures)
    return PdfOutput(
        parts=parts,
        pictures=pictures,
        pages_kept=pages_kept,
        bytes_after=sum(len(t.encode("utf-8", errors="replace")) for t in text)
        + sum(p.image.bytes_len for p in pictures),
        estimate_before=round(before),
        estimate_after=round(after),
    )
