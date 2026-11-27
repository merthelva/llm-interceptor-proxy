"""Tests for what a PDF is replaced with, when it is left alone, and where the blocks end up.

Several tests check that content survives: dropping part of a document also "saves" tokens.

JS analogy: integration tests that compare the exact request body a mocked API received.
"""

# F811: pytest passes the imported `fake` fixture in by argument name, which the linter
# reads as defining the name twice.
# ruff: noqa: F811

import base64
import io
import json
from pathlib import Path

import pdfplumber.display
import pytest
import respx
from fastapi.testclient import TestClient
from pdfplumber.page import Page
from PIL import Image
from pypdf import PdfWriter
from pypdf.annotations import FreeText, Link, Popup
from pypdf.generic import NameObject, NumberObject, RectangleObject
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from test_pdf_analysis import (  # noqa: F401
    HEIGHT,
    SENTENCE,
    WIDTH,
    build,
    document,
    edit_log,
    fixtures_dir,
    line_grid,
    pictures,
    post,
    request_with,
    text,
)
from test_pipeline import COUNT_ONLY, counted, fake, records  # noqa: F401

from llm_interceptor_proxy import pipeline
from llm_interceptor_proxy.optimizers import pdf
from llm_interceptor_proxy.policy import PdfRules
from llm_interceptor_proxy.providers import anthropic
from llm_interceptor_proxy.providers.anthropic import AnthropicAdapter
from llm_interceptor_proxy.tokens import image_tokens

QUESTION = {"type": "text", "text": "Summarize"}


def forwarded(fake: respx.MockRouter) -> list[dict]:
    """The content of the user message that the API received."""
    return json.loads(fake["messages"].calls.last.request.content)["messages"][0]["content"]


def sent(client: TestClient, fake: respx.MockRouter, *blocks: dict, **headers: str) -> list[dict]:
    post(client, request_with(*blocks), **headers)
    return forwarded(fake)


def decisions(root: Path) -> list[dict]:
    return records(root)[-1]["decisions"]


def all_text(content: list[dict]) -> str:
    return "\n".join(block["text"] for block in content if block["type"] == "text")


def opened(block: dict) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(block["source"]["data"]))).convert("RGB")


def images(content: list[dict]) -> list[Image.Image]:
    return [opened(block) for block in content if block["type"] == "image"]


def fixture(folder: Path, name: str, **extra) -> dict:
    return document((folder / name).read_bytes(), **extra)


# --- the spec's fixtures -------------------------------------------------------------------


def test_text_only_pdf_becomes_one_text_block(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path
) -> None:
    content = sent(client, fake, fixture(fixtures_dir, "text_only.pdf"))
    assert [block["type"] for block in content] == ["text", "text"]  # the PDF, the question
    body = content[0]["text"]
    assert body.startswith('<document title="document.pdf" pages="12" mode="hybrid">\n\n')
    assert body.endswith("\n\n</document>")
    assert "BLUE HERON" in body
    assert "ACME Corp" not in body and " of 12" not in body
    positions = [body.index(f"--- Page {n} ---\n") for n in range(1, 13)]
    assert positions == sorted(positions)
    [decision] = decisions(tmp_path)
    assert (decision["action"], decision["reason"]) == ("optimized", "hybrid: 12 of 12 pages kept")
    assert decision["after"]["est_tokens"] < decision["before"]["est_tokens"] / 2


def test_mixed_pdf_keeps_pages_in_order(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path
) -> None:
    content = sent(client, fake, fixture(fixtures_dir, "mixed.pdf", title="Mixed report"))
    assert [block["type"] for block in content] == [
        "text",  # opening, pages 1 and 2
        "image",  # the figure on page 2
        "text",  # pages 3, 4 and 5
        "image",  # page 5 as a picture
        "text",  # closing (page 6 is blank)
        "text",  # the question
    ]
    first, figure, middle, page, last, question = content
    assert first["text"].startswith('<document title="Mixed report" pages="6" mode="hybrid">')
    assert "--- Page 1 ---" in first["text"] and first["text"].count("--- Page 2 ---") == 1
    assert "--- Page 3 ---" in middle["text"]
    assert "Widget B" in middle["text"] and "340" in middle["text"]
    assert "--- Page 5 ---\nMonthly shipment volume" in middle["text"]
    assert (last["text"], question) == ("</document>", QUESTION)
    assert "Page 6" not in all_text(content)

    chart = opened(figure)
    assert chart.width > chart.height  # the chart, not the whole upright page
    pixels = chart.get_flattened_data()  # (red, green, blue) for every dot
    blue = sum(b > 120 and r < 80 for r, _, b in pixels)  # type: ignore[misc]
    assert blue / (chart.width * chart.height) > 0.2  # its bars survived
    whole = opened(page)
    assert max(whole.size) <= 1568 and image_tokens(*whole.size) <= 1568
    assert whole.height > whole.width

    [decision] = decisions(tmp_path)
    assert decision["after"]["pages"] == 5
    artifacts = [p["artifacts"] for p in decision["details"]["pages"]]
    assert artifacts[1] == ["optimized/m0.b0/page-002.md", "optimized/m0.b0/page-002-fig-1.jpg"]
    assert artifacts[4] == ["optimized/m0.b0/page-005.md", "optimized/m0.b0/page-005.jpg"]


def test_text_only_mode_sends_no_images_and_says_what_is_missing(
    client: TestClient, fake: respx.MockRouter, fixtures_dir: Path
) -> None:
    blocks = [fixture(fixtures_dir, name) for name in ("mixed.pdf", "scanned.pdf")]
    content = sent(client, fake, *blocks, **{"X-PDF-Mode": "text-only"})
    assert all(block["type"] == "text" for block in content)
    mixed, scanned = content[0]["text"], content[1]["text"]
    assert mixed.count("[Figure omitted]") == 1
    assert mixed.index("--- Page 2 ---") < mixed.index("[Figure omitted]")
    assert mixed.index("[Figure omitted]") < mixed.index("--- Page 3 ---")
    for number in (1, 2):
        placeholder = f"[Page {number}: no text layer; omitted in text-only mode]"
        assert f"--- Page {number} ---\n{placeholder}" in scanned


def test_one_omitted_marker_per_figure(client: TestClient, fake: respx.MockRouter) -> None:
    data = build(pictures((60, 100, 150, 150), (300, 100, 150, 150)), *[text(SENTENCE * 3)] * 2)
    content = sent(client, fake, document(data), **{"X-PDF-Mode": "text-only"})
    assert content[0]["text"].count("[Figure omitted]") == 2


@pytest.mark.parametrize(
    ("headers", "types", "heading"),
    [
        ({"X-PDF-Complex-Strategy": "image-only"}, ["text", "image", "text"], "(image) ---"),
        ({"X-Optimize-Level": "aggressive"}, ["text", "image", "text"], "(image) ---"),
        (
            {"X-Optimize-Level": "aggressive", "X-PDF-Complex-Strategy": "image+text"},
            None,  # no gain: the PDF itself is sent
            None,
        ),
    ],
    ids=["header", "aggressive", "aggressive with text"],
)
def test_complex_page_strategy(
    client: TestClient, fake: respx.MockRouter, fixtures_dir: Path, headers, types, heading
) -> None:
    block = fixture(fixtures_dir, "complex_table.pdf")
    content = sent(client, fake, block, **headers)
    if types is None:
        assert content == [block, QUESTION]
        return
    assert [item["type"] for item in content[:-1]] == types
    assert f"--- Page 1 {heading}" in content[0]["text"]
    assert "7,412" not in all_text(content)  # the number is only in the picture


@pytest.mark.parametrize("name", ["two_column.pdf", "complex_table.pdf"])
def test_no_estimated_gain_keeps_the_original(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path, name: str
) -> None:
    block = fixture(fixtures_dir, name, cache_control={"type": "ephemeral"})
    assert sent(client, fake, block) == [block, QUESTION]
    [decision] = decisions(tmp_path)
    assert (decision["action"], decision["reason"]) == ("passthrough", "no estimated gain")
    estimate = decision["details"]["estimate"]
    assert estimate["after"] >= estimate["before"] == decision["before"]["est_tokens"]
    assert decision["after"]["est_tokens"] is None  # nothing new was sent
    # The unused pictures are still saved, to be looked at.
    assert any(name.endswith(".jpg") for name in decision["artifacts"])


@pytest.mark.parametrize(("after", "gain"), [(99, True), (100, False), (101, False)])
def test_equal_estimates_are_not_a_gain(after: int, gain: bool) -> None:
    assert pdf.PdfOutput([], [], 1, 0, 100, after).has_gain is gain


def test_the_estimates_follow_the_formula(fixtures_dir: Path) -> None:
    data = (fixtures_dir / "mixed.pdf").read_bytes()
    rules = PdfRules()
    analysis = pdf.analyze_pdf(data, rules, "hybrid", "image+text")
    made = built(data, analysis, rules)
    texts = sum(len(p.text) for p in made.parts if isinstance(p, pdf.TextPart))
    pictures_cost = sum(image_tokens(p.image.width, p.image.height) for p in made.pictures)
    assert made.estimate_before == round(sum(p.features.alnum / 4 + 1568 for p in analysis.pages))
    assert made.estimate_after == round(texts / 4 + pictures_cost)


def built(data: bytes, analysis: pdf.PdfAnalysis, rules: PdfRules) -> pdf.PdfOutput:
    from llm_interceptor_proxy.policy import ImageConfig

    return pdf.build_output(
        data, analysis, rules, "hybrid", "image+text", ImageConfig(), "high", "t", None
    )


# --- the block around the document ---------------------------------------------------------


def test_title_context_and_cache_control(client: TestClient, fake: respx.MockRouter) -> None:
    data = build(*[text(SENTENCE)] * 2)
    cache = {"type": "ephemeral", "ttl": "1h"}
    block = document(data, title="Q3 plan", context="Draft from May.", cache_control=cache)
    content = sent(client, fake, block, **{"X-PDF-Force-Image-Pages": "1"})
    assert content[0]["text"] == (
        '<document title="Q3 plan" pages="2" mode="hybrid">\nDraft from May.'
        "\n\n--- Page 1 (image) ---"
    )
    assert content[2]["text"] == f"--- Page 2 ---\n{SENTENCE}\n\n</document>"
    assert [item.get("cache_control") for item in content] == [None, None, cache, None]


def test_a_document_of_blank_pages_keeps_only_its_frame(
    client: TestClient, fake: respx.MockRouter
) -> None:
    content = sent(client, fake, document(build(lambda c: None, lambda c: None)))
    assert content[0]["text"] == (
        '<document title="document.pdf" pages="2" mode="hybrid">\n\n</document>'
    )


# --- annotations: text a viewer shows that cannot be extracted -----------------------------


def annotated(annotation: str) -> bytes:
    """A page of text (and, for form fields, a filled field)."""

    def draw(canvas: Canvas) -> None:
        canvas.drawString(72, 700, SENTENCE)
        if annotation == "form field":
            canvas.acroForm.textfield(name="amount", value="EUR-99317", x=200, y=600, width=200)

    data = build(draw, *[text(SENTENCE)] * 2)
    if annotation == "form field":
        return data
    writer = PdfWriter(clone_from=io.BytesIO(data))
    rect = (60, 600, 300, 640)
    note = FreeText(text="PRICE-44120", rect=rect)
    if annotation == "note":
        writer.add_annotation(page_number=2, annotation=note)  # only on the last page
    elif annotation == "link":
        writer.add_annotation(0, Link(rect=rect, url="https://example.com"))
    else:
        added = writer.add_annotation(0, Link(rect=rect, url="https://example.com"))
        popup = Popup(rect=rect)
        popup[NameObject("/Parent")] = added.indirect_reference
        writer.add_annotation(0, popup)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.mark.parametrize(
    ("kind", "page", "subtype"), [("form field", 1, "/Widget"), ("note", 3, "/FreeText")]
)
@pytest.mark.parametrize("mode", ["hybrid", "text-only"])
def test_pdfs_with_forms_or_notes_are_kept_whole(
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    kind: str,
    page: int,
    subtype: str,
    mode: str,
) -> None:
    block = document(annotated(kind))
    assert sent(client, fake, block, **{"X-PDF-Mode": mode}) == [block, QUESTION]
    [decision] = decisions(tmp_path)
    assert decision["action"] == "passthrough"
    assert decision["reason"] == (
        f"page {page} has a {subtype} annotation (such as a form field or note) whose text "
        "cannot be extracted"
    )


@pytest.mark.parametrize("kind", ["link", "link and popup"])
def test_links_and_popups_do_not_block_optimizing(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, kind: str
) -> None:
    sent(client, fake, document(annotated(kind)))
    assert decisions(tmp_path)[0]["action"] == "optimized"


# --- pictures ------------------------------------------------------------------------------


def red_and_green(canvas: Canvas) -> None:
    canvas.drawString(72, 750, SENTENCE * 2)
    for colour, y in (((0, 160, 0), 150), ((220, 0, 0), 450)):  # green is drawn first
        picture = ImageReader(Image.new("RGB", (60, 40), colour))
        canvas.drawImage(picture, 100, y, width=300, height=200)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_figures_are_the_right_part_of_the_page(
    client: TestClient, fake: respx.MockRouter, rotation: int
) -> None:
    data = build(red_and_green, *[text(SENTENCE * 3)] * 2)
    writer = PdfWriter(clone_from=io.BytesIO(data))
    writer.pages[0].rotate(rotation)
    out = io.BytesIO()
    writer.write(out)
    crops = images(sent(client, fake, document(out.getvalue())))
    assert len(crops) == 2
    found = set()
    for crop in crops:
        red, green, blue = crop.resize((1, 1)).getpixel((0, 0))  # type: ignore[misc]
        assert blue < 40 and max(red, green) > 140 and min(red, green) < 40  # one pure colour
        found.add("red" if red > green else "green")
    assert found == {"red", "green"}
    if rotation == 0:  # top to bottom on the page, not the order they were drawn in
        assert crops[0].getpixel((10, 10))[0] > 200  # type: ignore[index]


def noise_page(canvas: Canvas) -> None:
    canvas.drawString(72, 750, SENTENCE)
    noise = Image.effect_noise((900, 900), 90).convert("RGB")
    canvas.drawImage(ImageReader(noise), 20, 20, width=550, height=700)


@pytest.mark.parametrize(("level", "limit"), [("balanced", 1568), ("aggressive", 1024)])
def test_figure_crops_use_the_level_limits(
    client: TestClient, fake: respx.MockRouter, level: str, limit: int
) -> None:
    data = build(noise_page, *[text(SENTENCE * 3)] * 2)
    [crop] = images(sent(client, fake, document(data), **{"X-Optimize-Level": level}))
    assert image_tokens(*crop.size) <= limit and max(crop.size) <= limit
    assert image_tokens(*crop.size) > limit * 0.8  # and not shrunk more than needed


def test_page_pictures_use_page_limits_and_the_level_quality(
    client: TestClient, fake: respx.MockRouter
) -> None:
    data = build(noise_page, *[text(SENTENCE * 3)] * 2)
    sizes = {}
    for level in ("balanced", "aggressive"):
        headers = {"X-Optimize-Level": level, "X-PDF-Force-Image-Pages": "1"}
        content = sent(client, fake, document(data), **headers)
        [block] = [item for item in content if item["type"] == "image"]
        picture = opened(block)
        assert picture.width / picture.height == pytest.approx(WIDTH / HEIGHT, rel=0.01)
        assert image_tokens(*picture.size) > 1400  # also in aggressive: pages keep 1568
        sizes[level] = (picture.size, len(block["source"]["data"]))
    assert sizes["balanced"][0] == sizes["aggressive"][0]
    assert sizes["aggressive"][1] < sizes["balanced"][1]  # lower JPEG quality


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """The size of every whole page that was drawn: this is what uses the memory."""
    sizes: list[tuple[int, int]] = []
    real = pdfplumber.display.get_page_image

    def spy(*args, **kwargs):
        image = real(*args, **kwargs)
        sizes.append(image.size)
        return image

    monkeypatch.setattr(pdfplumber.display, "get_page_image", spy)
    return sizes


def sized_page(width: float, height: float, user_unit: int | None = None) -> bytes:
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(width, height), invariant=1)
    canvas.drawString(72, height - 72, SENTENCE)
    picture = ImageReader(Image.new("RGB", (40, 40), "navy"))
    canvas.drawImage(picture, 100, 100, width=width / 4, height=height / 4)
    canvas.save()
    if user_unit is None:
        return buffer.getvalue()
    writer = PdfWriter(clone_from=io.BytesIO(buffer.getvalue()))
    writer.pages[0][NameObject("/UserUnit")] = NumberObject(user_unit)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def figures_of(data: bytes) -> pdf.PdfOutput:
    rules = PdfRules()
    analysis = pdf.analyze_pdf(data, rules, "hybrid", "image+text")
    assert [p.page_class for p in analysis.pages] == ["TEXT_WITH_FIGURES"]
    return built(data, analysis, rules)


@pytest.mark.parametrize(
    ("width", "height", "longest"),
    [(WIDTH, HEIGHT, 1755), (3000, 2000, 4001), (14400, 14400, 4001)],
    ids=["A4 at the full 150 dpi", "poster", "largest page"],
)
def test_drawing_a_page_for_a_figure_is_capped(
    drawn: list, width: float, height: float, longest: int
) -> None:
    figures_of(sized_page(width, height))
    [size] = drawn
    assert longest - 3 <= max(size) <= longest


def test_a_scaled_up_page_unit_does_not_get_past_the_cap(drawn: list) -> None:
    figures_of(sized_page(3000, 3000, user_unit=10))
    assert drawn and max(drawn[0]) <= 4001


def test_a_trimmed_page_is_not_drawn_larger_than_the_cap(drawn: list) -> None:
    writer = PdfWriter(clone_from=io.BytesIO(sized_page(14400, 14400)))
    writer.pages[0].cropbox = RectangleObject((0, 0, 7200, 14400))
    out = io.BytesIO()
    writer.write(out)
    figures_of(out.getvalue())
    assert max(drawn[0]) <= 4001


def test_only_one_page_is_drawn_at_a_time(
    client: TestClient, fake: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, fixtures_dir: Path
) -> None:
    locked: list[bool] = []
    real = Page.to_image

    def spy(self, *args, **kwargs):
        locked.append(pdf._RENDER_LOCK.locked())
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Page, "to_image", spy)
    sent(client, fake, fixture(fixtures_dir, "mixed.pdf"))
    assert locked == [True, True]


# --- failures: the original is sent --------------------------------------------------------


@pytest.mark.parametrize("failing_draw", [1, 2])
def test_a_page_that_cannot_be_drawn_keeps_the_whole_pdf(
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixtures_dir: Path,
    failing_draw: int,
) -> None:
    calls: list[int] = []
    real = pdf._draw

    def flaky(page, resolution):
        calls.append(1)
        if len(calls) == failing_draw:
            raise MemoryError("cannot draw")
        return real(page, resolution)

    monkeypatch.setattr(pdf, "_draw", flaky)
    block = fixture(fixtures_dir, "mixed.pdf")
    assert sent(client, fake, block) == [block, QUESTION]
    [decision] = decisions(tmp_path)
    assert (decision["action"], decision["reason"]) == ("error", "MemoryError: cannot draw")
    assert not list((tmp_path / "debug").glob("*/optimized/*/*"))


def test_a_pdf_with_too_many_lines_is_still_handled(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    sent(client, fake, document(line_grid(71)))
    assert decisions(tmp_path)[0]["action"] in ("optimized", "passthrough")


# --- the image limits ----------------------------------------------------------------------


def png(width: int, height: int = 10) -> dict:
    out = io.BytesIO()
    Image.new("L", (width, height)).save(out, "PNG")
    data = base64.b64encode(out.getvalue()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


SMALL = png(10)
URL_IMAGE = {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}


def limit_reason(blocks: list[dict], added: int) -> str | None:
    body = {"messages": [{"role": "user", "content": blocks}]}
    adapter = AnthropicAdapter(None, "key", "https://example.com", "v")  # type: ignore[arg-type]
    return adapter.image_limit_reason(body, added)


@pytest.mark.parametrize(
    ("blocks", "added", "expected"),
    [
        ([SMALL] * 99, 1, None),
        ([SMALL] * 99, 2, "put 101 images"),
        ([], 100, None),
        ([], 101, "put 101 images"),
        ([png(3001)] + [SMALL] * 18, 1, None),  # 20 in total: large images are allowed
        ([png(3001)] + [SMALL] * 19, 1, "has a side over 3000 px"),
        ([png(10, 3001)], 20, "has a side over 3000 px"),
        ([png(3000, 3000)], 20, None),
        ([URL_IMAGE], 20, "cannot be measured"),
        ([URL_IMAGE], 19, None),
        ([URL_IMAGE] * 200, 0, None),  # the PDF adds no images, so it changes nothing
    ],
)
def test_image_limits(blocks: list[dict], added: int, expected: str | None) -> None:
    reason = limit_reason(blocks, added)
    assert reason is None if expected is None else expected in (reason or "")


def test_which_images_are_counted() -> None:
    nested = [
        {"type": "tool_result", "content": [SMALL]},
        {"type": "document", "source": {"type": "content", "content": [SMALL]}},
        {"type": "tool_use", "input": {"type": "image", "content": [SMALL]}},  # not an image
    ]
    body = {
        "messages": [
            {"role": "user", "content": nested},
            {"role": "assistant", "content": [SMALL]},
        ]
    }
    assert len(list(anthropic._image_blocks(body["messages"]))) == 3


def test_too_many_images_keeps_the_pdf_and_draws_nothing(
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixtures_dir: Path,
) -> None:
    drawn_calls: list[int] = []
    monkeypatch.setattr(pdf, "_draw", lambda *args: drawn_calls.append(1))
    block = fixture(fixtures_dir, "scanned.pdf")
    content = sent(client, fake, block, *[SMALL] * 99)
    assert content[0] == block
    assert drawn_calls == []
    decision = decisions(tmp_path)[0]
    assert decision["action"] == "passthrough"
    assert decision["reason"] == (
        "replacing it would put 101 images in the request (limit used: 100)"
    )
    assert len(decision["details"]["pages"]) == 2


def test_a_second_pdf_counts_the_images_of_the_first(
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixtures_dir: Path,
) -> None:
    monkeypatch.setattr(anthropic, "_MAX_IMAGES", 3)  # each scanned.pdf adds 2
    block = fixture(fixtures_dir, "scanned.pdf")
    content = sent(client, fake, block, block)
    assert [d["action"] for d in decisions(tmp_path)] == ["passthrough", "optimized"]
    assert content[0] == block and content[1]["type"] == "text"


def test_limits_are_checked_after_images_are_shrunk(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path
) -> None:
    big = png(4000, 400)  # comes before the PDF, and is shrunk by the image optimizer
    sent(client, fake, big, fixture(fixtures_dir, "scanned.pdf"), *[SMALL] * 19)
    pdf_decision = next(d for d in decisions(tmp_path) if d["kind"] == "pdf")
    assert pdf_decision["action"] == "optimized"


# --- positions, when one block becomes several ---------------------------------------------


def labelled(label: str) -> dict:
    return {"type": "text", "text": label}


def test_every_attachment_lands_in_its_own_place(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path
) -> None:
    photo = png(3000, 2000)
    mixed = fixture(fixtures_dir, "mixed.pdf", title="first")
    scanned = fixture(fixtures_dir, "scanned.pdf", title="second")
    inner = fixture(fixtures_dir, "scanned.pdf", title="inside")
    tool = {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": [inner, labelled("inner-end"), photo],
    }
    content = sent(
        client, fake, labelled("a"), mixed, labelled("b"), photo, scanned, tool, labelled("z")
    )

    def outline(blocks: list[dict]) -> list[str]:
        names = []
        for block in blocks:
            if block["type"] == "image":
                names.append("image")
            elif block["type"] == "tool_result":
                names.append("tool_result")
            elif block["text"].startswith("<document title="):
                names.append("open " + block["text"].split('"')[1])
            else:
                names.append(block["text"] if len(block["text"]) < 20 else "...")
        return names

    two_images = ["image", "...", "image", "</document>"]
    assert outline(content[:-1]) == [
        "a",
        *["open first", "image", "...", "image", "</document>"],
        "b",
        "image",  # the photo
        "open second",
        *two_images,
        "tool_result",
        "z",
    ]
    assert outline(content[-3]["content"]) == ["open inside", *two_images, "inner-end", "image"]
    # Both photos were shrunk, wherever the blocks around them moved to.
    assert opened(content[7]).width < 3000 and opened(content[-3]["content"][-1]).width < 3000
    assert [(d["id"], d["kind"], d["action"]) for d in decisions(tmp_path)] == [
        ("m0.b1", "pdf", "optimized"),
        ("m0.b3", "image", "optimized"),
        ("m0.b4", "pdf", "optimized"),
        ("m0.b5.t0", "pdf", "optimized"),
        ("m0.b5.t2", "image", "optimized"),
    ]


def saved_names(blocks: list[dict]) -> list[dict]:
    found = []
    for block in blocks:
        if block["type"] == "image":
            found.append(block)
        found += saved_names(block["content"]) if block["type"] == "tool_result" else []
    return found


def test_the_saved_request_points_at_the_right_files(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path
) -> None:
    kept = fixture(fixtures_dir, "complex_table.pdf")  # no gain: stays, but will have moved
    url_free = png(50, 60)  # too small to gain: stays too
    content = sent(client, fake, fixture(fixtures_dir, "mixed.pdf"), kept, url_free)
    [folder] = (tmp_path / "debug").iterdir()
    saved = json.loads((folder / "optimized_request.json").read_text(encoding="utf-8"))
    saved_content = saved["messages"][0]["content"]
    assert [b["type"] for b in saved_content] == [b["type"] for b in content]
    checked = 0
    for real, noted in zip(content, saved_content, strict=True):
        if real["type"] in ("image", "document"):
            note = noted["source"]["data"]
            path = note.split("→ ")[1].rstrip(">")
            assert (folder / path).read_bytes() == base64.b64decode(real["source"]["data"])
            checked += 1
    assert checked == 4  # two new pictures, the kept PDF and the kept image


def test_files_are_not_needed_to_replace_a_pdf(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path
) -> None:
    config = client.app.state.config  # type: ignore[attr-defined]
    general = config.general.model_copy(update={"debug_artifacts": False})
    client.app.state.config = config.model_copy(update={"general": general})  # type: ignore[attr-defined]
    content = sent(client, fake, fixture(fixtures_dir, "mixed.pdf"))
    assert [b["type"] for b in content].count("image") == 2
    assert decisions(tmp_path)[0]["artifacts"] == []
    assert not (tmp_path / "debug").exists()


# --- counting and the modes that change nothing --------------------------------------------


def test_before_counts_the_pdf_and_after_counts_the_replacement(
    client: TestClient, fake: respx.MockRouter, fixtures_dir: Path
) -> None:
    def count(request):
        has_pdf = b'"application/pdf"' in request.content
        return counted(1000 if has_pdf else 300)

    fake["count"].mock(side_effect=count)
    body = request_with(fixture(fixtures_dir, "mixed.pdf"))
    result = post(client, body, **COUNT_ONLY).json()
    assert (result["tokens_before"], result["tokens_after"], result["saved_pct"]) == (
        1000,
        300,
        70.0,
    )
    assert not fake["messages"].called


@pytest.mark.parametrize(
    "headers",
    [{"X-PDF-Mode": "passthrough"}, {"X-Optimize-Level": "off"}],
    ids=["passthrough", "off"],
)
def test_nothing_changes_when_asked_not_to(
    client: TestClient, fake: respx.MockRouter, fixtures_dir: Path, headers: dict
) -> None:
    block = fixture(fixtures_dir, "mixed.pdf", cache_control={"type": "ephemeral"})
    assert sent(client, fake, block, **headers) == [block, QUESTION]


def test_citations_keep_the_document_block(
    client: TestClient, fake: respx.MockRouter, fixtures_dir: Path
) -> None:
    block = fixture(fixtures_dir, "mixed.pdf", citations={"enabled": True})
    assert sent(client, fake, block) == [block, QUESTION]


def test_building_runs_off_the_event_loop_thread(
    client: TestClient, fake: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    threads: dict[str, int] = {}
    real_build, real_optimize = pipeline.build_output, pipeline._optimize

    def build_spy(*args):
        threads["build"] = threading.get_ident()
        return real_build(*args)

    async def optimize_spy(*args):
        threads["loop"] = threading.get_ident()
        return await real_optimize(*args)

    monkeypatch.setattr(pipeline, "build_output", build_spy)
    monkeypatch.setattr(pipeline, "_optimize", optimize_spy)
    sent(client, fake, document(build(text(SENTENCE))))
    assert threads["build"] != threads["loop"]


# --- the debug viewer ----------------------------------------------------------------------


def viewed(client: TestClient, *blocks: dict) -> tuple[str, str]:
    request_id = post(client, request_with(*blocks), **COUNT_ONLY).json()["request_id"]
    return request_id, client.get(f"/_debug/{request_id}").text


def test_viewer_shows_what_replaced_the_pdf(
    client: TestClient, fake: respx.MockRouter, fixtures_dir: Path
) -> None:
    request_id, html = viewed(client, fixture(fixtures_dir, "mixed.pdf"))
    assert "The PDF was replaced" in html
    assert "rough local estimate" in html
    for name in ("page-002-fig-1.jpg", "page-005.jpg"):
        url = f"/_debug/files/{request_id}/optimized/m0.b0/{name}"
        assert f'<img src="{url}"' in html
        served = client.get(url)
        assert served.status_code == 200 and served.headers["content-type"] == "image/jpeg"


@pytest.mark.parametrize("name", ["complex_table.pdf", "scanned.pdf"])
def test_viewer_never_calls_unsent_content_sent(
    client: TestClient, fake: respx.MockRouter, fixtures_dir: Path, name: str, monkeypatch
) -> None:
    if name == "scanned.pdf":
        monkeypatch.setattr(anthropic, "_MAX_IMAGES", 1)
    _, html = viewed(client, fixture(fixtures_dir, name))
    assert "The original PDF is sent unchanged" in html
    assert "The PDF was replaced" not in html


@pytest.mark.parametrize(
    "bad",
    [
        "../../outside.png",
        "optimized/../../../outside.png",
        "originals/m0.b0.pdf",
        "originals/not-a-page.png",  # a real image, but not one the optimizer made
        "https://example.com/x.png",
        'optimized/"><script>.png',
        7,
    ],
)
def test_viewer_shows_only_page_images_of_this_request(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, fixtures_dir: Path, bad
) -> None:
    request_id, _ = viewed(client, fixture(fixtures_dir, "mixed.pdf"))
    (tmp_path / "outside.png").write_bytes(b"x")
    (tmp_path / "debug" / request_id / "originals" / "not-a-page.png").write_bytes(b"x")

    def point_elsewhere(decision: dict) -> None:
        decision["details"]["pages"] = [{"page": 1, "artifacts": [bad]}]

    edit_log(tmp_path, point_elsewhere)
    html = client.get(f"/_debug/{request_id}").text
    assert "<img" not in html.split("<h2>PDF pages</h2>")[1].split("<h2>Web</h2>")[0]
    assert "<script>" not in html
