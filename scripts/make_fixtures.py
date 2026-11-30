"""Makes the test images and PDFs, and the list of benchmark cases that goes with them.

Every page here is built to be classified in one particular way by the PDF rules (spec 7.2),
so the comments say which property each one depends on.

JS analogy: a seed script, like `prisma db seed`, but for files.
"""

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    PageBreak,
    PageTemplate,
    Paragraph,
    Table,
)

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "fixtures"

PAGE_WIDTH, PAGE_HEIGHT = A4  # in points: 72 points are one inch
MARGIN = 60
FONT, FONT_SIZE, LINE_HEIGHT = "Helvetica", 11, 15
# The top and bottom 8% of a page count as the header and footer zones (spec 7.2.4).
BODY_TOP = PAGE_HEIGHT - 90
BODY_BOTTOM = PAGE_HEIGHT * 0.08 + LINE_HEIGHT

_WORDS = (
    "the team reviewed quarterly results and noted steady progress across every region while "
    "planning further work on delivery quality support and customer feedback"
).split()


def _sentences(word_count: int) -> list[str]:
    """Filler text: whole sentences with at least `word_count` words in total."""
    sentences, total = [], 0
    while total < word_count:
        length = random.randint(8, 14)
        sentences.append(" ".join(random.choice(_WORDS) for _ in range(length)).capitalize() + ".")
        total += length
    return sentences


def _filler(word_count: int) -> str:
    return " ".join(_sentences(word_count))


# --- images -------------------------------------------------------------------------------


def make_large_photo(path: Path) -> None:
    """A big photo-like JPEG: far larger than the API will actually look at."""
    random.seed(42)
    size = (6000, 4000)
    across = Image.linear_gradient("L").rotate(90).resize(size)  # dark to light, sideways
    down = Image.linear_gradient("L").resize(size)
    image = Image.merge("RGB", (across, down, Image.new("L", size, 150)))

    draw = ImageDraw.Draw(image)
    for _ in range(60):
        x, y = random.randrange(5400), random.randrange(3400)
        box = (x, y, x + random.randint(150, 600), y + random.randint(150, 600))
        fill = (random.randrange(256), random.randrange(256), random.randrange(256))
        random.choice((draw.rectangle, draw.ellipse))(box, fill=fill)

    # Drawn last, on a white band, so no shape can hide the answer to the benchmark question.
    font = ImageFont.load_default(size=220)
    draw.rectangle((900, 1750, 5100, 2250), fill="white")
    draw.text((3000, 2000), "INVOICE TOTAL: 4,250 EUR", font=font, fill="black", anchor="mm")
    image.save(path, quality=95)


def make_screenshot(path: Path) -> None:
    """A UI screenshot with a wide plain white border, which border cropping should remove."""
    image = Image.new("RGB", (2400, 1600), "white")
    draw = ImageDraw.Draw(image)
    dark, grey = (40, 44, 52), (150, 155, 165)

    draw.rectangle((400, 400, 1999, 1199), fill=(235, 238, 243), outline=dark, width=6)
    draw.rectangle((400, 400, 1999, 499), fill=dark)  # title bar
    for x in (450, 500, 550):
        draw.ellipse((x, 435, x + 30, 465), fill=grey)
    for x in (470, 980, 1490):  # three cards
        draw.rectangle((x, 560, x + 440, 800), fill="white", outline=grey, width=4)
        for y in (610, 670, 730):
            draw.line((x + 40, y, x + 360, y), fill=grey, width=14)
    font = ImageFont.load_default(size=72)
    draw.text((1200, 940), "Order #A-1093 status: SHIPPED", font=font, fill=dark, anchor="mm")
    for y in (1050, 1100):
        draw.line((470, y, 1930, y), fill=grey, width=10)
    image.save(path)


def _bar_chart() -> Image.Image:
    """A bar chart saved as pixels, so the PDF holds it as a picture."""
    image = Image.new("RGB", (800, 500), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=28)
    for index, (quarter, value) in enumerate({"Q1": 120, "Q2": 180, "Q3": 95, "Q4": 210}.items()):
        left = 80 + index * 180
        top = 440 - value * 1.8
        draw.rectangle((left, top, left + 100, 440), fill=(40, 90, 160))
        draw.text((left + 50, top - 25), str(value), font=font, fill="black", anchor="mm")
        draw.text((left + 50, 470), quarter, font=font, fill="black", anchor="mm")
    draw.line((50, 440, 770, 440), fill="black", width=3)
    return image


def _scanned_page(lines: list[str]) -> Image.Image:
    image = Image.new("RGB", (1240, 1754), "white")  # A4 at 150 dots per inch
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=40)
    for index, line in enumerate(lines):
        draw.text((120, 180 + index * 80), line, font=font, fill="black")
    return image


# --- PDFs ---------------------------------------------------------------------------------


def _canvas(path: Path) -> Canvas:
    # invariant: leave out the creation time and random id, so every run writes the same bytes.
    return Canvas(str(path), pagesize=A4, invariant=1)


def _paragraph(canvas: Canvas, text: str, top: float = BODY_TOP) -> float:
    """Draw wrapped text from `top` downwards and return the height where it ended."""
    canvas.setFont(FONT, FONT_SIZE)
    for line in simpleSplit(text, FONT, FONT_SIZE, PAGE_WIDTH - 2 * MARGIN):
        if top < BODY_BOTTOM:
            raise ValueError("text does not fit above the footer zone")
        canvas.drawString(MARGIN, top, line)
        top -= LINE_HEIGHT
    return top


def make_text_only(path: Path) -> None:
    """12 pages of plain text, all with the same header and a numbered footer."""
    random.seed(42)
    canvas = _canvas(path)
    for number in range(1, 13):
        sentences = _sentences(350)
        if number == 7:
            sentences.insert(len(sentences) // 2, "The project codename is BLUE HERON.")
        canvas.setFont(FONT, 9)
        canvas.drawString(MARGIN, PAGE_HEIGHT - 40, "ACME Corp - Internal Report")
        canvas.drawString(MARGIN, 30, f"Page {number} of 12")
        _paragraph(canvas, " ".join(sentences))
        canvas.showPage()  # finishes this page and starts the next
    canvas.save()


def _grid_table(canvas: Canvas, rows: list[list[str]], top: float, spans: tuple = ()) -> None:
    style = [("GRID", (0, 0), (-1, -1), 0.5, colors.black)]
    style += [("SPAN", first, last) for first, last in spans]
    table = Table(rows, style=style)
    _, height = table.wrapOn(canvas, PAGE_WIDTH - 2 * MARGIN, PAGE_HEIGHT)
    table.drawOn(canvas, MARGIN, top - height)


def make_mixed(path: Path) -> None:
    """One page of each kind: text, picture, text, ruled table, vector chart, blank."""
    random.seed(42)
    canvas = _canvas(path)

    _paragraph(canvas, _filler(200))  # p1: text
    canvas.showPage()

    _paragraph(canvas, _filler(80))  # p2: text plus a picture covering over 2% of the page
    canvas.drawImage(ImageReader(_bar_chart()), MARGIN, 150, width=400, height=250)
    canvas.showPage()

    _paragraph(canvas, _filler(200))  # p3: text
    canvas.showPage()

    # p4: a simple ruled table. The text above it matters: on a page that is mostly a small
    # table, the gap between two table columns can look like a two-column layout.
    bottom = _paragraph(canvas, _filler(60))
    products = [
        ["Product", "Units", "Price"],
        ["Widget A", "120", "9.99"],
        ["Widget B", "340", "14.50"],
        ["Widget C", "75", "22.00"],
    ]
    _grid_table(canvas, products, bottom - 20)
    canvas.showPage()

    # p5: a chart drawn from over 250 separate lines. They are all horizontal and more than
    # 3 points apart: lines that touch or cross would be read as a table instead.
    _paragraph(canvas, "Monthly shipment volume drawn as a vector chart.")
    for bar, line_count in enumerate((22, 30, 18, 34, 26, 38, 20, 32, 28, 24)):
        left = 70 + bar * 45
        for step in range(line_count):
            height = 200 + step * 8
            canvas.line(left, height, left + 30, height)
    canvas.showPage()

    canvas.showPage()  # p6: blank
    canvas.save()


def make_two_column(path: Path) -> None:
    """3 pages with two columns. On page 2 one sentence runs from the left into the right."""
    random.seed(42)
    style = getSampleStyleSheet()["BodyText"]
    width, height = 230, PAGE_HEIGHT - 2 * MARGIN
    frames = [Frame(50, MARGIN, width, height), Frame(315, MARGIN, width, height)]
    story = []
    for number in range(1, 4):
        left, right = _filler(220), _filler(220)
        if number == 2:
            left += " The annual budget is"
            right = "1.8 million dollars. " + right
        columns = [Paragraph(left, style), Paragraph(right, style)]
        for column in columns:
            # An overflow would silently move text into the next column.
            if column.wrap(width - 12, height)[1] > height - 12:  # 12: the frame's padding
                raise ValueError("text does not fit in its column")
        story += [columns[0], FrameBreak(), columns[1]]
        if number < 3:
            story.append(PageBreak())
    document = BaseDocTemplate(str(path), pagesize=A4, invariant=1)
    document.addPageTemplates([PageTemplate(id="two-column", frames=frames)])
    document.build(story)


def make_complex_table(path: Path) -> None:
    """One table with merged header cells, which a text conversion cannot keep.

    A merged cell is read as one value plus empty (None) cells. Three header rows give 7 of
    55 cells as None, above the 10% limit; two header rows would give only 8% and pass.
    The full-width text above the table stops the page looking like two columns.
    """
    random.seed(42)
    header = [
        ["Region", "Revenue (kEUR)", "", "", ""],
        ["", "Actual", "", "Forecast", ""],
        ["", "2023", "2024", "2025", "2026"],
    ]
    spans = (
        ((0, 0), (0, 2)),  # cells are (column, row)
        ((1, 0), (4, 0)),
        ((1, 1), (2, 1)),
        ((3, 1), (4, 1)),
    )
    regions = ("North", "South", "East", "West", "Central", "Coastal", "Alpine", "Islands")
    rows = [
        [f"Region {name}"] + [f"{random.randint(1000, 6999):,}" for _ in range(4)]
        for name in regions
    ]
    # The other values stay below 7,000, so the benchmark's answer appears only here.
    rows[0][3] = "7,412"

    canvas = _canvas(path)
    bottom = _paragraph(
        canvas,
        "Revenue by region. The table below compares reported results with the forecast for "
        "later years. All values are in thousands of euros. " + _filler(60),
    )
    _grid_table(canvas, header + rows, bottom - 20, spans)
    canvas.showPage()
    canvas.save()


def make_scanned(path: Path) -> None:
    """2 pages that are only pictures of text, like a scan: there is no text to extract."""
    pages = [
        [
            "SERVICE AGREEMENT",
            "Page 1 of 2",
            "",
            "This agreement covers support services.",
            "Both parties accept the terms below.",
        ],
        [
            "SERVICE AGREEMENT",
            "Page 2 of 2",
            "",
            "Contract number: KX-55821",
            "Signed by both parties.",
        ],
    ]
    canvas = _canvas(path)
    for lines in pages:
        picture = ImageReader(_scanned_page(lines))
        canvas.drawImage(picture, 0, 0, width=PAGE_WIDTH, height=PAGE_HEIGHT)
        canvas.showPage()
    canvas.save()


FILES = {
    "large_photo.jpg": make_large_photo,
    "screenshot_borders.png": make_screenshot,
    "text_only.pdf": make_text_only,
    "mixed.pdf": make_mixed,
    "two_column.pdf": make_two_column,
    "complex_table.pdf": make_complex_table,
    "scanned.pdf": make_scanned,
}


# --- the benchmark cases ------------------------------------------------------------------


def _file_case(
    case_id: str, filename: str, question: str, expected: str, also: tuple[str, ...] = ()
) -> dict:
    """`also` lists other ways to write the right answer. Full mode accepts nothing else."""
    kind = "pdf" if filename.endswith(".pdf") else "image"
    path = f"fixtures/generated/{filename}"
    question = f"{question} {ONLY_THE_VALUE}"
    case = {"id": case_id, "kind": kind, "path": path, "question": question, "expected": expected}
    return {**case, "accept": list(also)} if also else case


def _web_case(
    case_id: str, url: str, question: str, expected: str, also: tuple[str, ...], evidence: str
) -> dict:
    """`evidence` must be in the page text that was sent, or a right answer does not pass."""
    question = f"{question} {ONLY_THE_VALUE}"
    case = {"id": case_id, "kind": "web", "url": url, "question": question, "expected": expected}
    return {**case, "accept": list(also), "evidence": evidence}


# The whole answer is compared, so ask for nothing around it.
ONLY_THE_VALUE = "Answer with only the value, nothing else."

CASES = [
    _file_case(
        "large_photo",
        "large_photo.jpg",
        "What is the invoice total shown in the image?",
        "4,250",
        ("4,250 EUR", "EUR 4,250", "€4,250", "4,250 €", "4,250 euros", "4,250.00 EUR", "4,250.00"),
    ),
    _file_case(
        "screenshot_borders",
        "screenshot_borders.png",
        "What is the status of order A-1093?",
        "SHIPPED",
    ),
    _file_case("text_only", "text_only.pdf", "What is the project codename?", "BLUE HERON"),
    _file_case(
        "mixed_table",
        "mixed.pdf",
        "How many units of Widget B are listed?",
        "340",
        ("340 units",),
    ),
    _file_case(
        "mixed_chart",
        "mixed.pdf",
        "What number is shown above the Q3 bar in the chart on page 2?",
        "95",
    ),
    _file_case(
        "two_column",
        "two_column.pdf",
        "What is the annual budget?",
        "1.8 million",
        (
            "1.8 million dollars",
            "$1.8 million",
            "$1.8 million dollars",
            "$1.8M",
            "1.8M",
            "$1,800,000",
            "1,800,000",
            "1,800,000 dollars",
            "USD 1.8 million",
            "1.8 million USD",
        ),
    ),
    _file_case(
        "complex_table",
        "complex_table.pdf",
        "What is the 2025 value for Region North?",
        "7,412",
        ("7,412 kEUR", "kEUR 7,412"),
    ),
    _file_case(
        "complex_table_islands",
        "complex_table.pdf",
        "What is the 2026 forecast for Region Islands?",
        "3,278",
        ("3,278 kEUR", "kEUR 3,278"),
    ),
    _file_case("scanned", "scanned.pdf", "What is the contract number?", "KX-55821"),
    # The web questions ask for details of these pages, not common knowledge. A model may
    # still know them from training, and a page can change.
    _web_case(
        "web_python_wiki",
        "https://en.wikipedia.org/wiki/Python_(programming_language)",
        "According to this page, by how many times did Google's Unladen Swallow project aim "
        "to speed up the Python interpreter?",
        "five",
        ("5", "five-fold", "fivefold", "5-fold", "5x", "5×", "five times", "5 times"),
        # Cut off at aggressive when this was chosen. Kept on purpose: it shows the loss.
        "speed up the Python interpreter five-fold",
    ),
    _web_case(
        "web_python_tutorial",
        "https://docs.python.org/3/tutorial/introduction.html",
        "In this page's example where rgba = rgb, what string is appended to rgba?",
        "Alph",
        ('"Alph"', "'Alph'"),
        'rgba.append("Alph")',
    ),
    _web_case(
        "web_mdn_img",
        "https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/img",
        "In this page's example that uses both srcset and sizes, what is the image's alt text?",
        "The time is 12:45.",
        (
            '"The time is 12:45."',
            '"The time is 12:45"',
            "'The time is 12:45.'",
            "'The time is 12:45'",
        ),
        'alt="The time is 12:45."',
    ),
]

_MANIFEST_NOTE = (
    "# Written by scripts/make_fixtures.py. `make fixtures` REPLACES this whole file, so any\n"
    "# case added here by hand is deleted. Add lasting cases in that script.\n"
)


def manifest_text(cases: list[dict]) -> str:
    blocks = []
    for case in cases:
        # A JSON string (or list of strings) is also valid TOML, quotes and escapes included.
        lines = [f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in case.items()]
        blocks.append("\n".join(["[[case]]", *lines]))
    return _MANIFEST_NOTE + "\n" + "\n\n".join(blocks) + "\n"


def generate(fixtures_dir: Path) -> list[Path]:
    """Write every file into `fixtures_dir` and return the paths that were written."""
    generated = fixtures_dir / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    written = []
    for filename, make in FILES.items():
        make(generated / filename)
        written.append(generated / filename)
    manifest = fixtures_dir / "manifest.toml"
    manifest.write_text(manifest_text(CASES), encoding="utf-8")
    return [*written, manifest]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Make the test fixtures.")
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR, help="default: %(default)s")
    arguments = parser.parse_args(argv)
    for path in generate(arguments.out):
        print(f"{path.stat().st_size:>10,} bytes  {path}")


if __name__ == "__main__":
    main()
