"""Tests for `scripts/make_fixtures.py`, including the file properties later steps rely on.

These look at the raw file properties. They do not copy the page classifier of Step 6.

JS analogy: tests that a seed script created the data other tests expect.
"""

import importlib
import random
import tomllib
from pathlib import Path

import pdfplumber
import pytest
from PIL import Image, ImageChops
from pypdf import PdfReader

PROJECT = Path(__file__).parents[1]
FILE_NAMES = [
    "large_photo.jpg",
    "screenshot_borders.png",
    "text_only.pdf",
    "mixed.pdf",
    "two_column.pdf",
    "complex_table.pdf",
    "scanned.pdf",
]
CASE_IDS = [
    "large_photo",
    "screenshot_borders",
    "text_only",
    "mixed_table",
    "mixed_chart",
    "two_column",
    "complex_table",
    "complex_table_islands",
    "scanned",
    "web_python_wiki",
    "web_python_tutorial",
    "web_mdn_img",
]


@pytest.fixture(scope="module")
def make_fixtures():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(PROJECT / "scripts"))
        yield importlib.import_module("make_fixtures")


# scope="module": the files are built once and shared by every test in this file.
@pytest.fixture(scope="module")
def built(make_fixtures, tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("fixtures")
    make_fixtures.generate(folder)
    return folder


@pytest.fixture
def open_pdf(built: Path):
    opened = []

    def open_one(name: str) -> list:
        opened.append(pdfplumber.open(built / "generated" / name))
        return opened[-1].pages

    yield open_one
    for pdf in opened:
        pdf.close()


def flat(text: str) -> str:
    """Text with every line break and run of spaces turned into one space."""
    return " ".join(text.split())


def cases(manifest: Path) -> list[dict]:
    return tomllib.loads(manifest.read_text(encoding="utf-8"))["case"]


# --- the spec's checks ----------------------------------------------------------------------


def test_every_file_is_created(built: Path) -> None:
    made = sorted(path.name for path in (built / "generated").iterdir())
    assert made == sorted(FILE_NAMES)
    assert all((built / "generated" / name).stat().st_size > 0 for name in FILE_NAMES)
    assert (built / "manifest.toml").is_file()


def test_scanned_pdf_has_no_text_layer(open_pdf) -> None:
    pages = open_pdf("scanned.pdf")
    assert len(pages) == 2
    for page in pages:
        assert page.chars == []
        (picture,) = page.images  # exactly one, covering the whole page
        assert picture["width"] == pytest.approx(page.width, abs=0.01)
        assert picture["height"] == pytest.approx(page.height, abs=0.01)


def test_text_only_has_12_pages(open_pdf) -> None:
    assert len(open_pdf("text_only.pdf")) == 12


# --- repeatable output ----------------------------------------------------------------------


def test_two_builds_are_identical(make_fixtures, built: Path, tmp_path: Path) -> None:
    random.seed(999)  # the result must not depend on the random state left by other code
    make_fixtures.generate(tmp_path)
    for name in [*(f"generated/{name}" for name in FILE_NAMES), "manifest.toml"]:
        assert (tmp_path / name).read_bytes() == (built / name).read_bytes(), name


@pytest.mark.parametrize("name", [name for name in FILE_NAMES if name.endswith(".pdf")])
def test_pdfs_hold_no_creation_time(built: Path, name: str) -> None:
    # Two builds in the same second would match even with a real timestamp inside.
    metadata = PdfReader(built / "generated" / name).metadata
    assert metadata is not None
    assert str(metadata["/CreationDate"]).startswith("D:20000101000000")


# --- images ---------------------------------------------------------------------------------


def test_large_photo_is_oversized_jpeg_without_exif(built: Path) -> None:
    with Image.open(built / "generated" / "large_photo.jpg") as image:
        assert (image.format, image.size, image.mode) == ("JPEG", (6000, 4000), "RGB")
        assert not image.getexif()


def test_screenshot_has_a_plain_white_border(built: Path) -> None:
    with Image.open(built / "generated" / "screenshot_borders.png") as image:
        assert (image.format, image.size) == ("PNG", (2400, 1600))
        rgb = image.convert("RGB")
        white = Image.new("RGB", rgb.size, "white")
        # The box around everything that is not white is exactly the 1600x800 panel.
        assert ImageChops.difference(rgb, white).getbbox() == (400, 400, 2000, 1200)


# --- what later PDF steps rely on -----------------------------------------------------------


def test_text_only_header_footer_and_codename(open_pdf) -> None:
    for number, page in enumerate(open_pdf("text_only.pdf"), start=1):
        lines = page.extract_text_lines()
        header, body, footer = lines[0], lines[1:-1], lines[-1]
        top_zone, bottom_zone = 0.08 * page.height, 0.92 * page.height
        assert header["text"] == "ACME Corp - Internal Report" and header["top"] < top_zone
        assert footer["text"] == f"Page {number} of 12" and footer["bottom"] > bottom_zone
        assert all(line["top"] >= top_zone and line["bottom"] <= bottom_zone for line in body)
        words = " ".join(line["text"] for line in body)
        assert 350 <= len(words.split()) <= 380
        assert ("The project codename is BLUE HERON." in flat(words)) == (number == 7)


def test_mixed_pages_have_their_intended_content(open_pdf) -> None:
    pages = open_pdf("mixed.pdf")
    assert len(pages) == 6
    assert [len(page.images) for page in pages] == [0, 1, 0, 0, 0, 0]
    picture = pages[1].images[0]
    assert picture["width"] * picture["height"] / (pages[1].width * pages[1].height) >= 0.02

    (table,) = pages[3].find_tables()
    assert table.extract() == [
        ["Product", "Units", "Price"],
        ["Widget A", "120", "9.99"],
        ["Widget B", "340", "14.50"],
        ["Widget C", "75", "22.00"],
    ]

    blank = pages[5]
    assert not (blank.chars or blank.images or blank.lines or blank.rects or blank.curves)


def test_mixed_vector_chart_is_not_read_as_a_table(open_pdf) -> None:
    chart = open_pdf("mixed.pdf")[4]
    assert len(chart.lines) >= 250
    assert all(line["top"] == line["bottom"] for line in chart.lines)  # all horizontal
    assert not chart.rects and not chart.curves
    # Objects inside a table are not counted as vector objects, so there must be no table.
    assert chart.find_tables() == []
    assert sum(ch.isalnum() for ch in chart.extract_text()) >= 20  # not mistaken for a scan


def test_two_column_sentence_runs_from_left_to_right(open_pdf) -> None:
    pages = open_pdf("two_column.pdf")
    assert len(pages) == 3
    for page in pages:
        # No word touches the strip between the columns.
        assert not [w for w in page.extract_words() if w["x0"] < 310 and w["x1"] > 285]
    middle = pages[1].width / 2
    left = pages[1].crop((0, 0, middle, pages[1].height)).extract_text()
    right = pages[1].crop((middle, 0, pages[1].width, pages[1].height)).extract_text()
    assert flat(left).endswith("The annual budget is")
    assert flat(right).startswith("1.8 million dollars.")


def test_complex_table_has_too_many_merged_cells_to_be_valid(open_pdf) -> None:
    (page,) = open_pdf("complex_table.pdf")
    (table,) = page.find_tables()
    rows = table.extract()
    assert (len(rows), len(rows[0])) == (11, 5)  # 3 header rows and 8 rows of numbers
    cells = [cell for row in rows for cell in row]
    assert cells.count(None) / len(cells) > 0.10
    year_column = rows[2].index("2025")
    (north,) = [row for row in rows if row[0] == "Region North"]
    assert north[year_column] == "7,412"
    assert page.extract_text().count("7,412") == 1
    # The full-width text above the table.
    assert any(w["x0"] < page.width / 2 < w["x1"] for w in page.extract_words())


# --- the benchmark cases --------------------------------------------------------------------


def test_manifest_lists_every_case_with_the_exact_keys(built: Path) -> None:
    listed = cases(built / "manifest.toml")
    assert [case["id"] for case in listed] == CASE_IDS
    for case in listed:
        source = "url" if case["kind"] == "web" else "path"
        keys = ["id", "kind", source, "question", "expected"]
        if source == "url":
            assert list(case) == [*keys, "accept", "evidence"]
        else:
            assert list(case) in (keys, [*keys, "accept"])
        assert case["kind"] in ("image", "pdf", "web")
        if source == "path":
            relative = Path(case["path"]).relative_to("fixtures")
            assert (built / relative).is_file()
        else:
            assert case["url"].startswith("https://")


@pytest.mark.parametrize(
    "case_id",
    ["text_only", "mixed_table", "two_column", "complex_table", "complex_table_islands"],
)
def test_expected_answer_is_in_the_pdf_text(built: Path, case_id: str) -> None:
    (case,) = [case for case in cases(built / "manifest.toml") if case["id"] == case_id]
    with pdfplumber.open(built / Path(case["path"]).relative_to("fixtures")) as pdf:
        text = flat(" ".join(page.extract_text() for page in pdf.pages))
    assert case["expected"] in text


def test_the_islands_answer_is_in_the_islands_row_and_nowhere_else(built: Path) -> None:
    with pdfplumber.open(built / "generated" / "complex_table.pdf") as pdf:
        (table,) = pdf.pages[0].extract_tables()
        everything = pdf.pages[0].extract_text()
    (islands,) = [row for row in table if row[0] == "Region Islands"]
    assert islands[table[2].index("2026")] == "3,278"
    assert everything.count("3,278") == 1


def test_every_question_asks_for_the_value_alone(make_fixtures) -> None:
    for case in make_fixtures.CASES:
        assert case["question"].endswith(" Answer with only the value, nothing else.")


def test_no_web_question_gives_away_its_own_supporting_text(make_fixtures) -> None:
    for case in make_fixtures.CASES:
        if case["kind"] == "web":
            assert case["evidence"].casefold() not in case["question"].casefold()


def test_committed_manifest_keeps_every_default_case(make_fixtures) -> None:
    """Extra hand-added cases are allowed; a missing or out-of-date default case is not."""
    committed = cases(PROJECT / "fixtures" / "manifest.toml")
    for case in make_fixtures.CASES:
        assert case in committed, case["id"]


def test_running_again_replaces_the_manifest(
    make_fixtures, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "manifest.toml").write_text('[[case]]\nid = "added_by_hand"\n')
    make_fixtures.main(["--out", str(tmp_path)])
    assert [case["id"] for case in cases(tmp_path / "manifest.toml")] == CASE_IDS
    printed = capsys.readouterr().out
    assert all(name in printed for name in [*FILE_NAMES, "manifest.toml"])
