"""Tests `scripts/metadata_experiment.py` with made-up PDFs and a fake Anthropic (no network).

The fake token numbers are invented. They test the script's logic and say nothing about
whether the real API counts metadata.

JS analogy: Vitest with `msw` standing in for the API.
"""

import base64
import importlib
import io
import json
from pathlib import Path
from types import ModuleType

import httpx
import pytest
import respx
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, TextStringObject

TEST_KEY = "sk-ant-test-key"
COUNT_URL = "https://api.anthropic.com/v1/messages/count_tokens"
MESSAGES_URL = "https://api.anthropic.com/v1/messages"


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    # An empty folder: reports land there, and no secrets file or optimizer.toml is read.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PROXY_ANTHROPIC_KEY", TEST_KEY)
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("metadata_experiment")


@pytest.fixture
def api():
    """A fake Anthropic. Any request to another address fails the test."""
    with respx.mock(assert_all_called=False) as router:
        router.post(COUNT_URL, name="count")
        router.post(MESSAGES_URL, name="messages").respond(500)
        yield router


def answer(api: respx.MockRouter, *replies: int | httpx.Response | Exception) -> None:
    """Give the fake counter one reply per call, in order. A number is a token count."""
    api["count"].side_effect = [
        httpx.Response(200, json={"input_tokens": r}) if isinstance(r, int) else r for r in replies
    ]


def _save(writer: PdfWriter) -> bytes:
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _xmp(writer: PdfWriter, marker: str):
    stream = DecodedStreamObject()
    stream.set_data(f"<x:xmpmeta>{marker}</x:xmpmeta>".encode())
    return writer._add_object(stream)


def make_pdf(*, root_xmp: bool = False, page_extras: bool = False) -> bytes:
    """Two blank pages of different sizes with an info list, plus optional hidden metadata."""
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    second = writer.add_blank_page(300, 400)
    writer.add_metadata({"/Title": "Old title", "/Author": "Test author"})
    if root_xmp:
        writer.root_object[NameObject("/Metadata")] = _xmp(writer, "ROOT")
    if page_extras:
        second[NameObject("/Metadata")] = _xmp(writer, "PAGE")
        second[NameObject("/PieceInfo")] = DictionaryObject(
            {NameObject("/Private"): TextStringObject("private")}
        )
    return _save(writer)


@pytest.fixture
def pdf_path(script: ModuleType) -> Path:
    del script  # requested only so the temporary folder is set up before the file is written
    path = Path("input.pdf")
    path.write_bytes(make_pdf(root_xmp=True))
    return path


def _reader(data: bytes) -> PdfReader:
    return PdfReader(io.BytesIO(data))


def _root(data: bytes) -> DictionaryObject:
    root = _reader(data).trailer["/Root"].get_object()
    assert isinstance(root, DictionaryObject)
    return root


def _page_sizes(data: bytes) -> list[tuple[float, float]]:
    return [(float(p.mediabox.width), float(p.mediabox.height)) for p in _reader(data).pages]


# --- the three files ------------------------------------------------------------------------


def test_original_is_the_input_byte_for_byte(script: ModuleType) -> None:
    source = make_pdf()
    assert script.build_variants(source)["original.pdf"] == source


def test_variants_are_counted_original_first(script: ModuleType) -> None:
    assert list(script.build_variants(make_pdf())) == [
        "original.pdf",
        "stripped.pdf",
        "bloated.pdf",
    ]


def test_stripped_has_no_info_and_no_document_xmp(script: ModuleType) -> None:
    source = make_pdf(root_xmp=True)
    stripped = script.build_variants(source)["stripped.pdf"]

    # The input really has both, so their absence below means something.
    assert "/Info" in _reader(source).trailer
    assert "/Metadata" in _root(source)
    assert "/Info" not in _reader(stripped).trailer
    assert "/Metadata" not in _root(stripped)
    assert b"Producer" not in stripped
    assert _page_sizes(stripped) == _page_sizes(source)


def test_bloated_enlarges_three_fields_and_keeps_the_rest(script: ModuleType) -> None:
    source = make_pdf(root_xmp=True)
    bloated = script.build_variants(source)["bloated.pdf"]
    info = _reader(bloated).metadata
    assert info is not None

    assert info["/Title"] == "Bloat test"
    subject = str(info["/Subject"])
    assert len(subject) == 200_000
    assert subject.startswith("lorem lorem ")
    assert len(str(info["/Keywords"])) == 50_000
    assert info["/Author"] == "Test author"
    assert "/Metadata" in _root(bloated)
    assert len(bloated) > len(source) + 250_000
    assert _page_sizes(bloated) == _page_sizes(source)


# --- the page check -------------------------------------------------------------------------


def test_page_check_reports_what_survived_stripping(script: ModuleType) -> None:
    stripped = script.build_variants(make_pdf(page_extras=True))["stripped.pdf"]
    found = script.page_leftovers(stripped)

    assert found == {"/Metadata": [2], "/PieceInfo": [2]}
    message = script.describe_leftovers(found)
    assert message.startswith("WARNING")
    assert "/Metadata on page(s) 2" in message
    assert "/PieceInfo on page(s) 2" in message
    assert "Only pages are checked" in message


def test_page_check_on_a_clean_file_still_states_its_limit(script: ModuleType) -> None:
    found = script.page_leftovers(script.build_variants(make_pdf())["stripped.pdf"])

    assert found == {}
    message = script.describe_leftovers(found)
    assert "WARNING" not in message
    assert "Only pages are checked" in message


def test_the_run_prints_the_warning(
    script: ModuleType, api: respx.MockRouter, capsys: pytest.CaptureFixture[str]
) -> None:
    Path("pages.pdf").write_bytes(make_pdf(page_extras=True))
    answer(api, 100, 100, 100)

    assert script.main(["pages.pdf"]) == 0
    assert "WARNING: stripped.pdf still has page-level metadata" in capsys.readouterr().out


# --- what is sent ---------------------------------------------------------------------------


def test_only_the_counting_endpoint_is_called_with_each_file(
    script: ModuleType, api: respx.MockRouter, pdf_path: Path
) -> None:
    answer(api, 100, 100, 100)

    assert script.main([str(pdf_path)]) == 0

    assert not api["messages"].called
    requests = [call.request for call in api["count"].calls]
    sent = [json.loads(request.content) for request in requests]
    assert len(sent) == 3
    for body, name in zip(sent, ["original.pdf", "stripped.pdf", "bloated.pdf"], strict=True):
        assert set(body) == {"model", "messages"}
        document, question = body["messages"][0]["content"]
        assert document["type"] == "document"
        assert document["source"]["media_type"] == "application/pdf"
        uploaded = base64.b64decode(document["source"]["data"])
        assert uploaded == (Path("reports/metadata") / name).read_bytes()
        assert question == {"type": "text", "text": "Summarize."}
    assert all(request.headers["x-api-key"] == TEST_KEY for request in requests)
    assert (Path("reports/metadata/original.pdf")).read_bytes() == pdf_path.read_bytes()


@pytest.mark.parametrize(
    ("options", "model"),
    [
        ([], "claude-haiku-5-5"),
        (["--model", "claude-sonnet-5-5"], "claude-sonnet-5-5"),
    ],
)
def test_model_default_and_override(
    script: ModuleType,
    api: respx.MockRouter,
    pdf_path: Path,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    model: str,
) -> None:
    answer(api, 100, 100, 100)

    assert script.main([str(pdf_path), *options]) == 0

    assert {json.loads(call.request.content)["model"] for call in api["count"].calls} == {model}
    assert f"counted with {model}." in capsys.readouterr().out


# --- the report -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bloated", "expected"),
    [
        (60_000, "Verdict: Metadata IS tokenized"),
        (1_051, "Verdict: Metadata IS tokenized"),
        (1_050, "Verdict: Metadata is NOT tokenized (only adds bytes)"),
        (1_000, "Verdict: Metadata is NOT tokenized (only adds bytes)"),
        (900, "Verdict: Metadata is NOT tokenized (only adds bytes)"),
    ],
)
def test_verdict_needs_more_than_50_extra_tokens(
    script: ModuleType,
    api: respx.MockRouter,
    pdf_path: Path,
    capsys: pytest.CaptureFixture[str],
    bloated: int,
    expected: str,
) -> None:
    # "stripped" is far from "original" on purpose: it must not affect the verdict.
    answer(api, 1_000, 400, bloated)

    assert script.main([str(pdf_path)]) == 0
    assert expected in capsys.readouterr().out.splitlines()


def test_table_and_scope_note(
    script: ModuleType,
    api: respx.MockRouter,
    pdf_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    answer(api, 1_000, 988, 61_500)

    assert script.main([str(pdf_path)]) == 0

    output = capsys.readouterr().out
    rows = {line.split()[0]: line.split()[1:] for line in output.splitlines() if line}
    for name, tokens, delta in [
        ("original.pdf", "1,000", "0"),
        ("stripped.pdf", "988", "-12"),
        ("bloated.pdf", "61,500", "+60,500"),
    ]:
        size = (Path("reports/metadata") / name).stat().st_size
        assert rows[name] == [f"{size:,}", tokens, delta]
    scope = next(line for line in output.splitlines() if line.startswith("Scope:"))
    assert "Title, Subject and Keywords" in scope
    assert "(input.pdf)" in scope
    assert "XMP (XML) metadata was not tested" in scope


# --- failures -------------------------------------------------------------------------------


@pytest.mark.parametrize("failing", [0, 1, 2])
@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(400, json={"error": {"message": "too large"}}),
        httpx.Response(200, json={"unexpected": True}),
        httpx.ConnectError("no network"),
    ],
    ids=["http-error", "no-number", "network"],
)
def test_a_failed_count_gives_no_verdict(
    script: ModuleType,
    api: respx.MockRouter,
    pdf_path: Path,
    capsys: pytest.CaptureFixture[str],
    failing: int,
    failure: httpx.Response | Exception,
) -> None:
    answer(api, *[100] * failing, failure)

    assert script.main([str(pdf_path)]) == 1

    captured = capsys.readouterr()
    name = ["original.pdf", "stripped.pdf", "bloated.pdf"][failing]
    assert f"No verdict: counting {name} failed" in captured.err
    assert "Verdict:" not in captured.out
    assert "tokenized" not in captured.out + captured.err
    assert api["count"].call_count == failing + 1  # nothing more is uploaded
    assert not api["messages"].called


def test_the_key_is_never_shown(
    script: ModuleType,
    api: respx.MockRouter,
    pdf_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    answer(api, httpx.Response(401, text=f"invalid x-api-key {TEST_KEY}"))

    assert script.main([str(pdf_path)]) == 1

    captured = capsys.readouterr()
    assert "HTTP 401" in captured.err
    assert TEST_KEY not in captured.out + captured.err


def test_missing_key_sends_nothing(
    script: ModuleType,
    api: respx.MockRouter,
    pdf_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PROXY_ANTHROPIC_KEY")

    assert script.main([str(pdf_path)]) == 1

    assert "No verdict: PROXY_ANTHROPIC_KEY missing" in capsys.readouterr().err
    assert not api.calls


def _encrypted_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.encrypt("secret", algorithm="RC4-128")
    return _save(writer)


@pytest.mark.parametrize(
    ("data", "reason"),
    [(b"this is not a pdf", "pypdf could not process it"), (_encrypted_pdf(), "encrypted")],
    ids=["not-a-pdf", "encrypted"],
)
def test_an_unusable_file_is_never_sent(
    script: ModuleType,
    api: respx.MockRouter,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    data: bytes,
    reason: str,
) -> None:
    def load_settings() -> None:
        raise AssertionError("the key must not be loaded for an unusable file")

    monkeypatch.setattr(script, "load_settings", load_settings)
    Path("bad.pdf").write_bytes(data)

    assert script.main(["bad.pdf"]) == 1

    error = capsys.readouterr().err
    assert reason in error
    assert "Nothing was sent" in error
    assert not api.calls
    assert not Path("reports").exists()


def test_a_missing_file_is_an_argument_error(script: ModuleType, api: respx.MockRouter) -> None:
    with pytest.raises(SystemExit) as stopped:
        script.main(["nope.pdf"])

    assert stopped.value.code == 2
    assert not api.calls
