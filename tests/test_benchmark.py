"""Tests `scripts/benchmark.py` against the real proxy app, with a fake Anthropic and fake
websites. Nothing leaves this computer and every token number is invented.

JS analogy: end-to-end tests of a CLI against the real server, with `msw` for its vendor.
"""

# F811: pytest passes the imported fixtures in by argument name, which the linter reads as
# defining the name twice.
# ruff: noqa: F811

import argparse
import importlib
import io
import json
from pathlib import Path
from types import ModuleType

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from test_pdf_analysis import SENTENCE, build, text
from test_pipeline import counted, failed, fake  # noqa: F401
from test_web_optimizer import URL, site  # noqa: F401

from llm_interceptor_proxy.optimizers.web_fetch import FetchError
from llm_interceptor_proxy.storage import Storage

ALL_LEVELS = ["off", "balanced", "aggressive"]


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))


@pytest.fixture
def bench(scripts: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    module = importlib.import_module("benchmark")
    # A case may only name files inside the project folder. For a test, that is its own folder.
    monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    return module


def picture_bytes() -> bytes:
    image = Image.new("RGB", (3000, 2000), "white")
    ImageDraw.Draw(image).rectangle((800, 500, 2200, 1500), fill="navy")
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def write_cases(root: Path, *cases: tuple[str, str, str, bytes | None]) -> None:
    """Each case is (id, kind, path or URL, file content). The folder is the test's own."""
    blocks = []
    for name, kind, source, content in cases:
        if content is not None:
            (root / source).parent.mkdir(parents=True, exist_ok=True)
            (root / source).write_bytes(content)
        key = "url" if kind == "web" else "path"
        values = {"id": name, "kind": kind, key: source, "question": "What?", "expected": "x"}
        lines = [f"{k} = {json.dumps(v)}" for k, v in values.items()]
        blocks.append("\n".join(["[[case]]", *lines]))
    manifest = root / "fixtures" / "manifest.toml"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n\n".join(blocks), encoding="utf-8")


IMAGE_CASE = ("pic", "image", "fixtures/pic.png", picture_bytes())
PDF_CASE = ("doc", "pdf", "fixtures/doc.pdf", build(*[text(*[SENTENCE] * 12)] * 3))
WEB_CASE = ("page", "web", URL, None)


def run(bench: ModuleType, client: object, *argv: str) -> int:
    """`client` is the app's test client, or an `httpx.Client` with a fake server."""
    return bench.benchmark(client, bench.parse_args(list(argv)))


def saved(root: Path) -> dict:
    [path] = (root / "reports").glob("benchmark-*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def row(report: dict, case: str, level: str) -> dict:
    [found] = [r for r in report["results"] if (r["case"], r["level"]) == (case, level)]
    return found


def count_requests(fake: respx.MockRouter) -> list[str]:
    return [call.request.content.decode() for call in fake["count"].calls]


# --- a normal run ---------------------------------------------------------------------------


def test_every_case_and_level_is_measured_without_a_paid_call(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    in_process: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_cases(tmp_path, IMAGE_CASE, PDF_CASE, WEB_CASE)

    assert run(bench, client) == 0

    assert not fake["messages"].calls
    report = saved(tmp_path)
    assert (report["mode"], report["model"]) == ("count", "claude-haiku-5-5")
    assert report["stopped_early"] is None
    assert [(r["case"], r["level"]) for r in report["results"]] == [
        (case, level) for case in ("pic", "doc", "page") for level in ALL_LEVELS
    ]
    spec_keys = {"case", "kind", "level", "tokens_before", "tokens_after", "saved_pct"}
    spec_keys |= {"request_id", "answer", "expected_match", "judge", "error"}
    for result in report["results"]:
        assert spec_keys <= set(result)
        assert (result["answer"], result["expected_match"], result["judge"]) == (None,) * 3
    statuses = {(r["case"], r["level"]): r["status"] for r in report["results"]}
    assert statuses.pop(("page", "off")) == "not_applicable"
    assert set(statuses.values()) == {"ok"}
    assert all(r["error"] is None and r["problems"] == [] for r in report["results"])
    assert row(report, "pic", "balanced")["actions"][0].startswith("m0.b0 image optimized")

    web = row(report, "page", "balanced")
    assert (web["tokens_simple"], web["truncated_chars"], web["web_images_sent"]) == (100, 0, 0)
    assert row(report, "pic", "balanced")["tokens_simple"] is None
    # No request was made for the web case at level off.
    assert [url for url in site["asked"] if url == URL] == [URL, URL]
    output = capsys.readouterr().out
    assert "[1/9] pic off: 100 -> 100 (0.0% saved)" in output
    assert "page off: not applicable" in output
    assert output.strip().splitlines()[-1].startswith("reports/benchmark-")


def test_the_requests_carry_the_headers_the_spec_asks_for(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    in_process: None,
    tmp_path: Path,
) -> None:
    write_cases(tmp_path, IMAGE_CASE, WEB_CASE)
    run(bench, client, "--levels", "aggressive", "--model", "claude-other-9-9")

    records, _ = Storage().latest_records(10)
    by_tag = {record.tag: record for record in records}
    assert set(by_tag) == {"bench:pic:aggressive", "bench:page:aggressive"}
    for record in records:
        assert record.count_only and record.model == "claude-other-9-9"
        assert record.policy["level"] == "aggressive"
    assert by_tag["bench:page:aggressive"].policy["web_enabled"] is True
    assert by_tag["bench:page:aggressive"].policy["count_simple"] is True
    assert by_tag["bench:pic:aggressive"].policy["web_enabled"] is False
    assert by_tag["bench:pic:aggressive"].policy["count_simple"] is False


def test_cases_can_be_chosen(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
) -> None:
    write_cases(tmp_path, IMAGE_CASE, PDF_CASE)
    assert run(bench, client, "--cases", "pic", "--levels", "off") == 0
    assert [(r["case"], r["level"]) for r in saved(tmp_path)["results"]] == [("pic", "off")]


# --- failures must never look like "0% saved" -----------------------------------------------


@pytest.mark.parametrize(
    ("page", "problem"),
    [
        (FetchError("blocked private address"), "web1: blocked private address"),
        (("application/zip", b"PK"), "web1: nothing added (unsupported content type"),
        (("text/plain", b"   "), "web1: the page is empty"),
    ],
    ids=["failed download", "unsupported type", "empty page"],
)
def test_a_web_page_that_was_not_added_fails_the_row(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    in_process: None,
    tmp_path: Path,
    page: object,
    problem: str,
) -> None:
    site[URL] = page
    write_cases(tmp_path, WEB_CASE)

    assert run(bench, client, "--levels", "balanced") == 1

    result = row(saved(tmp_path), "page", "balanced")
    assert result["saved_pct"] == 0.0  # what the proxy's reply alone would have shown
    assert result["status"] == "failed"
    assert result["error"].startswith(problem)


def test_an_error_that_only_the_log_records_fails_the_row(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Some failures, such as the whole web step crashing, leave no decision behind. Here
    # everything else about the row looks right.
    write_cases(tmp_path, IMAGE_CASE)
    find = Storage.find_record

    def with_error(self: Storage, request_id: str):
        record = find(self, request_id)
        assert record is not None
        return record.model_copy(update={"errors": ["web: RuntimeError: it crashed"]})

    monkeypatch.setattr(bench.Storage, "find_record", with_error)

    assert run(bench, client, "--levels", "balanced") == 1

    result = row(saved(tmp_path), "pic", "balanced")
    assert result["problems"] == ["web: RuntimeError: it crashed"]
    assert result["status"] == "failed"


def test_an_optimizer_error_fails_the_row_and_the_run_goes_on(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    # It starts like a picture, so the script sends it. The proxy then cannot read the rest.
    broken = ("broken", "image", "fixtures/broken.png", b"\x89PNG\r\n\x1a\nnot a picture")
    write_cases(tmp_path, broken, IMAGE_CASE)

    assert run(bench, client, "--levels", "balanced") == 1

    report = saved(tmp_path)
    assert row(report, "broken", "balanced")["status"] == "failed"
    assert "not a readable" in row(report, "broken", "balanced")["error"]
    assert row(report, "pic", "balanced")["status"] == "ok"


@pytest.mark.parametrize(
    ("case", "problem"),
    [
        (("nolink", "web", "ftp://site.test/x", None), "the proxy recorded no web attachment"),
    ],
)
def test_a_row_without_proof_that_the_optimizer_ran_fails(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    tmp_path: Path,
    case: tuple,
    problem: str,
) -> None:
    write_cases(tmp_path, case)
    assert run(bench, client, "--levels", "balanced") == 1
    assert row(saved(tmp_path), "nolink", "balanced")["problems"] == [problem]


def test_an_estimated_before_fails_the_row_and_shows_no_saving(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_cases(tmp_path, IMAGE_CASE)
    fake["count"].side_effect = [failed(400, "too large"), counted(50)]

    assert run(bench, client, "--levels", "balanced") == 1

    result = row(saved(tmp_path), "pic", "balanced")
    assert result["status"] == "failed" and result["tokens_before_estimated"] is True
    assert (result["saved_tokens"], result["saved_pct"]) == (None, None)
    assert "Before is an estimate, not a real count" in result["problems"]
    assert "FAILED" in capsys.readouterr().out


def test_a_failed_after_count_fails_the_row(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_cases(tmp_path, IMAGE_CASE)
    fake["count"].side_effect = [counted(50), failed(500)]
    assert run(bench, client, "--levels", "balanced") == 1
    result = row(saved(tmp_path), "pic", "balanced")
    assert result["status"] == "failed" and "no After count" in result["problems"]


def test_a_failed_simple_count_does_not_fail_the_row(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    in_process: None,
    tmp_path: Path,
) -> None:
    write_cases(tmp_path, WEB_CASE)
    fake["count"].side_effect = [counted(500), counted(50), failed(500)]

    assert run(bench, client, "--levels", "balanced") == 0

    result = row(saved(tmp_path), "page", "balanced")
    assert (result["status"], result["tokens_simple"]) == ("ok", None)
    assert result["tokens_simple_note"].startswith("count failed")


def test_a_row_with_no_log_line_fails(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cases(tmp_path, IMAGE_CASE)
    monkeypatch.setattr(bench.Storage, "find_record", lambda self, request_id: None)
    assert run(bench, client, "--levels", "off") == 1
    assert "no matching line" in row(saved(tmp_path), "pic", "off")["error"]


def test_a_rejected_request_fails_the_row(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    long_id = "a" * 70  # makes a tag longer than the proxy accepts
    write_cases(tmp_path, (long_id, "image", "fixtures/pic.png", picture_bytes()))
    assert run(bench, client, "--levels", "off") == 1
    assert row(saved(tmp_path), long_id, "off")["error"].startswith("HTTP 400")


# --- never talking to anything that could cost money -----------------------------------------


@pytest.mark.parametrize(
    "address",
    [
        "https://api.anthropic.com",
        "http://api.anthropic.com",
        "http://127.0.0.1.example.com:8000",
        "http://127.0.0.1@example.com",
        "http://user:word@127.0.0.1:8000",
        "https://127.0.0.1:8000",
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:8000?to=example.com",
        "http://10.0.0.5:8000",
        "127.0.0.1:8000",
        "",
    ],
)
def test_only_a_proxy_on_this_computer_is_accepted(bench: ModuleType, address: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        bench.local_proxy_url(address)
    with pytest.raises(SystemExit):
        bench.parse_args(["--proxy", address])


@pytest.mark.parametrize(
    "address", ["http://127.0.0.1:8000", "http://localhost:9000/", "http://[::1]:8000"]
)
def test_local_addresses_are_accepted(bench: ModuleType, address: str) -> None:
    assert bench.parse_args(["--proxy", address]).proxy == address.rstrip("/")


def other_server(reply: httpx.Response | Exception, posts: list[httpx.Request]) -> httpx.Client:
    """A server that passes the health check but may not be the proxy."""

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        posts.append(request)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handle))


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (httpx.Response(200, json={"content": []}), "not a count-only reply"),
        (httpx.Response(200, text="hello"), "not a count-only reply"),
        (httpx.ConnectError("refused"), "cannot be reached"),
    ],
    ids=["a real answer", "not JSON", "gone"],
)
def test_the_run_stops_at_once_when_it_cannot_be_trusted(
    bench: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reply: httpx.Response | Exception,
    reason: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    write_cases(tmp_path, IMAGE_CASE, PDF_CASE)
    posts: list[httpx.Request] = []

    with other_server(reply, posts) as server:
        assert run(bench, server) == 1

    assert len(posts) == 1  # nothing more is sent
    assert posts[0].headers["x-proxy-count-only"] == "true"
    assert posts[0].headers["x-api-key"] == "dummy"
    report = saved(tmp_path)
    assert reason in report["stopped_early"] and report["results"] == []


def test_nothing_is_sent_when_the_health_check_fails(
    bench: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    write_cases(tmp_path, IMAGE_CASE)
    asked: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        return httpx.Response(404, json={"error": "no"})

    with httpx.Client(
        base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handle)
    ) as server:
        assert run(bench, server) == 1

    assert asked == ["/health"] and not (tmp_path / "reports").exists()


def test_the_real_client_ignores_system_proxies_and_redirects(
    bench: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[httpx.Client] = []

    def capture(client: httpx.Client, args: argparse.Namespace) -> int:
        made.append(client)
        return 0

    monkeypatch.setattr(bench, "benchmark", capture)
    assert bench.main([]) == 0
    assert made[0].trust_env is False and made[0].follow_redirects is False
    assert str(made[0].base_url) == "http://127.0.0.1:8000"


# --- refusing to start ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--cases", "pic,nope"], "unknown case: nope"),
        (["--levels", "off,extreme"], "levels must be chosen from"),
        (["--cases", "gone"], "Run `make fixtures`"),
    ],
)
def test_a_bad_choice_sends_nothing(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    message: str,
) -> None:
    write_cases(tmp_path, IMAGE_CASE, ("gone", "pdf", "fixtures/gone.pdf", None))
    assert run(bench, client, *argv) == 1
    assert message in capsys.readouterr().err
    assert not fake.calls


def test_the_real_manifest_loads(bench: ModuleType) -> None:
    cases = bench.load_cases(Path(__file__).parents[1] / "fixtures" / "manifest.toml")
    assert len(cases) == 12
    assert all(case.expected for case in cases)
    assert all(case.evidence for case in cases if case.kind == "web")  # full mode needs it
    assert [case.kind for case in cases].count("web") == 3


# --- from the run to the page ---------------------------------------------------------------


def test_the_report_builds_from_a_real_run(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    in_process: None,
    tmp_path: Path,
) -> None:
    write_cases(tmp_path, IMAGE_CASE, WEB_CASE)
    run(bench, client)
    build_report = importlib.import_module("build_report")

    assert build_report.main([]) == 0

    [page] = (tmp_path / "reports").glob("benchmark-*.html")
    html = page.read_text(encoding="utf-8")
    for result in saved(tmp_path)["results"]:
        if result["request_id"]:
            assert f'href="http://127.0.0.1:8000/_debug/{result["request_id"]}"' in html
    assert "raw HTML" in html and "simple Markdown" in html
