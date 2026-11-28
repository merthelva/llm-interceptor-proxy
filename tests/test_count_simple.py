"""Tests the optional third count: every web page as simple whole-page Markdown.

The fake counter gives each of the three versions its own number, so a mix-up between them
cannot pass. The numbers are invented and say nothing about real savings.

JS analogy: integration tests with `msw` returning a different reply per request body.
"""

# F811: pytest passes the imported fixtures in by argument name, which the linter reads as
# defining the name twice.
# ruff: noqa: F811

from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from test_pipeline import counted, failed, fake, records  # noqa: F401
from test_web_optimizer import URL, article, request, send, site  # noqa: F401

from llm_interceptor_proxy.optimizers import web_extract
from llm_interceptor_proxy.optimizers.web_fetch import FetchError

SIMPLE = {"X-Proxy-Count-Only": "true", "X-Proxy-Count-Simple": "true"}
BEFORE_TOKENS, SIMPLE_TOKENS, AFTER_TOKENS = 5000, 900, 300


def version_of(body: str) -> str:
    """Raw HTML keeps its tags, simple Markdown keeps only the footer's words, and the
    optimized page drops the footer altogether."""
    if "<footer>" in body:
        return "before"
    return "simple" if "Copyright footer text" in body else "after"


def by_version(**replies: httpx.Response):
    answers = {
        "before": counted(BEFORE_TOKENS),
        "simple": counted(SIMPLE_TOKENS),
        "after": counted(AFTER_TOKENS),
        **replies,
    }

    def reply(call: httpx.Request) -> httpx.Response:
        return answers[version_of(call.content.decode())]

    return reply


def counted_versions(fake: respx.MockRouter) -> dict[str, str]:
    return {
        version_of(call.request.content.decode()): call.request.content.decode()
        for call in fake["count"].calls
    }


@pytest.mark.parametrize(
    "headers",
    [
        {"X-Proxy-Count-Simple": "true"},
        {"X-Proxy-Count-Simple": "true", "X-Proxy-Count-Only": "false"},
        {"X-Proxy-Count-Simple": "yes", "X-Proxy-Count-Only": "true"},
    ],
    ids=["without count-only", "count-only false", "bad value"],
)
def test_the_header_is_refused_unless_nothing_will_be_forwarded(
    client: TestClient, fake: respx.MockRouter, site: dict, headers: dict
) -> None:
    response = client.post(
        "/v1/messages", json=request(), headers={"X-Optimize-Web": "true", **headers}
    )
    assert response.status_code == 400
    assert response.json()["error"]["message"].startswith("X-Proxy-Count-Simple:")
    assert not fake.calls and site["asked"] == []


def test_three_versions_are_counted_from_one_download(
    client: TestClient, fake: respx.MockRouter, site: dict, in_process: None, tmp_path: Path
) -> None:
    fake["count"].mock(side_effect=by_version())

    reply = send(client, request(), **SIMPLE).json()

    assert site["asked"] == [URL]
    assert len(fake["count"].calls) == 3 and not fake["messages"].calls
    assert (reply["tokens_before"], reply["tokens_after"]) == (BEFORE_TOKENS, AFTER_TOKENS)
    assert (reply["tokens_simple"], reply["tokens_simple_note"]) == (SIMPLE_TOKENS, None)
    # The saving is still Before against After.
    assert reply["saved_tokens"] == BEFORE_TOKENS - AFTER_TOKENS
    simple = counted_versions(fake)["simple"]
    assert "trackingCode" not in simple and "[About](" in simple  # converted, links kept
    assert f"Read {URL} please" in simple  # the user's own message is in it too
    record = records(tmp_path)[-1]
    assert record["tokens_simple"] == SIMPLE_TOKENS and record["errors"] == []


def test_without_the_header_nothing_changes(
    client: TestClient, fake: respx.MockRouter, site: dict, in_process: None
) -> None:
    reply = send(client, request(), **{"X-Proxy-Count-Only": "true"}).json()
    assert len(fake["count"].calls) == 2
    assert "tokens_simple" not in reply and "tokens_simple_note" not in reply


def test_the_simple_page_is_never_cut(
    client: TestClient, fake: respx.MockRouter, site: dict, in_process: None, tmp_path: Path
) -> None:
    last = "<p>The very last sentence of this long page.</p>"
    site[URL] = ("text/html", article(last, paragraphs=300))
    fake["count"].mock(side_effect=by_version())

    send(client, request(), **SIMPLE, **{"X-Optimize-Level": "aggressive"})

    versions = counted_versions(fake)
    assert "truncated by proxy" in versions["after"]
    assert "truncated by proxy" not in versions["simple"]
    assert "The very last sentence" in versions["simple"]


def test_a_failed_third_count_leaves_the_other_two_usable(
    client: TestClient, fake: respx.MockRouter, site: dict, in_process: None, tmp_path: Path
) -> None:
    fake["count"].mock(side_effect=by_version(simple=failed(500, "counter broke")))

    reply = send(client, request(), **SIMPLE).json()

    assert reply["tokens_simple"] is None
    assert reply["tokens_simple_note"].startswith("count failed:")
    assert "counter broke" in reply["tokens_simple_note"]
    assert (reply["tokens_before"], reply["tokens_after"]) == (BEFORE_TOKENS, AFTER_TOKENS)
    assert reply["tokens_before_estimated"] is False and reply["saved_pct"] is not None
    assert records(tmp_path)[-1]["errors"] == []


@pytest.mark.parametrize(
    ("second", "reason"),
    [
        (FetchError("HTTP 500"), "web2: the page added nothing"),
        (("application/zip", b"PK"), "web2: the page added nothing"),
        (("application/pdf", b"%PDF-1.4 broken"), "web2: a linked PDF"),
    ],
    ids=["failed download", "unsupported type", "linked PDF"],
)
def test_one_page_without_a_simple_version_means_no_number_at_all(
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    in_process: None,
    second: object,
    reason: str,
) -> None:
    other = "https://site.test/other"
    site[other] = second
    fake["count"].mock(side_effect=by_version())

    reply = send(client, request(f"{URL} {other}"), **SIMPLE).json()

    assert reply["tokens_simple"] is None
    assert reason in reply["tokens_simple_note"]
    assert "simple" not in counted_versions(fake)


def test_a_page_that_cannot_be_converted_gets_no_number(
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    in_process: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(body: bytes, charset: str) -> str:
        raise RuntimeError("converter broke")

    monkeypatch.setattr(web_extract, "_convert_whole_page", broken)
    fake["count"].mock(side_effect=by_version())

    reply = send(client, request(), **SIMPLE).json()

    assert reply["tokens_simple"] is None
    assert "could not be converted" in reply["tokens_simple_note"]
    assert len(fake["count"].calls) == 2


@pytest.mark.parametrize(
    "extra", [{"X-Optimize-Level": "off"}, {"X-Optimize-Web": "false"}], ids=["off", "no web"]
)
def test_with_no_web_page_there_is_no_number(
    client: TestClient, fake: respx.MockRouter, site: dict, extra: dict
) -> None:
    headers = {"X-Optimize-Web": "true", **SIMPLE, **extra}
    reply = client.post("/v1/messages", json=request(), headers=headers).json()
    assert reply["tokens_simple"] is None
    assert reply["tokens_simple_note"] == "no web page was added to this request"


def test_plain_text_is_its_own_simple_version(
    client: TestClient, fake: respx.MockRouter, site: dict, in_process: None
) -> None:
    site[URL] = ("text/plain", b"Just some plain words.")
    fake["count"].mock(return_value=counted(50))

    reply = send(client, request(), **SIMPLE).json()

    assert reply["tokens_simple"] == 50
    bodies = [call.request.content for call in fake["count"].calls]
    # Before and simple are the same text; they are the first and the last count.
    assert len(bodies) == 3 and bodies[2] in bodies[:2]


def test_the_debug_page_shows_the_third_count(
    client: TestClient, fake: respx.MockRouter, site: dict, in_process: None
) -> None:
    fake["count"].mock(side_effect=by_version())
    request_id = send(client, request(), **SIMPLE).json()["request_id"]
    page = client.get(f"/_debug/{request_id}").text
    assert "tokens_simple (whole page as simple Markdown)" in page and str(SIMPLE_TOKENS) in page
