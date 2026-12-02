"""Tests that a cache lookback warning is logged and shown, with a fake Anthropic.

The requests follow the paid test of 2026-12-01: a long system text with one marker, then a
12-page PDF (25 blocks once converted) and a question with a marker at the end.

JS analogy: integration tests with `msw`, plus assertions on files written to a temp folder.
"""

import base64
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen.canvas import Canvas
from test_pipeline import COUNT_ONLY, COUNT_URL, counted, records
from test_proxy_passthrough import URL

MARK = {"type": "ephemeral", "ttl": "5m"}


def figure_pdf(pages: int) -> bytes:
    """A short paragraph and a small picture on each page: each becomes text plus a picture."""
    out = io.BytesIO()
    canvas = Canvas(out, pagesize=A4, invariant=1)
    for number in range(1, pages + 1):
        canvas.setFont("Helvetica", 11)
        top = 700
        words = f"Delivery report, part {number}. The goods arrive on Monday and are counted."
        for line in simpleSplit(words, "Helvetica", 11, A4[0] - 144):
            canvas.drawString(72, top, line)
            top -= 15
        picture = Image.new("RGB", (220, 220), "white")
        ImageDraw.Draw(picture).rectangle((30, 30, 190, 190), fill=(40, 90, 160))
        canvas.drawImage(ImageReader(picture), 72, 250, width=110, height=110)
        canvas.showPage()
    canvas.save()
    return out.getvalue()


def request(pages: int, second_marker: bool = False) -> dict:
    stable = {"type": "text", "text": "A sample handbook."} | (
        {"cache_control": MARK} if second_marker else {}
    )
    pdf = {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": base64.b64encode(figure_pdf(pages)).decode("ascii"),
        },
    }
    question = {"type": "text", "text": "What is the shelf code?", "cache_control": MARK}
    return {
        "model": "claude-haiku-5-5",
        "max_tokens": 16,
        "system": [stable],
        "messages": [
            {"role": "user", "content": "In one sentence, what is this about?"},
            {"role": "assistant", "content": "Deliveries."},
            {"role": "user", "content": [pdf, question]},
        ],
    }


@pytest.fixture
def fake() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.post(COUNT_URL, name="count").mock(return_value=counted(100))
        router.post(URL, name="messages").respond(
            200, json={"content": [], "usage": {"input_tokens": 5}}
        )
        yield router


def send(client: TestClient, body: dict, **headers: str) -> dict:
    response = client.post("/v1/messages", json=body, headers=headers)
    assert response.status_code == 200
    return response.json()


def warning_of(root: Path) -> Any:
    [record] = records(root)
    assert "cache_warning" in record, "the log line has no cache_warning field"
    return record["cache_warning"]


def forwarded(fake: respx.MockRouter) -> dict:
    return json.loads(fake["messages"].calls.last.request.content)


@pytest.mark.usefixtures("in_process")
def test_the_paid_case_with_one_marker_warns(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    send(client, request(12))
    assert len(forwarded(fake)["messages"][-1]["content"]) == 26  # the precondition
    warning = warning_of(tmp_path)
    assert warning is not None
    assert (warning["level"], warning["lost_point"], warning["kept_point"]) == (
        "all",
        "end of messages[0]",
        None,
    )
    assert "may" in warning["message"]


@pytest.mark.usefixtures("in_process")
def test_the_paid_case_with_a_second_marker_warns_less(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    send(client, request(12, second_marker=True))
    warning = warning_of(tmp_path)
    assert warning is not None
    assert (warning["level"], warning["kept_point"]) == ("recent", "system")


@pytest.mark.usefixtures("in_process")
def test_a_small_pdf_does_not_warn(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    send(client, request(5))
    assert len(forwarded(fake)["messages"][-1]["content"]) == 12
    assert warning_of(tmp_path) is None


@pytest.mark.usefixtures("in_process")
def test_nothing_is_changed_at_level_off(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    send(client, request(12), **{"X-Optimize-Level": "off"})
    assert warning_of(tmp_path) is None


@pytest.mark.usefixtures("in_process")
def test_a_count_only_request_warns_too(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    send(client, request(12), **COUNT_ONLY)
    warning = warning_of(tmp_path)
    assert warning is not None and warning["level"] == "all"
    assert not fake["messages"].called


@pytest.mark.usefixtures("in_process")
def test_the_warning_adds_no_marker_and_changes_nothing_that_is_sent(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    body = request(12)
    send(client, body)
    sent = forwarded(fake)
    markers = [
        b
        for m in sent["messages"]
        if isinstance(m["content"], list)
        for b in m["content"]
        if "cache_control" in b
    ]
    assert len(markers) == 1 and sent["system"] == body["system"]
    assert set(sent) == set(body)  # no field was added to the request


@pytest.mark.usefixtures("in_process")
def test_a_failure_in_the_check_never_fails_the_request(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(original: dict, optimized: dict) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr("llm_interceptor_proxy.pipeline.find_cache_warning", broken)
    send(client, request(5))
    [record] = records(tmp_path)
    assert record["cache_warning"] is None
    assert any("cache warning" in error and "boom" in error for error in record["errors"])


@pytest.mark.usefixtures("in_process")
def test_the_debug_page_shows_the_warning(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    send(client, request(12))
    [record] = records(tmp_path)
    page = client.get(f"/_debug/{record['request_id']}")
    assert page.status_code == 200
    assert "cache_warning" in page.text and "end of messages[0]" in page.text


def test_an_older_log_line_without_the_field_is_still_read() -> None:
    from llm_interceptor_proxy.models import RequestRecord

    line = {
        "request_id": "r",
        "timestamp": "t",
        "tag": None,
        "model": "m",
        "stream": False,
        "count_only": False,
        "policy": {},
        "tokens_before": None,
        "tokens_after": None,
        "tokens_before_estimated": False,
        "saved_tokens": None,
        "saved_pct": None,
        "actual_input_tokens": None,
        "upstream_status": None,
        "timings_ms": {},
        "decisions": [],
        "errors": [],
    }
    assert RequestRecord.model_validate(line).cache_warning is None  # type: ignore[attr-defined]


def test_a_reply_is_not_affected(client: TestClient, fake: respx.MockRouter) -> None:
    reply = httpx.Response(200, json={"content": [], "usage": {"input_tokens": 5}})
    fake["messages"].mock(return_value=reply)
    body = {
        "model": "claude-haiku-5-5",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert send(client, body) == {"content": [], "usage": {"input_tokens": 5}}
