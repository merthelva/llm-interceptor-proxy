"""Tests that the request log keeps why a reply stopped.

A refusal arrives as HTTP 200, so without this it looks like any other answered request.

JS analogy: integration tests with `msw`.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from test_pipeline import COUNT_ONLY, COUNT_URL, counted, failed, records
from test_proxy_passthrough import BODY, URL, Chunks

USAGE = {"input_tokens": 40, "output_tokens": 0}


@pytest.fixture
def fake() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.post(COUNT_URL, name="count").mock(return_value=counted(100))
        router.post(URL, name="messages")
        yield router


def event(name: str, data: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n".encode()


START = event("message_start", {"message": {"stop_reason": None, "usage": USAGE}})


def ending(reason: object) -> bytes:
    """The stream event that says why the reply stopped."""
    return event("message_delta", {"delta": {"stop_reason": reason}, "usage": {}})


def logged_reason(record: dict) -> object:
    """The field must be in the log line, even when its value is unknown."""
    assert "stop_reason" in record, "the log line has no stop_reason field"
    return record["stop_reason"]


def send(
    client: TestClient,
    fake: respx.MockRouter,
    root: Path,
    reply: httpx.Response,
    stream: bool = False,
) -> tuple[Any, dict]:  # the test client's own response type
    fake["messages"].mock(return_value=reply)
    response = client.post("/v1/messages", json={**BODY, "stream": stream})
    [record] = records(root)
    return response, record


def streamed(*events: bytes) -> httpx.Response:
    return httpx.Response(200, stream=Chunks([b"".join(events)]))


@pytest.mark.parametrize("reason", ["end_turn", "max_tokens", "refusal", "tool_use"])
def test_stop_reason_of_a_normal_reply_is_logged(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, reason: str
) -> None:
    body = {"content": [], "stop_reason": reason, "usage": USAGE}
    response, record = send(client, fake, tmp_path, httpx.Response(200, json=body))
    assert response.json() == body  # the reply itself is passed on unchanged
    assert logged_reason(record) == reason


@pytest.mark.parametrize("reason", ["end_turn", "refusal"])
def test_stop_reason_of_a_stream_is_logged(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, reason: str
) -> None:
    sse = START + ending(reason)
    response, record = send(client, fake, tmp_path, streamed(sse), stream=True)
    assert response.content == sse
    assert logged_reason(record) == reason


def test_a_later_event_without_a_reason_does_not_erase_it(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    usage_only = event("message_delta", {"delta": {"stop_reason": None}, "usage": {}})
    _, record = send(
        client, fake, tmp_path, streamed(START, ending("refusal"), usage_only), stream=True
    )
    assert logged_reason(record) == "refusal"


def test_a_stream_that_ends_early_has_no_reason(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    _, record = send(client, fake, tmp_path, streamed(START), stream=True)
    assert logged_reason(record) is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("odd", [None, 7, ["refusal"]])
def test_a_missing_or_unusable_reason_is_unknown(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, stream: bool, odd: object
) -> None:
    if stream:
        reply = streamed(START, ending(odd))
    else:
        reply = httpx.Response(200, json={"content": [], "stop_reason": odd, "usage": USAGE})
    response, record = send(client, fake, tmp_path, reply, stream=stream)
    assert response.status_code == 200
    assert logged_reason(record) is None


def test_an_error_reply_has_no_reason(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    _, record = send(client, fake, tmp_path, failed(400))
    assert logged_reason(record) is None


def test_a_count_only_request_has_no_reason(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    client.post("/v1/messages", json=BODY, headers=COUNT_ONLY)
    assert logged_reason(records(tmp_path)[0]) is None


def test_the_debug_page_shows_the_stop_reason(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    body = {"content": [], "stop_reason": "refusal", "usage": USAGE}
    _, record = send(client, fake, tmp_path, httpx.Response(200, json=body))
    page = client.get(f"/_debug/{record['request_id']}")
    assert page.status_code == 200
    assert "stop_reason" in page.text and "refusal" in page.text
