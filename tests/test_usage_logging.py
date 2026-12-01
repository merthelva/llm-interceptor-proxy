"""Tests that the request log keeps all input usage when prompt caching is involved.

With caching, Anthropic splits input into three numbers. `usage.input_tokens` is only the
part that was neither written to the cache nor read from it.

JS analogy: integration tests with `msw`.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from test_pipeline import COUNT_URL, counted, records
from test_proxy_passthrough import BODY, URL, Chunks

CACHED = {"input_tokens": 12, "cache_creation_input_tokens": 248, "cache_read_input_tokens": 1800}


def expected_actual_input_tokens(usage: dict) -> int:
    """What the log's `actual_input_tokens` should hold for a reply with this `usage`."""
    # The whole input, so it can be compared with the free counts, which ignore caching.
    # It is not a cost figure: the three kinds of token have different prices.
    return (
        usage["input_tokens"]
        + usage.get("cache_creation_input_tokens", 0)
        + usage.get("cache_read_input_tokens", 0)
    )


@pytest.fixture
def fake() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.post(COUNT_URL, name="count").mock(return_value=counted(100))
        router.post(URL, name="messages")
        yield router


def event(name: str, data: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n".encode()


def send(
    client: TestClient,
    fake: respx.MockRouter,
    root: Path,
    stream: bool,
    usage: dict,
    final_usage: dict | None = None,
) -> dict:
    """Send one request, fake Anthropic's reply, and return the line that was logged.

    In a stream, input usage arrives first, in `message_start`. A later `message_delta`
    holds running totals, which `final_usage` stands for.
    """
    if stream:
        sse = event("message_start", {"message": {"usage": usage}})
        sse += event("message_delta", {"usage": final_usage or {"output_tokens": 5}})
        fake["messages"].mock(return_value=httpx.Response(200, stream=Chunks([sse])))
    else:
        fake["messages"].respond(200, json={"content": [], "usage": usage})
    response = client.post("/v1/messages", json={**BODY, "stream": stream})
    assert response.status_code == 200
    [record] = records(root)
    return record


@pytest.mark.parametrize("stream", [False, True])
def test_cache_tokens_are_logged(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, stream: bool
) -> None:
    record = send(client, fake, tmp_path, stream, CACHED)
    assert record.get("cache_creation_input_tokens") == 248
    assert record.get("cache_read_input_tokens") == 1800


@pytest.mark.parametrize("stream", [False, True])
def test_cache_tokens_the_reply_does_not_report_are_unknown_not_zero(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, stream: bool
) -> None:
    record = send(client, fake, tmp_path, stream, {"input_tokens": 40})
    assert "cache_creation_input_tokens" in record and "cache_read_input_tokens" in record
    assert record["cache_creation_input_tokens"] is None
    assert record["cache_read_input_tokens"] is None


def test_later_stream_totals_replace_the_first_ones(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    first = {"input_tokens": 12, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    record = send(client, fake, tmp_path, True, first, final_usage=CACHED)
    assert record.get("cache_creation_input_tokens") == 248
    assert record.get("cache_read_input_tokens") == 1800


@pytest.mark.parametrize("stream", [False, True])
def test_actual_input_tokens_with_caching(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, stream: bool
) -> None:
    record = send(client, fake, tmp_path, stream, CACHED)
    assert record["actual_input_tokens"] == expected_actual_input_tokens(CACHED)
