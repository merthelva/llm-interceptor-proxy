"""Tests that the request log keeps all input usage when prompt caching is involved, and
splits cache writes by how long the cache lasts.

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


# --- 5-minute and 1-hour cache writes --------------------------------------------------
# They have different prices. The two numbers are parts of cache_creation_input_tokens.

SPLIT = {"ephemeral_5m_input_tokens": 148, "ephemeral_1h_input_tokens": 100}
WITH_SPLIT = {**CACHED, "cache_creation": SPLIT}


def logged_split(record: dict) -> tuple:
    """Both fields must be in the log line, even when their values are unknown."""
    names = ("cache_creation_5m_input_tokens", "cache_creation_1h_input_tokens")
    assert all(name in record for name in names), "the log line has no cache lifetime fields"
    return tuple(record[name] for name in names)


@pytest.mark.parametrize("stream", [False, True])
def test_cache_writes_are_logged_by_lifetime_without_being_counted_twice(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, stream: bool
) -> None:
    record = send(client, fake, tmp_path, stream, WITH_SPLIT)
    assert logged_split(record) == (148, 100)
    assert record["cache_creation_input_tokens"] == 248
    assert record["actual_input_tokens"] == 2060


def test_the_split_is_kept_when_later_stream_totals_agree_with_it(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    # The later event repeats the totals and, as in the API, has no split.
    record = send(client, fake, tmp_path, True, WITH_SPLIT, final_usage=CACHED)
    assert logged_split(record) == (148, 100)


def test_a_split_that_later_stream_totals_outgrow_is_unknown(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    final = {**CACHED, "cache_creation_input_tokens": 900}
    record = send(client, fake, tmp_path, True, WITH_SPLIT, final_usage=final)
    assert logged_split(record) == (None, None)
    assert record["cache_creation_input_tokens"] == 900


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "breakdown",
    [
        None,  # not reported
        "odd",
        {"ephemeral_5m_input_tokens": 248},  # one part is missing
        {"ephemeral_5m_input_tokens": "148", "ephemeral_1h_input_tokens": 100},
        {"ephemeral_5m_input_tokens": 1, "ephemeral_1h_input_tokens": 2},  # not 248 together
    ],
)
def test_a_split_that_cannot_be_trusted_is_unknown(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, stream: bool, breakdown: object
) -> None:
    usage = CACHED if breakdown is None else {**CACHED, "cache_creation": breakdown}
    record = send(client, fake, tmp_path, stream, usage)
    assert logged_split(record) == (None, None)
    assert record["cache_creation_input_tokens"] == 248  # the total is still logged
    assert record["actual_input_tokens"] == 2060


@pytest.mark.parametrize("stream", [False, True])
def test_no_cache_writes_are_logged_as_zero(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, stream: bool
) -> None:
    usage = {
        "input_tokens": 40,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
    }
    record = send(client, fake, tmp_path, stream, usage)
    assert logged_split(record) == (0, 0)
