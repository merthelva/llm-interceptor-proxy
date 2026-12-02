"""Tests that caching advice is logged and shown, and counts only requests that really happened.

JS analogy: integration tests with `msw`, plus assertions on files written to a temp folder.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from test_cache_advice import MARK, SONNET, Clock, request
from test_pipeline import COUNT_ONLY, COUNT_URL, counted, records
from test_proxy_passthrough import URL, Chunks

from llm_interceptor_proxy.cache_advice import PrefixHistory
from llm_interceptor_proxy.models import RequestRecord

OK = {"content": [], "usage": {"input_tokens": 5200}}


@pytest.fixture
def fake() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.post(COUNT_URL, name="count").mock(return_value=counted(5200))
        router.post(URL, name="messages").respond(200, json=OK)
        yield router


@pytest.fixture
def clock(client: TestClient) -> Clock:
    clock = Clock()
    client.app.state.prefix_history = PrefixHistory(clock=clock)  # type: ignore[attr-defined]
    return clock


def send(client: TestClient, body: dict, **headers: str) -> int:
    return client.post("/v1/messages", json=body, headers=headers).status_code


def test_a_block_that_comes_back_is_advised_on_the_second_time(
    client: TestClient, fake: respx.MockRouter, clock: Clock, tmp_path: Path
) -> None:
    assert send(client, request("Question 0")) == 200
    clock.wait(10)
    assert send(client, request("Question 1")) == 200
    first, second = records(tmp_path)
    assert "cache_advice" in first, "the log line has no cache_advice field"
    assert first["cache_advice"] is None
    advice = second["cache_advice"]
    assert (advice["ttl"], advice["basis"], advice["sightings"]) == ("1h", "repeats", 2)
    assert "third use" in advice["message"]


def test_the_debug_page_shows_the_advice(
    client: TestClient, fake: respx.MockRouter, clock: Clock, tmp_path: Path
) -> None:
    send(client, request("Question 0"))
    clock.wait(10)
    send(client, request("Question 1"))
    second = records(tmp_path)[1]
    page = client.get(f"/_debug/{second['request_id']}")
    assert page.status_code == 200
    assert "cache_advice" in page.text and "third use" in page.text


def test_count_only_requests_are_not_sightings(
    client: TestClient, fake: respx.MockRouter, clock: Clock, tmp_path: Path
) -> None:
    # They never reach Anthropic, so nothing was cached and nothing came back.
    for number in range(2):
        assert send(client, request(f"Free {number}"), **COUNT_ONLY) == 200
        clock.wait(10)
    assert not fake["messages"].called
    send(client, request("Paid"))
    assert records(tmp_path)[-1]["cache_advice"] is None


def test_requests_that_got_an_error_are_not_sightings(
    client: TestClient, fake: respx.MockRouter, clock: Clock, tmp_path: Path
) -> None:
    fake["messages"].respond(500, json={"type": "error", "error": {"type": "api_error"}})
    for number in range(2):
        assert send(client, request(f"Failed {number}")) == 500
        clock.wait(10)
    fake["messages"].respond(200, json=OK)
    assert send(client, request("Worked")) == 200
    assert records(tmp_path)[-1]["cache_advice"] is None


def test_the_advice_adds_no_marker_and_changes_nothing_that_is_sent(
    client: TestClient, fake: respx.MockRouter, clock: Clock
) -> None:
    body = request("Question 0")
    send(client, body)
    clock.wait(10)
    send(client, body)
    sent = json.loads(fake["messages"].calls.last.request.content)
    assert sent == body and "cache_control" not in json.dumps(sent)


def test_a_failure_in_the_advice_never_fails_the_request(
    client: TestClient,
    fake: respx.MockRouter,
    clock: Clock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(body: dict, record: RequestRecord) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(client.app.state.prefix_history, "advise", broken)  # type: ignore[attr-defined]
    assert send(client, request()) == 200
    [record] = records(tmp_path)
    assert record["cache_advice"] is None
    assert any("cache advice" in error and "boom" in error for error in record["errors"])


def test_an_unknown_model_still_gets_advice_without_dollars(
    client: TestClient, fake: respx.MockRouter, clock: Clock, tmp_path: Path
) -> None:
    send(client, request("Question 0", model="claude-opus-5-5"))
    clock.wait(10)
    send(client, request("Question 1", model="claude-opus-5-5"))
    advice = records(tmp_path)[1]["cache_advice"]
    assert advice["ttl"] == "1h" and advice["saving_usd"] is None


def test_a_different_model_name_is_still_sonnet_for_prices(
    client: TestClient, fake: respx.MockRouter, clock: Clock, tmp_path: Path
) -> None:
    send(client, request("Question 0", model=SONNET))
    clock.wait(10)
    send(client, request("Question 1", model=SONNET))
    assert records(tmp_path)[1]["cache_advice"]["saving_usd"] < 0  # two uses: not repaid yet


def test_an_older_log_line_without_the_field_is_still_read() -> None:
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
    assert RequestRecord.model_validate(line).cache_advice is None


WROTE_5M = {
    "input_tokens": 12,
    "cache_creation_input_tokens": 5000,
    "cache_read_input_tokens": 0,
    "cache_creation": {"ephemeral_5m_input_tokens": 5000, "ephemeral_1h_input_tokens": 0},
}


def reply_with(fake: respx.MockRouter, usage: dict, stream: bool) -> None:
    """Make the fake Anthropic answer every request like this, as a stream or as one reply."""
    if stream:
        start = {"type": "message_start", "message": {"usage": usage}}
        sse = f"event: message_start\ndata: {json.dumps(start)}\n\n".encode()
        fake["messages"].mock(side_effect=lambda _: httpx.Response(200, stream=Chunks([sse])))
    else:
        fake["messages"].respond(200, json={"content": [], "usage": usage})


@pytest.mark.parametrize("stream", [False, True])
def test_the_replys_usage_reaches_the_advice_in_both_kinds_of_reply(
    client: TestClient, fake: respx.MockRouter, clock: Clock, tmp_path: Path, stream: bool
) -> None:
    # Two 5m writes and no read: the usage, not only the repeat, is what the advice rests on.
    reply_with(fake, WROTE_5M, stream)
    for number in range(2):
        assert send(client, {**request(f"Question {number}", mark=MARK), "stream": stream}) == 200
        clock.wait(10)
    advice = records(tmp_path)[1]["cache_advice"]
    assert advice is not None, "no advice was logged"
    assert (advice["basis"], advice["ttl"]) == ("usage", "1h")


@pytest.mark.parametrize("stream", [False, True])
def test_a_cache_that_is_read_gets_no_advice_in_both_kinds_of_reply(
    client: TestClient, fake: respx.MockRouter, clock: Clock, tmp_path: Path, stream: bool
) -> None:
    reading = {
        "input_tokens": 12,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 5000,
    }
    reply_with(fake, reading, stream)
    for number in range(3):
        send(client, {**request(f"Question {number}", mark=MARK), "stream": stream})
        clock.wait(3)
    assert [record["cache_advice"] for record in records(tmp_path)] == [None, None, None]
