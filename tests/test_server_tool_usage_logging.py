"""Tests that the request log keeps how often Anthropic's own tools ran, such as `web_fetch`.

These tools run at Anthropic, so the proxy never sees the fetch. A reply reports the count in
`usage.server_tool_use`; without it a request that fetched a page looks like one that did not.

JS analogy: integration tests with `msw`.
"""

from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from test_pipeline import COUNT_ONLY, COUNT_URL, counted, failed, records
from test_proxy_passthrough import BODY, URL
from test_stop_reason_logging import event, send, streamed

from llm_interceptor_proxy.models import RequestRecord

USAGE = {"input_tokens": 40, "output_tokens": 0}
FETCHED = {"web_fetch_requests": 1}


@pytest.fixture
def fake() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.post(COUNT_URL, name="count").mock(return_value=counted(100))
        router.post(URL, name="messages")
        yield router


def reply_with(server_tool_use: object) -> httpx.Response:
    """A normal reply shaped like Anthropic's, with a fetch result in its content."""
    return httpx.Response(
        200,
        json={
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_fetch",
                    "input": {"url": "https://example.com"},
                },
                {
                    "type": "web_fetch_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": {"type": "web_fetch_result", "url": "https://example.com"},
                },
                {"type": "text", "text": "Done."},
            ],
            "stop_reason": "end_turn",
            "usage": {**USAGE, "server_tool_use": server_tool_use},
        },
    )


def start(usage: dict = USAGE) -> bytes:
    return event("message_start", {"message": {"stop_reason": None, "usage": usage}})


def delta(usage: dict) -> bytes:
    return event("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": usage})


def logged(record: dict) -> object:
    """The field must be in the log line, even when its value is unknown."""
    assert "server_tool_use" in record, "the log line has no server_tool_use field"
    return record["server_tool_use"]


@pytest.mark.parametrize(
    "counts",
    [FETCHED, {"web_fetch_requests": 2, "web_search_requests": 3}, {"web_fetch_requests": 0}],
)
def test_server_tool_counts_of_a_normal_reply_are_logged(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, counts: dict
) -> None:
    reply = reply_with(counts)
    response, record = send(client, fake, tmp_path, reply)
    assert response.json() == reply.json()  # the reply itself is passed on unchanged
    assert logged(record) == counts


def test_server_tool_counts_do_not_change_the_input_total(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    _, record = send(client, fake, tmp_path, reply_with(FETCHED))
    assert record["actual_input_tokens"] == 40


def test_server_tool_counts_of_a_stream_are_logged(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    sse = start() + delta({"output_tokens": 5, "server_tool_use": FETCHED})
    response, record = send(client, fake, tmp_path, streamed(sse), stream=True)
    assert response.content == sse
    assert logged(record) == FETCHED


def test_counts_in_the_first_stream_event_are_logged(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    sse = start({**USAGE, "server_tool_use": FETCHED}) + delta({"output_tokens": 5})
    _, record = send(client, fake, tmp_path, streamed(sse), stream=True)
    assert logged(record) == FETCHED


def test_a_later_stream_total_replaces_the_earlier_one(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    sse = start({**USAGE, "server_tool_use": {"web_fetch_requests": 0}}) + delta(
        {"server_tool_use": {"web_fetch_requests": 2}}
    )
    _, record = send(client, fake, tmp_path, streamed(sse), stream=True)
    assert logged(record) == {"web_fetch_requests": 2}


def test_a_later_stream_event_without_counts_does_not_erase_them(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    sse = delta({"server_tool_use": FETCHED}) + delta({"output_tokens": 9})
    _, record = send(client, fake, tmp_path, streamed(start() + sse), stream=True)
    assert logged(record) == FETCHED


@pytest.mark.parametrize("stream", [False, True])
def test_a_reply_without_server_tools_has_no_counts(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, stream: bool
) -> None:
    if stream:
        reply = streamed(start(), delta({"output_tokens": 5}))
    else:
        reply = httpx.Response(200, json={"content": [], "stop_reason": "end_turn", "usage": USAGE})
    _, record = send(client, fake, tmp_path, reply, stream=stream)
    assert logged(record) is None


@pytest.mark.parametrize(
    ("odd", "kept"),
    [
        (None, None),
        ("1", None),
        ([1], None),
        ({}, None),
        ({"web_fetch_requests": "1"}, None),
        ({"web_fetch_requests": True}, None),  # True is an int in Python, but not a count
        ({"web_fetch_requests": -1}, None),
        ({"web_fetch_requests": 1.5}, None),
        ({"web_fetch_requests": 1, "web_search_requests": "2"}, {"web_fetch_requests": 1}),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_unusable_counts_are_left_out(
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    stream: bool,
    odd: object,
    kept: object,
) -> None:
    if stream:
        reply = streamed(start(), delta({"server_tool_use": odd}))
    else:
        reply = reply_with(odd)
    response, record = send(client, fake, tmp_path, reply, stream=stream)
    assert response.status_code == 200
    assert logged(record) == kept


def test_an_error_reply_has_no_counts(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    _, record = send(client, fake, tmp_path, failed(400))
    assert logged(record) is None


def test_a_count_only_request_has_no_counts(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    client.post("/v1/messages", json=BODY, headers=COUNT_ONLY)
    assert logged(records(tmp_path)[0]) is None


def test_an_older_log_line_without_the_field_still_reads(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    _, record = send(client, fake, tmp_path, reply_with(FETCHED))
    del record["server_tool_use"]
    assert RequestRecord.model_validate(record).server_tool_use is None


def test_the_debug_page_shows_the_counts(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    _, record = send(client, fake, tmp_path, reply_with({"web_fetch_requests": 4}))
    page = client.get(f"/_debug/{record['request_id']}")
    assert page.status_code == 200
    assert "server_tool_use" in page.text and "web_fetch_requests: 4" in page.text
