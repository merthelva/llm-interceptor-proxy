"""Tests for counting, the request log, debug files and count-only mode, with a fake Anthropic.

JS analogy: integration tests with `msw`, plus assertions on files written to a temp folder.
"""

import base64
import json
import re
from collections.abc import Iterator
from pathlib import Path

import anyio
import httpx
import pytest
import respx
from conftest import TEST_KEY
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect
from starlette.responses import Response
from test_proxy_passthrough import BODY, URL, Chunks

from llm_interceptor_proxy.job_process import JobRunner
from llm_interceptor_proxy.pipeline import handle_messages
from llm_interceptor_proxy.policy import AppConfig, GeneralConfig, build_policy
from llm_interceptor_proxy.providers.anthropic import AnthropicAdapter
from llm_interceptor_proxy.storage import Storage

COUNT_URL = "https://api.anthropic.com/v1/messages/count_tokens"
COUNT_ONLY = {"X-Proxy-Count-Only": "true"}
PIXELS = b"\x89PNG not really an image"
ENCODED = base64.b64encode(PIXELS).decode("ascii")
SSE = (
    b"event: message_start\n"
    b'data: {"type":"message_start","message":{"usage":{"input_tokens":321}}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


def counted(tokens: int) -> httpx.Response:
    return httpx.Response(200, json={"input_tokens": tokens})


def failed(status: int = 400, message: str = "bad request", **headers: str) -> httpx.Response:
    error = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    return httpx.Response(status, json=error, headers=headers)


@pytest.fixture
def fake() -> Iterator[respx.MockRouter]:
    """A fake Anthropic. `assert_all_called=False`: some tests prove a route stays unused."""
    with respx.mock(assert_all_called=False) as router:
        router.post(COUNT_URL, name="count").mock(return_value=counted(100))
        router.post(URL, name="messages").respond(
            200, json={"content": [], "usage": {"input_tokens": 99}}
        )
        yield router


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Records retry waits instead of really waiting."""
    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("llm_interceptor_proxy.providers.anthropic.sleep", fake_sleep)
    return waits


def records(root: Path) -> list[dict]:
    lines = (root / "logs" / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def paths_called(fake: respx.MockRouter) -> list[str]:
    return [call.request.url.path for call in fake.calls]


# --- count-only: the money guard -------------------------------------------------------


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("level", ["off", "balanced", "aggressive"])
@pytest.mark.parametrize(
    "outcome",
    [counted(100), failed(400), failed(429, **{"retry-after": "0"}), failed(500)],
    ids=["ok", "400", "429", "500"],
)
def test_count_only_never_calls_messages(
    client: TestClient,
    fake: respx.MockRouter,
    sleeps: list[float],
    stream: bool,
    level: str,
    outcome: httpx.Response,
) -> None:
    fake["count"].mock(return_value=outcome)
    response = client.post(
        "/v1/messages",
        json={**BODY, "stream": stream},
        headers={**COUNT_ONLY, "X-Optimize-Level": level},
    )
    assert response.status_code == 200
    assert response.json()["proxy_count_only"] is True
    assert not fake["messages"].called
    assert set(paths_called(fake)) == {"/v1/messages/count_tokens"}


def test_count_only_never_calls_messages_when_counting_is_unreachable_or_disabled(
    client: TestClient, fake: respx.MockRouter
) -> None:
    fake["count"].mock(side_effect=httpx.ConnectError("no route"))
    assert client.post("/v1/messages", json=BODY, headers=COUNT_ONLY).status_code == 200

    client.app.state.config = AppConfig(general=GeneralConfig(count_tokens=False))  # type: ignore[attr-defined]
    response = client.post("/v1/messages", json=BODY, headers=COUNT_ONLY)
    assert response.json()["tokens_before"] is None
    assert response.headers["X-Proxy-Tokens-Before"] == "unknown"
    assert not fake["messages"].called


def test_count_only_response_shape_and_headers(client: TestClient, fake: respx.MockRouter) -> None:
    response = client.post("/v1/messages", json=BODY, headers=COUNT_ONLY)
    data = response.json()
    request_id = data["request_id"]
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", request_id)
    assert data == {
        "proxy_count_only": True,
        "request_id": request_id,
        "tokens_before": 100,
        "tokens_after": 100,
        "tokens_before_estimated": False,
        "saved_tokens": 0,
        "saved_pct": 0.0,
        "debug_url": f"http://127.0.0.1:8000/_debug/{request_id}",
    }
    assert response.headers["X-Proxy-Request-Id"] == request_id
    assert response.headers["X-Proxy-Tokens-Before"] == "100"
    assert response.headers["X-Proxy-Tokens-After"] == "100"
    assert response.headers["X-Proxy-Saved-Pct"] == "0.0"
    assert response.headers["X-Proxy-Debug-Url"] == data["debug_url"]


def test_saved_values_come_from_the_two_counts(client: TestClient, fake: respx.MockRouter) -> None:
    fake["count"].mock(side_effect=[counted(4791), counted(1540)])  # before, then after
    response = client.post("/v1/messages", json=BODY, headers=COUNT_ONLY)
    assert response.json()["saved_tokens"] == 3251
    assert response.headers["X-Proxy-Saved-Pct"] == "67.9"


# --- what is sent to the counting endpoint ---------------------------------------------


def test_count_body_and_headers(client: TestClient, fake: respx.MockRouter) -> None:
    counted_fields = {
        "model": "claude-sonnet-5-5",  # the client's model must not be replaced
        "messages": BODY["messages"],
        "system": "s",
        "tools": [],
        "tool_choice": {"type": "auto"},
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low"},
    }
    body = {**counted_fields, "max_tokens": 5, "temperature": 1, "stream": False}
    client.post(
        "/v1/messages",
        json=body,
        headers={"anthropic-beta": "b", "x-api-key": "dummy", "X-Proxy-Tag": "t"},
    )
    assert len(fake["count"].calls) == 2
    for call in fake["count"].calls:
        assert json.loads(call.request.content) == counted_fields
        assert call.request.headers["x-api-key"] == TEST_KEY
        assert call.request.headers["anthropic-beta"] == "b"
        assert "x-proxy-tag" not in call.request.headers
    assert json.loads(fake["messages"].calls.last.request.content) == body


def test_absent_fields_are_not_added_to_the_count_body(
    client: TestClient, fake: respx.MockRouter
) -> None:
    client.post("/v1/messages", json=BODY, headers=COUNT_ONLY)
    sent = json.loads(fake["count"].calls.last.request.content)
    assert set(sent) == {"model", "messages"}


@pytest.mark.parametrize(("level", "calls"), [("off", 1), ("balanced", 2)])
def test_level_off_counts_once(
    client: TestClient, fake: respx.MockRouter, level: str, calls: int
) -> None:
    response = client.post(
        "/v1/messages", json=BODY, headers={**COUNT_ONLY, "X-Optimize-Level": level}
    )
    assert len(fake["count"].calls) == calls
    assert response.json()["tokens_before"] == response.json()["tokens_after"] == 100


# --- retries and failures --------------------------------------------------------------


@pytest.mark.parametrize(
    ("retry_after", "wait"),
    [("7", 7.0), (None, 2.0), ("soon", 2.0), ("-1", 2.0), ("inf", 2.0), ("nan", 2.0)],
)
def test_429_is_retried_once_after_retry_after(
    client: TestClient,
    fake: respx.MockRouter,
    sleeps: list[float],
    retry_after: str | None,
    wait: float,
) -> None:
    limited = failed(429, **({"retry-after": retry_after} if retry_after else {}))
    fake["count"].mock(side_effect=[limited, counted(50)])
    response = client.post(
        "/v1/messages", json=BODY, headers={**COUNT_ONLY, "X-Optimize-Level": "off"}
    )
    assert response.json()["tokens_before"] == 50
    assert sleeps == [wait]
    assert len(fake["count"].calls) == 2


def test_a_second_429_gives_up(
    client: TestClient, fake: respx.MockRouter, sleeps: list[float]
) -> None:
    fake["count"].mock(return_value=failed(429, "slow down"))
    response = client.post(
        "/v1/messages", json=BODY, headers={**COUNT_ONLY, "X-Optimize-Level": "off"}
    )
    assert response.json()["tokens_after"] is None
    assert len(fake["count"].calls) == 2
    assert len(sleeps) == 1


@pytest.mark.parametrize(
    "broken",
    [
        failed(400),
        failed(500),
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"input_tokens": "12"}),
        httpx.Response(200, json=[1]),
    ],
    ids=["400", "500", "not-json", "no-field", "text-number", "list"],
)
def test_count_failure_gives_unknown_headers_and_still_forwards(
    client: TestClient, fake: respx.MockRouter, broken: httpx.Response
) -> None:
    fake["count"].mock(return_value=broken)
    response = client.post("/v1/messages", json=BODY)
    assert response.status_code == 200
    assert fake["messages"].called
    for name in ("Tokens-Before", "Tokens-After", "Saved-Pct"):
        assert response.headers[f"X-Proxy-{name}"] == "unknown"


def test_estimated_before_never_produces_a_saving(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    """Only the original's count fails. Comparing an estimate with a real count would lie."""
    fake["count"].mock(side_effect=[failed(500), counted(40)])
    response = client.post("/v1/messages", json=BODY, headers=COUNT_ONLY)
    data = response.json()
    assert data["tokens_before"] == round(len(json.dumps(BODY)) / 4)
    assert data["tokens_before_estimated"] is True
    assert data["tokens_after"] == 40
    assert data["saved_tokens"] is None and data["saved_pct"] is None
    assert response.headers["X-Proxy-Tokens-Before"] == "unknown"
    assert response.headers["X-Proxy-Tokens-After"] == "40"
    assert response.headers["X-Proxy-Saved-Pct"] == "unknown"
    assert records(tmp_path)[0]["tokens_before"] == data["tokens_before"]


def test_failed_after_count_has_no_saving(client: TestClient, fake: respx.MockRouter) -> None:
    fake["count"].mock(side_effect=[counted(40), failed(500)])
    response = client.post("/v1/messages", json=BODY, headers=COUNT_ONLY)
    data = response.json()
    assert data["tokens_before"] == 40 and data["tokens_before_estimated"] is False
    assert data["tokens_after"] is None and data["saved_pct"] is None


@pytest.mark.parametrize(
    "outcome",
    [
        failed(401, f"invalid key {TEST_KEY}"),
        httpx.ConnectError(f"proxy refused {TEST_KEY}"),
        httpx.LocalProtocolError(f"Illegal header value b'{TEST_KEY}'"),
        RuntimeError(f"surprise {TEST_KEY}"),
    ],
    ids=["http", "network", "protocol", "unexpected"],
)
def test_count_failure_reason_is_logged_without_the_key(
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    outcome: httpx.Response | Exception,
) -> None:
    if isinstance(outcome, httpx.Response):
        fake["count"].mock(return_value=outcome)
    else:
        fake["count"].mock(side_effect=outcome)
    response = client.post("/v1/messages", json=BODY, headers=COUNT_ONLY)
    assert response.status_code == 200
    assert records(tmp_path)[0]["errors"]
    written = [p.read_text(encoding="utf-8") for p in tmp_path.rglob("*.json*")]
    assert written and not any(TEST_KEY in text for text in written)
    assert TEST_KEY not in response.text


# --- the request log -------------------------------------------------------------------


def test_record_is_written_for_a_forwarded_request(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    response = client.post("/v1/messages", json=BODY, headers={"X-Proxy-Tag": "tag-1"})
    [record] = records(tmp_path)
    assert record["request_id"] == response.headers["X-Proxy-Request-Id"]
    assert record["timestamp"]
    assert record["tag"] == "tag-1"
    assert record["model"] == "claude-haiku-5-5"
    assert record["stream"] is False and record["count_only"] is False
    assert record["policy"]["level"] == "balanced"
    assert (record["tokens_before"], record["tokens_after"]) == (100, 100)
    assert (record["saved_tokens"], record["saved_pct"]) == (0, 0.0)
    assert record["actual_input_tokens"] == 99
    assert record["upstream_status"] == 200
    assert set(record["timings_ms"]) == {"optimize_ms", "count_ms", "upstream_ms"}
    assert record["decisions"] == [] and record["errors"] == []


def test_each_request_appends_one_line(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    for _ in range(3):
        client.post("/v1/messages", json=BODY, headers=COUNT_ONLY)
    saved = records(tmp_path)
    assert len({record["request_id"] for record in saved}) == 3
    assert saved[0]["upstream_status"] is None
    assert saved[0]["timings_ms"]["upstream_ms"] is None


@pytest.mark.parametrize("status", [400, 429, 529])
def test_upstream_error_keeps_proxy_headers_and_is_recorded(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, status: int
) -> None:
    fake["messages"].mock(return_value=failed(status, **{"retry-after": "7"}))
    response = client.post("/v1/messages", json=BODY)
    assert response.status_code == status
    assert response.headers["retry-after"] == "7"
    assert response.headers["X-Proxy-Tokens-Before"] == "100"
    assert records(tmp_path)[0]["upstream_status"] == status


@pytest.mark.parametrize("stream", [False, True])
def test_unreachable_upstream_is_recorded(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, stream: bool
) -> None:
    fake["messages"].mock(side_effect=httpx.ConnectError("no route"))
    response = client.post("/v1/messages", json={**BODY, "stream": stream})
    assert response.status_code == 502
    assert response.headers["X-Proxy-Request-Id"]
    [record] = records(tmp_path)
    assert record["upstream_status"] is None  # Anthropic never answered
    assert record["errors"] == ["Upstream unreachable: ConnectError: no route"]


@pytest.mark.parametrize("size", [1, 7, 10_000])
def test_stream_is_unchanged_and_recorded_with_actual_tokens(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, size: int
) -> None:
    upstream = Chunks([SSE[i : i + size] for i in range(0, len(SSE), size)])
    fake["messages"].mock(return_value=httpx.Response(200, stream=upstream))
    response = client.post("/v1/messages", json={**BODY, "stream": True})
    assert response.content == SSE
    assert response.headers["X-Proxy-Tokens-After"] == "100"
    [record] = records(tmp_path)
    assert record["actual_input_tokens"] == 321
    assert record["stream"] is True
    assert record["upstream_status"] == 200
    assert record["timings_ms"]["upstream_ms"] is not None
    assert upstream.closed


def test_odd_stream_lines_never_break_the_stream(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    odd = b"data: not json\r\ndata: [1]\ndata: \xff\ndata: " + b'{"type":"message_start"}\n'
    fake["messages"].mock(return_value=httpx.Response(200, stream=Chunks([odd])))
    response = client.post("/v1/messages", json={**BODY, "stream": True})
    assert response.content == odd
    assert records(tmp_path)[0]["actual_input_tokens"] is None


def test_a_log_write_failure_does_not_lose_the_answer(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    (tmp_path / "logs").write_text("a file where the folder should be")
    (tmp_path / "debug").write_text("a file where the folder should be")
    response = client.post("/v1/messages", json=BODY)
    assert response.status_code == 200
    assert response.json()["usage"]["input_tokens"] == 99


def test_rejected_requests_leave_no_record(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    response = client.post("/v1/messages", json=BODY, headers={"X-Optimize-Level": "turbo"})
    assert "X-Proxy-Request-Id" not in response.headers
    assert not (tmp_path / "logs").exists() and not (tmp_path / "debug").exists()


# --- debug files -----------------------------------------------------------------------


def _source(media_type: str, data: str = ENCODED) -> dict:
    return {"type": "base64", "media_type": media_type, "data": data}


def _send_attachments(client: TestClient, content: list[dict]) -> str:
    body = {**BODY, "messages": [{"role": "user", "content": content}]}
    return client.post("/v1/messages", json=body, headers=COUNT_ONLY).json()["request_id"]


def test_base64_is_replaced_and_saved(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    request_id = _send_attachments(
        client,
        [
            {"type": "image", "source": _source("image/png")},
            {"type": "document", "source": _source("application/pdf")},
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": [{"type": "image", "source": _source("image/jpeg")}],
            },
        ],
    )
    folder = tmp_path / "debug" / request_id
    names = ["m0.b0.png", "m0.b1.pdf", "m0.b2.t0.jpg"]
    for name in names:
        assert (folder / "originals" / name).read_bytes() == PIXELS
    for file_name in ("original_request.json", "optimized_request.json"):
        text = (folder / file_name).read_text(encoding="utf-8")
        assert ENCODED not in text
        for name in names:
            assert f"<base64 {len(PIXELS)} bytes → originals/{name}>" in text
    # None of the three fake files can be read, so all are kept and say why.
    decisions = json.loads((folder / "decisions.json").read_text())
    assert [(d["id"], d["action"]) for d in decisions] == [
        ("m0.b0", "error"),
        ("m0.b1", "error"),
        ("m0.b2.t0", "error"),
    ]
    assert ENCODED not in (tmp_path / "logs" / "requests.jsonl").read_text()
    # The request that was counted still holds the real data.
    assert ENCODED.encode() in fake["count"].calls.last.request.content


def test_client_text_never_becomes_part_of_a_file_name(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    request_id = _send_attachments(
        client, [{"type": "image", "source": _source("../../../../escape")}]
    )
    saved = [p.name for p in (tmp_path / "debug" / request_id / "originals").iterdir()]
    assert saved == ["m0.b0.bin"]


def test_base64_in_an_unusual_place_is_also_replaced(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    nested = {
        "type": "document",
        "source": {
            "type": "content",
            "content": [{"type": "image", "source": _source("image/png")}],
        },
    }
    request_id = _send_attachments(client, [nested])
    folder = tmp_path / "debug" / request_id
    assert (folder / "originals" / "other-1.png").read_bytes() == PIXELS
    assert ENCODED not in (folder / "original_request.json").read_text()


def test_invalid_base64_is_redacted_but_not_saved(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    request_id = _send_attachments(
        client, [{"type": "image", "source": _source("image/png", "@@not base64@@")}]
    )
    folder = tmp_path / "debug" / request_id
    text = (folder / "original_request.json").read_text()
    assert "@@not base64@@" not in text and "not saved" in text
    assert not (folder / "originals").exists()


def test_unpaired_surrogate_can_still_be_logged(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    """Valid JSON can hold half an emoji, which cannot be written as plain UTF-8."""
    response = client.post(
        "/v1/messages",
        content=b'{"model":"m\\ud800","messages":[]}',
        headers={"content-type": "application/json", **COUNT_ONLY},
    )
    assert response.status_code == 200
    assert records(tmp_path)[0]["model"] == "m\ud800"


def test_debug_artifacts_can_be_switched_off(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    client.app.state.config = AppConfig(general=GeneralConfig(debug_artifacts=False))  # type: ignore[attr-defined]
    client.post("/v1/messages", json=BODY, headers=COUNT_ONLY)
    assert not (tmp_path / "debug").exists()
    assert len(records(tmp_path)) == 1


# --- a caller that disconnects in the middle of a stream -------------------------------


async def _streaming_response(tmp_path: Path, http: httpx.AsyncClient) -> Response:
    config = AppConfig()
    adapter = AnthropicAdapter(http, TEST_KEY, "https://api.anthropic.com", "2023-06-01")
    policy = build_policy({}, config)
    body = {**BODY, "stream": True}
    return await handle_messages(body, {}, policy, adapter, config, Storage(tmp_path), JobRunner())


@pytest.mark.parametrize(
    "fails_on", ["http.response.start", "http.response.body"], ids=["before-body", "mid-body"]
)
async def test_failed_send_still_closes_upstream_and_records(
    fake: respx.MockRouter, tmp_path: Path, fails_on: str
) -> None:
    upstream = Chunks([SSE[:90], SSE[90:]])
    fake["messages"].mock(return_value=httpx.Response(200, stream=upstream))

    async def send(message) -> None:
        if message["type"] == fails_on:
            raise OSError("caller went away")

    async def receive():
        raise AssertionError("not used by this protocol version")

    async with httpx.AsyncClient() as http:
        response = await _streaming_response(tmp_path, http)
        scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
        with pytest.raises(ClientDisconnect):
            await response(scope, receive, send)
        # Checked at once: cleanup must not wait for Python's garbage collector.
        assert upstream.closed
        assert len(records(tmp_path)) == 1


async def test_disconnect_message_still_closes_upstream_and_records(
    fake: respx.MockRouter, tmp_path: Path
) -> None:
    upstream = Chunks([SSE])
    fake["messages"].mock(return_value=httpx.Response(200, stream=upstream))
    never = anyio.Event()

    async def send(message) -> None:
        await never.wait()  # the caller stops reading

    async def receive():
        return {"type": "http.disconnect"}

    async with httpx.AsyncClient() as http:
        response = await _streaming_response(tmp_path, http)
        await response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
        assert upstream.closed
        assert len(records(tmp_path)) == 1


async def test_upstream_breaking_mid_stream_is_recorded(
    fake: respx.MockRouter, tmp_path: Path
) -> None:
    class Breaks(Chunks):
        async def __aiter__(self):
            yield SSE[:90]
            raise httpx.ReadError("cut off")

    upstream = Breaks([])
    fake["messages"].mock(return_value=httpx.Response(200, stream=upstream))

    async def send(message) -> None:
        pass

    async def receive():
        raise AssertionError("not used by this protocol version")

    async with httpx.AsyncClient() as http:
        response = await _streaming_response(tmp_path, http)
        with pytest.raises(httpx.ReadError):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        assert upstream.closed
        [record] = records(tmp_path)
        assert record["errors"] == ["Stream interrupted: ReadError: cut off"]
