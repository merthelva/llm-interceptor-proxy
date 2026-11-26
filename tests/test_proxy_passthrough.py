"""Tests for forwarding, using a fake Anthropic (respx), so no call costs money.

JS analogy: integration tests with `msw` mocking the upstream API.
"""

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx
from conftest import TEST_KEY
from fastapi.testclient import TestClient

URL = "https://api.anthropic.com/v1/messages"
BODY = {
    "model": "claude-haiku-5-5",
    "max_tokens": 10,
    "messages": [{"role": "user", "content": "hi ç"}],
}
SSE = (
    b'event: message_start\ndata: {"type":"message_start"}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


class Chunks(httpx.AsyncByteStream):
    """A fake streaming body that remembers whether it was closed."""

    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@respx.mock
def test_non_stream_passthrough(client: TestClient) -> None:
    route = respx.post(URL).respond(
        200,
        content=b'{"id": "msg_1",  "content": []}',
        headers={
            "content-type": "application/json",
            "request-id": "req_1",
            "anthropic-ratelimit-requests-remaining": "9",
            "server": "secret-server",
        },
    )
    response = client.post("/v1/messages", json=BODY)
    assert response.status_code == 200
    assert response.content == b'{"id": "msg_1",  "content": []}'
    assert response.headers["request-id"] == "req_1"
    assert response.headers["anthropic-ratelimit-requests-remaining"] == "9"
    assert "server" not in response.headers
    assert json.loads(route.calls.last.request.content) == BODY


@respx.mock
def test_outgoing_headers(client: TestClient) -> None:
    route = respx.post(URL).respond(200, json={})
    client.post(
        "/v1/messages",
        json=BODY,
        headers={
            "x-api-key": "dummy",
            "authorization": "Bearer dummy",
            "cookie": "a=b",
            "anthropic-version": "2099-01-01",
            "anthropic-beta": "some-beta",
            "accept-encoding": "gzip",
            "X-Optimize-Level": "off",
            "X-PDF-Mode": "hybrid",
            "X-PDF-Complex-Strategy": "image-only",
            "X-PDF-Force-Image-Pages": "1",
            "X-Optimize-Web": "false",
            "X-Proxy-Count-Only": "false",
            "X-Proxy-Tag": "t",
        },
    )
    sent = route.calls.last.request.headers
    assert sent["x-api-key"] == TEST_KEY
    assert sent["anthropic-version"] == "2099-01-01"
    assert sent["anthropic-beta"] == "some-beta"
    assert sent["content-type"] == "application/json"
    assert sent["accept-encoding"] == "identity"
    assert "authorization" not in sent and "cookie" not in sent
    assert not [name for name in sent if name.startswith(("x-proxy", "x-optimize", "x-pdf"))]


@respx.mock
def test_default_anthropic_version_and_repeated_beta(client: TestClient) -> None:
    route = respx.post(URL).respond(200, json={})
    client.post(
        "/v1/messages",
        json=BODY,
        headers=[("anthropic-beta", "one"), ("anthropic-beta", "two")],
    )
    sent = route.calls.last.request.headers
    assert sent["anthropic-version"] == "2023-06-01"
    assert sent["anthropic-beta"] == "one,two"


@respx.mock
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [400, 429, 529])
def test_upstream_errors_pass_through(client: TestClient, stream: bool, status: int) -> None:
    error = b'{"type":"error","error":{"type":"x","message":"nope"}}'
    respx.post(URL).mock(
        return_value=httpx.Response(
            status, stream=Chunks([error]), headers={"content-type": "application/json"}
        )
    )
    response = client.post("/v1/messages", json={**BODY, "stream": stream})
    assert response.status_code == status
    assert response.content == error
    assert response.headers["content-type"] == "application/json"


@respx.mock
def test_stream_passthrough_is_byte_for_byte_and_closes(client: TestClient) -> None:
    # Cut in the middle of a line, as real networks do.
    upstream = Chunks([SSE[:7], SSE[7:50], SSE[50:]])
    respx.post(URL).mock(
        return_value=httpx.Response(
            200,
            stream=upstream,
            headers={"content-type": "text/event-stream; charset=utf-8", "request-id": "req_2"},
        )
    )
    response = client.post("/v1/messages", json={**BODY, "stream": True})
    assert response.status_code == 200
    assert response.content == SSE
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["request-id"] == "req_2"
    assert upstream.closed


@respx.mock
@pytest.mark.parametrize("stream", [False, True])
def test_network_failure_is_502(client: TestClient, stream: bool) -> None:
    respx.post(URL).mock(side_effect=httpx.ConnectError("no route"))
    response = client.post("/v1/messages", json={**BODY, "stream": stream})
    assert response.status_code == 502
    assert response.json() == {
        "type": "error",
        "error": {"type": "api_error", "message": "Upstream unreachable: ConnectError: no route"},
    }


@respx.mock
def test_error_message_never_contains_the_key(client: TestClient) -> None:
    respx.post(URL).mock(
        side_effect=httpx.LocalProtocolError(f"Illegal header value b'{TEST_KEY}\\nx'")
    )
    response = client.post("/v1/messages", json=BODY)
    assert response.status_code == 502
    assert TEST_KEY not in response.text


@respx.mock
def test_invalid_header_is_400_and_not_forwarded(client: TestClient) -> None:
    route = respx.post(URL).respond(200, json={})
    response = client.post("/v1/messages", json=BODY, headers={"X-Optimize-Level": "turbo"})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["message"].startswith("X-Optimize-Level: ")
    assert not route.called


@respx.mock
@pytest.mark.parametrize(
    "content", [b"", b"{oops", b"[1]", b'"text"', b"\xff\xfe\x00", b'{"a": NaN}']
)
def test_invalid_json_is_400_and_not_forwarded(client: TestClient, content: bytes) -> None:
    route = respx.post(URL).respond(200, json={})
    response = client.post(
        "/v1/messages", content=content, headers={"content-type": "application/json"}
    )
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "Request body is not valid JSON"
    assert not route.called


@respx.mock
def test_count_only_is_rejected_and_never_forwarded(client: TestClient) -> None:
    """Step 1 only: counting arrives in Step 2. Forwarding here would cost money."""
    route = respx.post(URL).respond(200, json={})
    response = client.post("/v1/messages", json=BODY, headers={"X-Proxy-Count-Only": "true"})
    assert response.status_code == 400
    assert "count-only arrives in Step 2" in response.json()["error"]["message"]
    assert not route.called


@respx.mock
@pytest.mark.parametrize(
    "content_type",
    [
        None,
        "text/plain",
        "application/x-www-form-urlencoded",
        "multipart/form-data",
        "text/plain; x=application/json",
        "application/json,text/plain",
    ],
)
def test_non_json_content_type_is_never_forwarded(
    client: TestClient, content_type: str | None
) -> None:
    """A web page can send these to another site without the browser asking first."""
    route = respx.post(URL).respond(200, json={})
    headers = {"content-type": content_type} if content_type else {}
    response = client.post("/v1/messages", content=json.dumps(BODY), headers=headers)
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "Content-Type: must be application/json"
    assert not route.called


@respx.mock
@pytest.mark.parametrize("content_type", ["application/json; charset=utf-8", "Application/JSON"])
def test_json_content_type_variants_are_forwarded(client: TestClient, content_type: str) -> None:
    route = respx.post(URL).respond(200, json={})
    response = client.post(
        "/v1/messages", content=json.dumps(BODY), headers={"content-type": content_type}
    )
    assert response.status_code == 200
    assert route.called


def test_browser_preflight_gets_no_permission(client: TestClient) -> None:
    """Before sending JSON to another site, a browser asks with OPTIONS. The answer is no."""
    response = client.options(
        "/v1/messages",
        headers={"origin": "https://evil.example", "access-control-request-method": "POST"},
    )
    assert response.status_code == 404
    assert not [name for name in response.headers if name.startswith("access-control-")]


@respx.mock
@pytest.mark.parametrize(
    "host",
    [
        "evil.example",
        "evil.example:8000",
        "127.0.0.1.evil.example",
        "localhost.evil.example",
        "evil.example@127.0.0.1",
        "192.168.1.5:8000",
        "",
    ],
)
def test_foreign_host_is_rejected_on_every_route(client: TestClient, host: str) -> None:
    """Stops a website that points its own domain name at this computer (DNS rebinding)."""
    route = respx.post(URL).respond(200, json={})
    for response in (
        client.post("/v1/messages", json=BODY, headers={"host": host}),
        client.get("/health", headers={"host": host}),
    ):
        assert response.status_code == 400
        assert response.json()["error"]["message"] == "Host: only local host names are allowed"
    assert not route.called


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "127.0.0.1:8000", "localhost:8000", "LocalHost", "[::1]:8000"]
)
def test_local_host_is_allowed(client: TestClient, host: str) -> None:
    assert client.get("/health", headers={"host": host}).status_code == 200


@respx.mock
@pytest.mark.parametrize("stream", [False, True])
def test_retry_headers_are_forwarded(client: TestClient, stream: bool) -> None:
    respx.post(URL).mock(
        return_value=httpx.Response(
            429,
            stream=Chunks([b"{}"]),
            headers={"retry-after": "7", "x-should-retry": "true"},
        )
    )
    response = client.post("/v1/messages", json={**BODY, "stream": stream})
    assert response.headers["retry-after"] == "7"
    assert response.headers["x-should-retry"] == "true"
