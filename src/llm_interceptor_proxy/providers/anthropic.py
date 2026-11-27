"""The Anthropic side of the proxy: outgoing headers, token counting and forwarding.

The attachment methods of `ProviderAdapter` arrive with the optimizers.

JS analogy: an API client module that wraps `fetch` for one vendor.
"""

import json
import math
from asyncio import sleep
from collections.abc import AsyncIterator, Callable

import httpx
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from llm_interceptor_proxy.providers.base import CountResult

# The two retry headers tell client SDKs whether to retry, and how long to wait first.
_RESPONSE_HEADERS = ("content-type", "request-id", "retry-after", "x-should-retry")

# The parts of a request that the counting endpoint is given.
_COUNT_FIELDS = (
    "model",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "thinking",
    "output_config",  # effort and the required answer format
)
_DEFAULT_RETRY_WAIT_S = 2.0
_MAX_REASON_LENGTH = 300


def error_response(status: int, error_type: str, message: str) -> JSONResponse:
    """An error in the same JSON shape the Anthropic API uses."""
    return JSONResponse(
        {"type": "error", "error": {"type": error_type, "message": message}},
        status_code=status,
    )


def _filter_response_headers(headers: httpx.Headers) -> dict[str, str]:
    return {
        name: value
        for name, value in headers.items()
        if name in _RESPONSE_HEADERS or name.startswith("anthropic-")
    }


def _describe(error: Exception) -> str:
    reason = type(error).__name__
    # A LocalProtocolError message can quote a whole header, including the API key. Errors
    # that are not network errors are unpredictable, so only their type is reported.
    if (
        isinstance(error, httpx.RequestError)
        and not isinstance(error, httpx.LocalProtocolError)
        and str(error)
    ):
        reason = f"{reason}: {error}"
    return reason


class UpstreamUnreachable(JSONResponse):
    """The proxy's own 502. Its type tells the pipeline that Anthropic never answered."""

    def __init__(self, error: httpx.RequestError) -> None:
        self.reason = f"Upstream unreachable: {_describe(error)}"
        super().__init__(
            {"type": "error", "error": {"type": "api_error", "message": self.reason}},
            status_code=502,
        )


def read_input_tokens(payload: object) -> int | None:
    """`usage.input_tokens` from a parsed message, or None if it is not there."""
    usage = payload.get("usage") if isinstance(payload, dict) else None
    tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
    return tokens if isinstance(tokens, int) else None


def _parse_json(data: bytes) -> object:
    try:
        return json.loads(data)
    except ValueError:
        return None


class _MessageStartReader:
    """Watches a stream's bytes for the input token count, without changing them."""

    def __init__(self) -> None:
        self.input_tokens: int | None = None
        self._buffer = b""
        self._done = False

    def feed(self, chunk: bytes) -> None:
        if self._done:
            return
        # A network chunk can end mid-line, so keep the unfinished tail for next time.
        *lines, self._buffer = (self._buffer + chunk).split(b"\n")
        for line in lines:
            if not line.startswith(b"data:"):
                continue
            event = _parse_json(line.removeprefix(b"data:"))
            if isinstance(event, dict) and event.get("type") == "message_start":
                self.input_tokens = read_input_tokens(event.get("message"))
                self._done, self._buffer = True, b""
                return


class UpstreamStream(StreamingResponse):
    """Relays Anthropic's stream, then cleans up exactly once however it ended."""

    def __init__(self, upstream: httpx.Response) -> None:
        self._upstream = upstream
        self._reader = _MessageStartReader()
        self.error: str | None = None
        self.on_close: Callable[[], None] | None = None
        super().__init__(
            self._relay(),
            status_code=upstream.status_code,
            headers=_filter_response_headers(upstream.headers),
            media_type="text/event-stream",  # an upstream content-type header wins over this
        )

    @property
    def input_tokens(self) -> int | None:
        return self._reader.input_tokens

    async def _relay(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._upstream.aiter_raw():
                self._reader.feed(chunk)
                yield chunk
        except Exception as error:
            self.error = f"Stream interrupted: {_describe(error)}"
            raise

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Cleanup lives here, not in `_relay`: when the caller disconnects, Starlette does
        # not close the generator, and one that never started has no `finally` to run.
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                if self.on_close:
                    self.on_close()  # first: it cannot be interrupted, unlike an await
            finally:
                await self._upstream.aclose()


def _retry_wait(response: httpx.Response) -> float:
    try:
        seconds = float(response.headers.get("retry-after", ""))
    except ValueError:
        return _DEFAULT_RETRY_WAIT_S
    return seconds if math.isfinite(seconds) and seconds >= 0 else _DEFAULT_RETRY_WAIT_S


class AnthropicAdapter:
    name = "anthropic"

    def __init__(
        self, client: httpx.AsyncClient, api_key: str, base_url: str, default_version: str
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._messages_url = f"{base_url.rstrip('/')}/v1/messages"
        self._count_url = f"{self._messages_url}/count_tokens"
        self._default_version = default_version

    def build_headers(self, client_headers: dict) -> dict[str, str]:
        """Build the outgoing headers from nothing, copying only what is allowed.

        `client_headers` must have lower-case names.
        """
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": client_headers.get("anthropic-version", self._default_version),
            "content-type": "application/json",
            # No compression, so streamed bytes can be passed on untouched.
            "accept-encoding": "identity",
        }
        if "anthropic-beta" in client_headers:
            headers["anthropic-beta"] = client_headers["anthropic-beta"]
        return headers

    def model_of(self, body: dict) -> str:
        return str(body.get("model", ""))

    async def count_tokens(self, body: dict, headers: dict) -> CountResult:
        """Count input tokens (free). Never raises: a failure is a result with a reason."""
        wanted = {name: body[name] for name in _COUNT_FIELDS if name in body}
        try:
            response = await self._post_count(wanted, headers)
            if response.status_code == 429:
                await sleep(_retry_wait(response))
                response = await self._post_count(wanted, headers)
            payload = _parse_json(response.content)
        except Exception as error:  # any problem here must not fail the client's request
            return self._count_failure(_describe(error))
        tokens = payload.get("input_tokens") if isinstance(payload, dict) else None
        if response.is_success and isinstance(tokens, int):
            return CountResult(tokens)
        return self._count_failure(f"HTTP {response.status_code}: {response.text}")

    def _count_failure(self, reason: str) -> CountResult:
        # The reason is written to the log. Remove the key before shortening the text, so
        # cutting it cannot leave part of the key behind.
        safe = reason.replace(self._api_key, "[api key]")[:_MAX_REASON_LENGTH]
        return CountResult(None, safe)

    async def _post_count(self, body: dict, headers: dict) -> httpx.Response:
        return await self._client.post(
            self._count_url, json=body, headers=self.build_headers(headers)
        )

    async def forward(self, body: dict, headers: dict, stream: bool) -> Response:
        try:
            if stream:
                return await self._forward_stream(body, self.build_headers(headers))
            upstream = await self._client.post(
                self._messages_url, json=body, headers=self.build_headers(headers)
            )
        except httpx.RequestError as error:
            return UpstreamUnreachable(error)
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=_filter_response_headers(upstream.headers),
        )

    async def _forward_stream(self, body: dict, headers: dict[str, str]) -> Response:
        request = self._client.build_request("POST", self._messages_url, json=body, headers=headers)
        # stream=True returns as soon as the status and headers arrive, before the body.
        return UpstreamStream(await self._client.send(request, stream=True))
