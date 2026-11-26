"""The Anthropic side of the proxy: outgoing headers and forwarding.

Only `forward` exists so far; later steps add the other `ProviderAdapter` methods.

JS analogy: an API client module that wraps `fetch` for one vendor.
"""

from collections.abc import AsyncIterator

import httpx
from starlette.responses import JSONResponse, Response, StreamingResponse

# The two retry headers tell client SDKs whether to retry, and how long to wait first.
_RESPONSE_HEADERS = ("content-type", "request-id", "retry-after", "x-should-retry")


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


def _unreachable(error: httpx.RequestError) -> JSONResponse:
    reason = type(error).__name__
    # A LocalProtocolError message can quote a whole header, including the API key.
    if str(error) and not isinstance(error, httpx.LocalProtocolError):
        reason = f"{reason}: {error}"
    return error_response(502, "api_error", f"Upstream unreachable: {reason}")


class AnthropicAdapter:
    name = "anthropic"

    def __init__(
        self, client: httpx.AsyncClient, api_key: str, base_url: str, default_version: str
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._messages_url = f"{base_url.rstrip('/')}/v1/messages"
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

    async def forward(self, body: dict, headers: dict, stream: bool) -> Response:
        try:
            if stream:
                return await self._forward_stream(body, self.build_headers(headers))
            upstream = await self._client.post(
                self._messages_url, json=body, headers=self.build_headers(headers)
            )
        except httpx.RequestError as error:
            return _unreachable(error)
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=_filter_response_headers(upstream.headers),
        )

    async def _forward_stream(self, body: dict, headers: dict[str, str]) -> Response:
        request = self._client.build_request("POST", self._messages_url, json=body, headers=headers)
        # stream=True returns as soon as the status and headers arrive, before the body.
        upstream = await self._client.send(request, stream=True)

        async def relay() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                # Runs on success, on errors and when the caller disconnects mid-stream.
                await upstream.aclose()

        return StreamingResponse(
            relay(),
            status_code=upstream.status_code,
            headers=_filter_response_headers(upstream.headers),
            media_type="text/event-stream",  # an upstream content-type header wins over this
        )
