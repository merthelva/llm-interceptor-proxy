"""The Anthropic side of the proxy: attachments, outgoing headers, counting and forwarding.

JS analogy: an API client module that wraps `fetch` for one vendor.
"""

import base64
import io
import json
import math
from asyncio import sleep
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Literal

import httpx
from PIL import Image
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from llm_interceptor_proxy.providers.base import (
    AttachmentRef,
    CountResult,
    Part,
    SkippedAttachment,
    TextPart,
)

# Claude clicks at pixel positions on screenshots when these tools are used, so shrinking a
# screenshot would move every click. Matched by prefix to cover each dated version.
_SCREEN_TOOL_PREFIXES = ("computer_", "browser_")

# The API's image limits (vision docs). 100 is the strictest request limit (200k-context
# models). Above 20 images a smaller per-image size applies; the docs advise 3000 px.
_MAX_IMAGES = 100
_MANY_IMAGES = 20
_MANY_IMAGES_MAX_SIDE = 3000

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


# With prompt caching the API splits the input into these three, and they do not overlap.
_INPUT_FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
# Inside `usage.cache_creation`: the cache writes again, split by how long the cache lasts.
_LIFETIME_FIELDS = ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")


@dataclass(frozen=True)
class InputUsage:
    """The input a reply reports. None means it was not reported, which is not the same as 0."""

    total: int | None = None  # all three kinds together; not a cost, as their prices differ
    cache_creation: int | None = None  # written to the cache
    cache_read: int | None = None  # read from the cache
    # `cache_creation` by cache lifetime. Both numbers, or neither.
    cache_creation_5m: int | None = None
    cache_creation_1h: int | None = None


def _input_counts(payload: object) -> dict[str, int]:
    """The input fields that a parsed message or stream event really holds."""
    usage = payload.get("usage") if isinstance(payload, dict) else None
    if not isinstance(usage, dict):
        return {}
    counts = {name: usage[name] for name in _INPUT_FIELDS if isinstance(usage.get(name), int)}
    split = usage.get("cache_creation")
    if isinstance(split, dict) and all(isinstance(split.get(n), int) for n in _LIFETIME_FIELDS):
        counts.update({name: split[name] for name in _LIFETIME_FIELDS})
    return counts


def _to_input_usage(counts: dict[str, int]) -> InputUsage:
    # Without `input_tokens` a total would be only part of the input, so there is none.
    # Only the three main fields are added: the lifetime split repeats the cache writes.
    total = sum(counts.get(name, 0) for name in _INPUT_FIELDS) if "input_tokens" in counts else None
    written = counts.get("cache_creation_input_tokens")
    five_minutes, one_hour = (counts.get(name) for name in _LIFETIME_FIELDS)
    # A stream's later totals come without a split. If they have moved on, the earlier split
    # is out of date, and a wrong split would give a wrong cost.
    if five_minutes is None or one_hour is None or five_minutes + one_hour != written:
        five_minutes = one_hour = None
    return InputUsage(total, written, counts.get("cache_read_input_tokens"), five_minutes, one_hour)


def read_input_usage(payload: object) -> InputUsage:
    """The input usage of a parsed message."""
    return _to_input_usage(_input_counts(payload))


def _server_tool_counts(payload: object) -> dict[str, int]:
    """The usable counts in `usage.server_tool_use`, such as `web_fetch_requests`: how often a
    tool that runs at Anthropic ran. Any whole, non-negative number is kept, so a new tool
    needs no change here."""
    usage = payload.get("usage") if isinstance(payload, dict) else None
    counts = usage.get("server_tool_use") if isinstance(usage, dict) else None
    if not isinstance(counts, dict):
        return {}
    return {
        name: value
        for name, value in counts.items()
        # A bool is an int in Python, but true is not a count.
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
    }


def read_server_tool_use(payload: object) -> dict[str, int] | None:
    """The server-tool counts of a parsed message. None means none were reported."""
    return _server_tool_counts(payload) or None


def read_stop_reason(holder: object) -> str | None:
    """Why a reply stopped, from a parsed message or from a stream's `delta`."""
    reason = holder.get("stop_reason") if isinstance(holder, dict) else None
    return reason if isinstance(reason, str) else None


def _parse_json(data: bytes) -> object:
    try:
        return json.loads(data)
    except ValueError:
        return None


class _StreamReplyReader:
    """Watches a stream's bytes for the input token counts and the stop reason, without
    changing them."""

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}
        self._server_tools: dict[str, int] = {}
        self.stop_reason: str | None = None
        self._buffer = b""

    @property
    def usage(self) -> InputUsage:
        return _to_input_usage(self._counts)

    @property
    def server_tool_use(self) -> dict[str, int] | None:
        return dict(self._server_tools) or None

    def feed(self, chunk: bytes) -> None:
        # A network chunk can end mid-line, so keep the unfinished tail for next time.
        *lines, self._buffer = (self._buffer + chunk).split(b"\n")
        for line in lines:
            # A stream has many lines. Only those that can name a wanted event are parsed.
            if not line.startswith(b"data:"):
                continue
            if b"message_start" not in line and b"message_delta" not in line:
                continue
            event = _parse_json(line.removeprefix(b"data:"))
            if not isinstance(event, dict):
                continue
            # `message_delta` holds running totals, so its fields replace the earlier ones.
            # A field it leaves out keeps its value.
            if event.get("type") == "message_start":
                self._counts.update(_input_counts(event.get("message")))
                self._server_tools.update(_server_tool_counts(event.get("message")))
            elif event.get("type") == "message_delta":
                self._counts.update(_input_counts(event))
                self._server_tools.update(_server_tool_counts(event))
                self.stop_reason = read_stop_reason(event.get("delta")) or self.stop_reason


class UpstreamStream(StreamingResponse):
    """Relays Anthropic's stream, then cleans up exactly once however it ended."""

    def __init__(self, upstream: httpx.Response) -> None:
        self._upstream = upstream
        self._reader = _StreamReplyReader()
        self.error: str | None = None
        self.on_close: Callable[[], None] | None = None
        super().__init__(
            self._relay(),
            status_code=upstream.status_code,
            headers=_filter_response_headers(upstream.headers),
            media_type="text/event-stream",  # an upstream content-type header wins over this
        )

    @property
    def input_usage(self) -> InputUsage:
        return self._reader.usage

    @property
    def stop_reason(self) -> str | None:
        return self._reader.stop_reason

    @property
    def server_tool_use(self) -> dict[str, int] | None:
        return self._reader.server_tool_use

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


def _dicts(value: object) -> Iterator[tuple[int, dict]]:
    """The objects in a list, with their positions. The body is not trusted to be well formed."""
    if isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, dict):
                yield index, item


def _media_blocks(body: dict) -> Iterator[tuple[tuple[int, ...], dict]]:
    """Every image and document block in user messages, including inside tool results."""
    for msg, message in _dicts(body.get("messages")):
        if message.get("role") != "user":
            continue
        for position, block in _dicts(message.get("content")):
            if block.get("type") == "tool_result":
                for inner, nested in _dicts(block.get("content")):
                    if nested.get("type") in ("image", "document"):
                        yield (msg, position, inner), nested
            elif block.get("type") in ("image", "document"):
                yield (msg, position), block


def _image_blocks(value: object) -> Iterator[dict]:
    """Every image block the API would count, in any message and however deeply nested.

    Only `content` lists are followed (messages, tool results, documents made of blocks), so
    a tool's own input that happens to look like an image is not counted.
    """
    for _, item in _dicts(value):
        if item.get("type") == "image":
            yield item
            continue
        yield from _image_blocks(item.get("content"))
        source = item.get("source")
        if isinstance(source, dict):
            yield from _image_blocks(source.get("content"))


def _image_size(block: dict) -> tuple[int, int] | None:
    """Width and height of a base64 image, read from its header. None if that is not possible."""
    source = block.get("source")
    if not isinstance(source, dict) or source.get("type") != "base64":
        return None  # a URL or an uploaded file: the proxy never sees the pixels
    try:
        data = base64.b64decode(source["data"], validate=True)
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "GIF", "WEBP")) as image:
            return image.size
    except Exception:
        return None


def _classify(block: dict) -> tuple[Literal["image", "pdf"], str | None]:
    """The block's kind, and why it cannot be optimized (None if it can)."""
    source = block.get("source")
    source = source if isinstance(source, dict) else {}
    kind: Literal["image", "pdf"] = "image" if block.get("type") == "image" else "pdf"
    source_type = source.get("type")
    if source_type != "base64" or not isinstance(source.get("data"), str):
        return kind, f"source type {source_type} not optimized in MVP-1"
    if kind == "pdf" and source.get("media_type") != "application/pdf":
        return kind, f"media type {source.get('media_type')} not optimized in MVP-1"
    return kind, None


def _to_block(part: Part) -> dict:
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    data = base64.b64encode(part.data).decode("ascii")
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": part.media_type, "data": data},
    }


class AnthropicAdapter:
    name = "anthropic"

    def find_attachments(self, body: dict) -> list[AttachmentRef]:
        found = []
        for path, block in _media_blocks(body):
            kind, problem = _classify(block)
            if problem is None:
                found.append(AttachmentRef(kind, path, block))
        return found

    def find_skipped(self, body: dict) -> list[SkippedAttachment]:
        skipped = []
        for path, block in _media_blocks(body):
            kind, problem = _classify(block)
            if problem is not None:
                skipped.append(SkippedAttachment(path, kind, problem))
        return skipped

    def keep_original_reason(self, body: dict, ref: AttachmentRef) -> str | None:
        """Why this attachment must reach the API exactly as sent, or None."""
        if ref.kind == "pdf":
            citations = ref.block.get("citations")
            if isinstance(citations, dict) and citations.get("enabled") is True:
                return "citations enabled; document block must be preserved"
            return None
        transformations = ref.block.get("transformations")
        if isinstance(transformations, dict) and transformations.get("oversized_image") == "error":
            return 'the client marked this image "never resize" (oversized_image: error)'
        for _, tool in _dicts(body.get("tools")):
            if str(tool.get("type", "")).startswith(_SCREEN_TOOL_PREFIXES):
                return "computer-use or browser tool declared; resizing would move its clicks"
        return None

    def image_limit_reason(self, body: dict, added: int) -> str | None:
        """Why adding `added` images could make the API reject the request, or None."""
        if added == 0:
            return None
        images = list(_image_blocks(body.get("messages")))
        total = len(images) + added
        if total > _MAX_IMAGES:
            return (
                f"replacing it would put {total} images in the request (limit used: {_MAX_IMAGES})"
            )
        if total > _MANY_IMAGES:
            for block in images:
                size = _image_size(block)
                if size is None or max(size) > _MANY_IMAGES_MAX_SIDE:
                    problem = (
                        "cannot be measured"
                        if size is None
                        else f"has a side over {_MANY_IMAGES_MAX_SIDE} px"
                    )
                    return (
                        f"replacing it would put {total} images in the request (over "
                        f"{_MANY_IMAGES}) while another image {problem}"
                    )
        return None

    def replace_attachment(self, body: dict, ref: AttachmentRef, parts: list[Part]) -> None:
        """Swap one block for `parts`. More than one part shifts the positions after it."""
        msg, position, *inner = ref.path
        blocks = body["messages"][msg]["content"]
        if inner:
            blocks, position = blocks[position]["content"], inner[0]
        merged: list[Part] = []
        for part in parts:
            if isinstance(part, TextPart) and merged and isinstance(merged[-1], TextPart):
                merged[-1] = TextPart(f"{merged[-1].text}\n\n{part.text}")
            else:
                merged.append(part)
        new_blocks = [_to_block(part) for part in merged]
        if new_blocks and "cache_control" in ref.block:
            new_blocks[-1]["cache_control"] = ref.block["cache_control"]
        blocks[position : position + 1] = new_blocks

    def _last_user_message(self, body: dict) -> dict | None:
        found = None
        for _, message in _dicts(body.get("messages")):
            if message.get("role") == "user":
                found = message
        return found

    def user_message_indexes(self, body: dict) -> list[int]:
        """Where the user messages are in `messages`, oldest first."""
        return [i for i, m in _dicts(body.get("messages")) if m.get("role") == "user"]

    def _user_message(self, body: dict, index: int | None) -> dict | None:
        if index is None:
            return self._last_user_message(body)
        messages = body.get("messages")
        message = messages[index] if isinstance(messages, list) else None
        return message if isinstance(message, dict) and message.get("role") == "user" else None

    def last_user_text(self, body: dict) -> str:
        """What the user wrote in their latest message. Tool results are not included, so a
        link inside a tool's output is never fetched."""
        return self.user_text(body, None)

    def user_text(self, body: dict, index: int | None) -> str:
        """What the user wrote in one message (the latest if `index` is None), without tool
        results."""
        message = self._user_message(body, index)
        content = message.get("content") if message else None
        if isinstance(content, str):
            return content
        return "\n".join(
            block["text"]
            for _, block in _dicts(content)
            if block.get("type") == "text" and isinstance(block.get("text"), str)
        )

    def append_to_last_user_message(self, body: dict, parts: list[Part]) -> None:
        """Add `parts` after everything already in the latest user message."""
        self._append_blocks(body, [_to_block(part) for part in parts])

    def append_to_user_message(self, body: dict, index: int | None, parts: list[Part]) -> None:
        """Add `parts` after everything already in one user message (the latest if None)."""
        self._append_blocks(body, [_to_block(part) for part in parts], index)

    def append_blocks(self, body: dict, index: int, blocks: list[dict]) -> None:
        """Add ready-made blocks after everything already in one user message."""
        self._append_blocks(body, blocks, index)

    def append_pdf(
        self, body: dict, data: bytes, title: str, index: int | None = None
    ) -> AttachmentRef:
        """Add a PDF as a document block, and say where it is."""
        block = {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": base64.b64encode(data).decode("ascii"),
            },
            "title": title,
        }
        message = self._append_blocks(body, [block], index)
        # `is`, not `==`: two messages can look the same, like `===` on objects.
        found = next(i for i, item in _dicts(body["messages"]) if item is message)
        return AttachmentRef("pdf", (found, len(message["content"]) - 1), block)

    def _append_blocks(self, body: dict, blocks: list[dict], index: int | None = None) -> dict:
        message = self._user_message(body, index)
        if message is None:
            raise ValueError("the request has no such user message")
        content = message.get("content")
        if isinstance(content, str):
            # An empty text block is not accepted by the API, so empty text is dropped.
            content = [{"type": "text", "text": content}] if content else []
        elif not isinstance(content, list):
            raise ValueError("the user message has no usable content")
        message["content"] = [*content, *blocks]
        return message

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
