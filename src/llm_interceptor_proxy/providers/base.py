"""Provider-neutral types: what the optimizers produce and what every provider must offer.

JS analogy: a `types.ts` with a discriminated union and an `interface` for API clients.
"""

from dataclasses import dataclass
from typing import Literal, Protocol

from starlette.responses import Response


@dataclass
class TextPart:
    text: str


@dataclass
class ImagePart:
    data: bytes
    media_type: str  # "image/jpeg" | "image/png"


Part = TextPart | ImagePart


@dataclass
class AttachmentRef:
    """Points at one attachment inside a request body."""

    kind: Literal["image", "pdf"]
    path: tuple[int, ...]  # message index, block index, optional index inside a tool_result
    block: dict


def attachment_id(path: tuple[int, ...]) -> str:
    """The name shown to the user: m0.b1, or m0.b1.t0 inside a tool result."""
    msg, block, *inner = path
    return f"m{msg}.b{block}" + "".join(f".t{index}" for index in inner)


@dataclass
class SkippedAttachment:
    """An image or document of a kind the proxy does not optimize."""

    path: tuple[int, ...]
    kind: Literal["image", "pdf"]
    reason: str


@dataclass
class CountResult:
    tokens: int | None  # None means counting failed
    error: str | None = None  # why it failed, for the request log


class ProviderAdapter(Protocol):
    """A Protocol is like a TS interface: any class with these members matches it."""

    name: str

    def find_attachments(self, body: dict) -> list[AttachmentRef]: ...
    def find_skipped(self, body: dict) -> list[SkippedAttachment]: ...
    def keep_original_reason(self, body: dict, ref: AttachmentRef) -> str | None: ...
    def image_limit_reason(self, body: dict, added: int) -> str | None: ...
    def replace_attachment(self, body: dict, ref: AttachmentRef, parts: list[Part]) -> None: ...
    def append_to_last_user_message(self, body: dict, parts: list[Part]) -> None: ...
    def append_pdf(self, body: dict, data: bytes, title: str) -> AttachmentRef: ...
    def last_user_text(self, body: dict) -> str: ...
    def model_of(self, body: dict) -> str: ...
    async def count_tokens(self, body: dict, headers: dict) -> CountResult: ...
    async def forward(self, body: dict, headers: dict, stream: bool) -> Response: ...
