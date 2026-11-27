"""The shape of one line in the request log.

JS analogy: Zod schemas whose inferred types the rest of the app shares.
"""

from typing import Literal

from pydantic import BaseModel


class Metrics(BaseModel):
    bytes: int | None = None
    width: int | None = None
    height: int | None = None
    est_tokens: int | None = None
    pages: int | None = None


class AttachmentDecision(BaseModel):
    """What an optimizer did with one attachment. Nothing creates these until Step 5."""

    id: str
    kind: Literal["image", "pdf", "web"]
    action: Literal["optimized", "passthrough", "skipped", "error"]
    reason: str
    before: Metrics
    after: Metrics
    # Unlike a Python function default, Pydantic copies these for every new object.
    details: dict = {}
    artifacts: list[str] = []


class RequestRecord(BaseModel):
    request_id: str
    timestamp: str
    tag: str | None
    model: str
    stream: bool
    count_only: bool
    policy: dict
    tokens_before: int | None
    tokens_after: int | None
    tokens_before_estimated: bool
    saved_tokens: int | None
    saved_pct: float | None
    actual_input_tokens: int | None
    upstream_status: int | None
    timings_ms: dict
    decisions: list[AttachmentDecision]
    errors: list[str]
