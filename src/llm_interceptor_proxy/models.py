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
    # "reused": added again from the page memory, see `page_memory.py`.
    action: Literal["optimized", "passthrough", "skipped", "error", "reused"]
    reason: str
    before: Metrics
    after: Metrics
    # Unlike a Python function default, Pydantic copies these for every new object.
    details: dict = {}
    artifacts: list[str] = []


class CacheWarning(BaseModel):
    """The proxy's own changes may have put an earlier cache point out of a marker's reach.

    It cannot see what was cached, so this says "may". See `cache_lookback.py`.
    """

    level: Literal["all", "recent"]  # "recent": an older point is still within reach
    lost_point: str  # the latest earlier cache point that is now out of reach
    kept_point: str | None = None  # the latest older point that is still within reach
    message: str


class CacheAdvice(BaseModel):
    """A block that came back often enough that caching it may have repaid its write cost.

    Advice only: the proxy never adds a cache marker. See `cache_advice.py`.
    """

    ttl: Literal["5m", "1h"]  # the cache lifetime that would fit the gaps between uses
    basis: Literal["repeats", "usage"]  # inferred from repeats, or seen in the reply's usage
    fingerprint: str  # 8 hex characters of a keyed hash: it says nothing about the content
    sightings: int  # times this content was sent within the last hour, this one included
    est_tokens: int  # a rough size of the repeated content
    saving_usd: float | None = None  # at the current number of sightings. None: price unknown
    message: str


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
    # Only filled when X-Proxy-Count-Simple asks for it. Defaults, so older log lines still read.
    # The note says why there is no number. It is kept apart from `errors`, because a missing
    # extra count does not make the Before and After counts any less usable.
    tokens_simple: int | None = None
    tokens_simple_note: str | None = None
    # From a paid reply, and already included in `actual_input_tokens`. What is left of that
    # total after these two was neither written to nor read from the cache.
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    # `cache_creation_input_tokens` split by cache lifetime, as the two have different prices.
    # Empty if the reply gave no split, or one that does not add up to that number.
    cache_creation_5m_input_tokens: int | None = None
    cache_creation_1h_input_tokens: int | None = None
    # Why a paid reply stopped, such as "end_turn" or "refusal". A refusal arrives as HTTP 200.
    # Empty if there was no reply, it gave no reason, or its stream ended before one arrived.
    stop_reason: str | None = None
    # How often tools that run at Anthropic ran, from a paid reply's `usage.server_tool_use`,
    # such as {"web_fetch_requests": 1}. These are counts of tool runs, not tokens: Anthropic's
    # docs bill a fetched page as normal input. Empty if there was no reply or no usable count.
    server_tool_use: dict[str, int] | None = None
    # Set when the proxy's own changes may have cost the request its earlier cache. Empty does
    # not promise a cache hit. See `cache_lookback.py`.
    cache_warning: CacheWarning | None = None
    # Set when the same large content came back often enough that caching it may have paid.
    # Empty is not a verdict. See `cache_advice.py`.
    cache_advice: CacheAdvice | None = None
