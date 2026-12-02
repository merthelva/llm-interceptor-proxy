"""Advice on whether prompt caching, or its 1-hour option, would repay its write cost.

The proxy cannot see what the app cached. It sees what was sent, and what the reply's usage
says. So it keeps a short memory of the content that came back: for each place where an
earlier request could have ended a cache entry, a keyed hash and the times it was seen. Never
the content itself. When large content keeps coming back, it says what a cache write would
have cost and saved. It only advises: it never adds a cache marker or changes a request.

The rule, per million tokens of the repeated content, as multiples of the base input price:
a 5m write costs 1.25, a 1h write 2, and a read 0.05 to 0.1 (Sonnet 5.5, Haiku 5.5). With
gaps over 5 minutes a 5m cache never gets read, so every use pays 1.25. A 1h cache pays 2 once
and then reads: it wins from the third use, and a 5m cache from the second.

Three things here are rough, and the messages say "may" for them. The size of the repeated
content is the real token count of the whole request, shared out by the length of what was
sent. Reuse near 60 minutes is unproven, hence the margins below. And a repeat does not mean
the app would have sent it the same way if it had cached it.

JS analogy: a small stateful class, like a `Map` that forgets entries after an hour.
"""

import hashlib
import hmac
import json
import os
import re
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llm_interceptor_proxy.models import CacheAdvice, RequestRecord

# Anthropic's minimum is 512 tokens on the 5.5 models. The size here is an estimate, and below
# about twice the minimum the saving is a fraction of a cent, so it is not worth a remark.
MIN_TOKENS = 1024
WINDOW_S = 3600  # a 1h cache entry is gone after this long without a read
# Margins, because reuse near the limits is unproven: 5m lasts 5 minutes, 1h lasts 60.
SHORT_GAP_S = 4 * 60
LONG_GAP_S = 55 * 60
MAX_POINTS = 40  # per request, the latest ones: a long chat does not fill the memory

PRICES_AS_OF = "2026-12-02"  # https://platform.claude.com/docs/en/about-claude/pricing


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    write_5m: float
    write_1h: float
    read: float


# Haiku 5.5 prices change for a prompt over 100,000 tokens, counted as all input tokens.
_HAIKU_LIMIT = 100_000
_PRICES: dict[tuple[str, int, int], tuple[Price, Price | None]] = {
    ("sonnet", 5, 5): (Price(2.0, 2.5, 4.0, 0.10), None),
    ("haiku", 5, 5): (Price(0.10, 0.125, 0.20, 0.01), Price(0.50, 0.625, 1.0, 0.05)),
}
_MODEL = re.compile(r"claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d{1,2})(?!\d))?")


def price_of(model: str, prompt_tokens: int) -> Price | None:
    """The price of a model, or None if it is not in the table."""
    found = _MODEL.search(model)
    if not found:
        return None
    entry = _PRICES.get((found[1], int(found[2]), int(found[3] or 0)))
    if entry is None:
        return None
    normal, long_prompt = entry
    return long_prompt if long_prompt and prompt_tokens > _HAIKU_LIMIT else normal


def _without_markers(value: Any) -> Any:
    """A copy without `cache_control`: where the app puts markers does not change the prefix."""
    if isinstance(value, dict):
        return {k: _without_markers(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_without_markers(item) for item in value]
    return value


def _bytes(label: bytes, value: Any) -> bytes:
    text = json.dumps(_without_markers(value), sort_keys=True, ensure_ascii=False, default=str)
    return label + text.encode("utf-8", errors="backslashreplace")


@dataclass(frozen=True)
class _Sighting:
    at: float
    wrote_5m: bool  # the reply says a 5m cache entry was written
    wrote_1h: bool
    read: bool  # the reply says something was read from the cache


@dataclass(frozen=True)
class _Point:
    digest: bytes
    weight: int  # how much of the request lies before this point


class PrefixHistory:
    """Keyed hashes of where earlier requests could have ended a cache entry, and when."""

    def __init__(
        self, clock: Callable[[], float] = time.monotonic, max_entries: int = 2000
    ) -> None:
        self._clock = clock
        self._max_entries = max_entries
        # A new key for each run, so a logged fingerprint cannot be used to check a guess about
        # a file. It also means that the history cannot outlive the process, on purpose.
        self._key = os.urandom(16)
        # Oldest first by last sighting, so that forgetting is cheap.
        self._seen: OrderedDict[bytes, list[_Sighting]] = OrderedDict()

    @property
    def size(self) -> int:
        return len(self._seen)

    # --- hashing ---------------------------------------------------------------------------

    def _points(self, request: dict[str, Any]) -> tuple[list[_Point], int]:
        """The places a cache entry could have ended, as hashes of the prefix up to there.

        These are the end of tools and of system, the end of each earlier message, the end of the
        last message but its final block (the new question), and the end of the request. The
        hash covers everything before the point, because a cache entry matches from the start.
        """
        state = hmac.new(self._key, digestmod=hashlib.sha256)
        weight = 0
        points: list[_Point] = []

        def feed(label: bytes, value: Any) -> None:
            nonlocal weight
            data = _bytes(label, value)
            state.update(data)
            weight += len(data)

        def mark() -> None:
            points.append(_Point(state.copy().digest(), weight))

        feed(b"model", request.get("model"))
        for label, field in ((b"tools", "tools"), (b"system", "system")):
            if request.get(field):
                feed(label, request[field])
                mark()
        messages = request.get("messages")
        messages = (
            [m for m in messages if isinstance(m, dict)] if isinstance(messages, list) else []
        )
        for number, message in enumerate(messages):
            feed(b"role", str(message.get("role")))
            content = message.get("content")
            blocks = content if isinstance(content, list) else [content]
            last = number == len(messages) - 1
            for index, block in enumerate(blocks):
                if last and index == len(blocks) - 1 and index > 0:
                    mark()  # everything but the new question
                feed(b"block", block)
            mark()  # the end of this message, or of the whole request
        return points[-MAX_POINTS:], weight

    # --- the rule --------------------------------------------------------------------------

    def _forget(self, now: float) -> None:
        while self._seen:
            key, sightings = next(iter(self._seen.items()))
            if now - sightings[-1].at <= WINDOW_S:
                break
            del self._seen[key]
        while len(self._seen) > self._max_entries:
            self._seen.popitem(last=False)

    def advise(self, request: dict[str, Any], record: RequestRecord) -> CacheAdvice | None:
        """Note that this request was answered, and say if it is a repeat worth a remark.

        Call it only for a request that reached Anthropic and got a reply.
        """
        total = record.tokens_after
        if not total or not isinstance(request, dict):
            return None  # no real count: an estimate alone could be far off
        points, weight = self._points(request)
        if not points or not weight:
            return None
        now = self._clock()
        self._forget(now)

        sighting = _Sighting(
            now,
            wrote_5m=(record.cache_creation_5m_input_tokens or 0) > 0,
            wrote_1h=(record.cache_creation_1h_input_tokens or 0) > 0,
            read=(record.cache_read_input_tokens or 0) > 0,
        )
        best: tuple[int, bytes, list[_Sighting]] | None = None
        for point in points:
            size = min(total, round(total * point.weight / weight))
            if size < MIN_TOKENS:
                continue
            earlier = [s for s in self._seen.get(point.digest, []) if now - s.at <= WINDOW_S]
            if earlier and (best is None or size > best[0]):
                best = (size, point.digest, earlier)
            self._seen[point.digest] = [*earlier, sighting]
            self._seen.move_to_end(point.digest)
        self._forget(now)

        if best is None or sighting.read or sighting.wrote_1h:
            return None  # new, or the cache is already being read or already lasts an hour
        size, digest, earlier = best
        return self._advice(record, total, size, digest, [*earlier, sighting])

    def _advice(
        self,
        record: RequestRecord,
        total: int,
        size: int,
        digest: bytes,
        seen: list[_Sighting],
    ) -> CacheAdvice | None:
        gaps = [later.at - earlier.at for earlier, later in zip(seen, seen[1:], strict=False)]
        longest = max(gaps)
        if longest > LONG_GAP_S:
            return None  # a 1h cache would have expired before the next use too
        count = len(seen)
        ttl = "5m" if longest <= SHORT_GAP_S else "1h"
        basis = "repeats"
        previous, current = seen[-2], seen[-1]
        if previous.wrote_5m and not previous.read and current.wrote_5m:
            ttl, basis = "1h", "usage"  # the 5m entry was paid for twice and never read

        saving = None
        price = price_of(record.model, total)
        if price:
            write = price.write_5m if ttl == "5m" else price.write_1h
            per_million = count * price.input - (write + (count - 1) * price.read)
            saving = round(per_million * size / 1e6, 8)
        return CacheAdvice(
            ttl=ttl,
            basis=basis,  # pyright: ignore[reportArgumentType]
            fingerprint=digest.hex()[:8],
            sightings=count,
            est_tokens=size,
            saving_usd=saving,
            message=_message(ttl, basis, count, size, saving, longest),
        )


def _money(saving: float | None) -> str:
    """A saving, or a cost so far, in words. Never a minus sign, never a rounded-down zero."""
    if saving is None:
        return ""
    amount = abs(saving)
    shown = "less than $0.0001" if amount < 0.00005 else f"about ${amount:.4f}"
    if saving >= 0:
        return f", saving {shown} at today's prices"
    return f", costing {shown} more until then at today's prices"


def _message(ttl: str, basis: str, count: int, size: int, saving: float | None, gap: float) -> str:
    minutes = round(gap / 60)
    if basis == "usage":
        return (
            f"A 5m cache write of about {size} tokens was paid for twice without a read in "
            f"between (up to {minutes} min apart). A 1h cache may have been read instead. "
            "The proxy does not add cache markers."
        )
    start = (
        f"The same content of about {size} tokens has now come {count} times within an hour "
        f"(up to {minutes} min apart)."
    )
    if count >= 3 or (ttl == "5m" and count >= 2):
        return (
            f"{start} A {ttl} cache write would have repaid itself by now{_money(saving)}. "
            "The proxy does not add cache markers."
        )
    use = "second" if ttl == "5m" else "third"
    return (
        f"{start} A {ttl} cache write may repay itself from the {use} use{_money(saving)}. "
        "The proxy does not add cache markers."
    )
