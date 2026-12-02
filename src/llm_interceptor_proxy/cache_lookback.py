"""Warns when the proxy's own changes may push an earlier cache entry out of a marker's reach.

Anthropic looks back from each cache marker over at most 20 positions, counting the marker's
own, for something an earlier request cached. Entries are written only at markers. The proxy
turns one PDF block into many, which can push an earlier entry beyond that window, so it is
written again instead of read.

The proxy cannot see what was cached. It looks at the places where an earlier request most
likely ended a cache entry: the end of the tools, the end of the system prompt, and the end of
each earlier user message. Of those, it asks which the markers could reach in the request as
sent, and which they can reach now. It only speaks when its own changes took away the latest
one. So it can be wrong both ways. See the README.

Counting follows Anthropic's prompt caching page, with these assumptions, because the page does
not say: each tool is one position, a plain string is one position, a thinking block is one
position, and blocks inside a tool result are not counted separately. A run of consecutive
`tool_use` blocks, or of `tool_result` blocks, is one position, as the page says.

JS analogy: a pure function over two plain objects, with no side effects.
"""

from dataclasses import dataclass
from typing import Any

from llm_interceptor_proxy.models import CacheWarning

WINDOW = 20  # the marker's own position and the 19 before it

_RUNS = ("tool_use", "tool_result")
# Blocks that automatic caching cannot put a marker on: it walks back to the one before.
_NOT_CACHEABLE = ("thinking", "redacted_thinking")


@dataclass(frozen=True)
class _Position:
    marked: bool
    cacheable: bool


def _marked(block: dict[str, Any]) -> bool:
    if "cache_control" in block:
        return True
    inner = block.get("content") if block.get("type") == "tool_result" else None
    return isinstance(inner, list) and any(
        isinstance(item, dict) and "cache_control" in item for item in inner
    )


def _cacheable(block: dict[str, Any]) -> bool:
    if block.get("type") in _NOT_CACHEABLE:
        return False
    return not (block.get("type") == "text" and block.get("text") == "")


def _section(content: object, strings: bool = True) -> list[_Position]:
    """The positions that one tools, system or message value takes up, in order."""
    if isinstance(content, str):
        return [_Position(False, True)] if strings and content else []
    positions: list[_Position] = []
    run: object = None
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue  # not a usable block: the API would reject the request itself
        kind = block.get("type")
        marked = _marked(block)
        if kind in _RUNS and kind == run:
            positions[-1] = _Position(positions[-1].marked or marked, True)
        else:
            positions.append(_Position(marked, _cacheable(block)))
        run = kind
    return positions


def _layout(request: dict[str, Any]) -> tuple[list[int], dict[str, int]]:
    """Where the markers are, and where the likely earlier cache points are (by name)."""
    positions: list[_Position] = []
    points: dict[str, int] = {}

    def add(name: str | None, section: list[_Position]) -> None:
        positions.extend(section)
        if name and section:
            points[name] = len(positions) - 1

    add("tools", _section(request.get("tools"), strings=False))
    add("system", _section(request.get("system")))
    messages = request.get("messages")
    messages = messages if isinstance(messages, list) else []
    users = [
        index
        for index, message in enumerate(messages)
        if isinstance(message, dict) and message.get("role") == "user"
    ]
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        # The last user message is the new one. An earlier request ended with each other.
        earlier = message.get("role") == "user" and index != users[-1]
        add(f"end of messages[{index}]" if earlier else None, _section(message.get("content")))

    markers = [number for number, position in enumerate(positions) if position.marked]
    if isinstance(request.get("cache_control"), dict):  # automatic caching: the last block
        eligible = [number for number, position in enumerate(positions) if position.cacheable]
        if eligible:
            markers.append(eligible[-1])
    return markers, points


def _reachable(point: int, markers: list[int]) -> bool:
    return any(0 <= marker - point < WINDOW for marker in markers)


def _message(lost: str, kept: str | None) -> str:
    start = (
        f"The proxy added blocks, so the latest earlier cache point ({lost}) may now be out of "
        "reach of your cache marker."
    )
    if kept is None:
        return (
            f"{start} The earlier cache may be written again instead of read. Keep a marker "
            "where the earlier cached content ends."
        )
    return (
        f"{start} An older point ({kept}) still is within reach, so part of the earlier cache "
        "may be written again instead of read."
    )


def find_cache_warning(original: dict[str, Any], optimized: dict[str, Any]) -> CacheWarning | None:
    """A warning if the proxy's changes may have cost the request its earlier cache.

    `original` is what the client sent, `optimized` what the proxy would send. Neither is
    changed. A request that is not well formed gives no warning.
    """
    markers_before, points_before = _layout(original)
    markers_after, points_after = _layout(optimized)
    could = [name for name, point in points_before.items() if _reachable(point, markers_before)]
    if not could or any(name not in points_after for name in could):
        return None  # nothing was reachable, or the two requests cannot be compared
    reach_after = {name: _reachable(points_after[name], markers_after) for name in could}
    latest = could[-1]  # the points are in the order of the request
    if reach_after[latest]:
        return None
    kept = next((name for name in reversed(could) if reach_after[name]), None)
    return CacheWarning(
        level="all" if kept is None else "recent",
        lost_point=latest,
        kept_point=kept,
        message=_message(latest, kept),
    )
