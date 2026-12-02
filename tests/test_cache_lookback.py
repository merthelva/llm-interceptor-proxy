"""Tests for the cache lookback warning rule, with hand-made requests.

Anthropic looks back from a cache marker over at most 20 positions, counting the marker's own,
for something an earlier request cached. Entries are written only at markers. The proxy cannot
see what was cached, so it asks one thing: did its own changes push a likely earlier cache
point (the end of the tools, the system prompt, or an earlier user message) out of reach?

JS analogy: unit tests for a pure function.
"""

import copy

import pytest

from llm_interceptor_proxy.cache_lookback import find_cache_warning

MARK = {"cache_control": {"type": "ephemeral"}}


def text(marked: bool = False, words: str = "x") -> dict:
    return {"type": "text", "text": words} | (MARK if marked else {})


def convo(*last: dict, system: object = None, history: list | None = None, **top: object) -> dict:
    """Two earlier messages, then a user message made of the blocks in `last`."""
    messages = history or [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
    ]
    request: dict = {"messages": [*messages, {"role": "user", "content": list(last)}], **top}
    if system is not None:
        request["system"] = system
    return request


def grown(count: int, marked: bool = True) -> dict:
    """The last message has `count` blocks, the final one marked. The marker's position is
    count + 1, and the earlier user message ends at position 0."""
    return convo(*[text() for _ in range(count - 1)], text(marked))


def level(original: dict, optimized: dict) -> str | None:
    warning = find_cache_warning(original, optimized)
    return warning.level if warning else None


# --- the window: the marker's own position and the 19 before it ----------------------------


def test_an_earlier_point_19_positions_back_is_still_reachable() -> None:
    assert find_cache_warning(grown(2), grown(18)) is None


def test_an_earlier_point_20_positions_back_is_out_of_reach() -> None:
    warning = find_cache_warning(grown(2), grown(19))
    assert warning is not None
    assert (warning.level, warning.lost_point, warning.kept_point) == (
        "all",
        "end of messages[0]",
        None,
    )


def test_a_request_the_proxy_did_not_change_has_no_warning() -> None:
    assert find_cache_warning(grown(30), grown(30)) is None
    assert find_cache_warning(grown(2), grown(2)) is None


# --- what the proxy is not to blame for ----------------------------------------------------


def test_no_cache_marker_means_no_warning() -> None:
    assert find_cache_warning(grown(2, marked=False), grown(40, marked=False)) is None


def test_a_point_that_was_out_of_reach_already_is_not_blamed_on_the_proxy() -> None:
    assert find_cache_warning(grown(25), grown(40)) is None


def test_blocks_added_before_the_latest_point_do_not_matter() -> None:
    """A converted PDF in an old message is part of what the earlier request cached too."""

    def with_old_pdf(blocks: int) -> dict:
        history = [
            {"role": "user", "content": [text() for _ in range(blocks)]},
            {"role": "assistant", "content": "answer"},
        ]
        return convo(text(marked=True), history=history)

    assert find_cache_warning(with_old_pdf(2), with_old_pdf(30)) is None


# --- levels --------------------------------------------------------------------------------


def test_a_fixed_system_marker_keeps_an_older_point_in_reach() -> None:
    def request(blocks: int) -> dict:
        return convo(*[text() for _ in range(blocks)], text(True), system=[text(True)])

    warning = find_cache_warning(request(1), request(25))
    assert warning is not None
    assert (warning.level, warning.lost_point, warning.kept_point) == (
        "recent",
        "end of messages[0]",
        "system",
    )


def test_the_message_names_the_lost_point_and_says_may() -> None:
    warning = find_cache_warning(grown(2), grown(30))
    assert warning is not None
    assert "end of messages[0]" in warning.message
    assert "may" in warning.message


def test_the_message_for_recent_names_the_point_that_is_still_in_reach() -> None:
    def request(blocks: int) -> dict:
        return convo(*[text() for _ in range(blocks)], text(True), system=[text(True)])

    warning = find_cache_warning(request(1), request(25))
    assert warning is not None and "system" in warning.message


# --- where the earlier cache points are ----------------------------------------------------


def test_the_last_user_message_is_not_an_earlier_point() -> None:
    request = {"messages": [{"role": "user", "content": [text() for _ in range(1)] + [text(True)]}]}
    bigger = {"messages": [{"role": "user", "content": [text() for _ in range(40)] + [text(True)]}]}
    assert find_cache_warning(request, bigger) is None


def test_an_assistant_message_is_not_an_earlier_point() -> None:
    def request(blocks: int) -> dict:
        return {
            "messages": [
                {"role": "assistant", "content": [text()]},
                {"role": "user", "content": [text() for _ in range(blocks)] + [text(True)]},
            ]
        }

    assert find_cache_warning(request(1), request(40)) is None


def test_the_end_of_the_system_prompt_is_a_point() -> None:
    def request(blocks: int) -> dict:
        return {
            "system": [text()],
            "messages": [
                {"role": "user", "content": [text() for _ in range(blocks)] + [text(True)]}
            ],
        }

    warning = find_cache_warning(request(1), request(25))
    assert warning is not None and warning.lost_point == "system"
    # A first request with a system prompt can warn before anything was ever cached.


def test_the_end_of_the_tools_is_a_point() -> None:
    def request(blocks: int) -> dict:
        return {
            "tools": [{"name": "a", "input_schema": {}}, {"name": "b", "input_schema": {}}],
            "messages": [
                {"role": "user", "content": [text() for _ in range(blocks)] + [text(True)]}
            ],
        }

    warning = find_cache_warning(request(1), request(25))
    assert warning is not None and warning.lost_point == "tools"


def test_a_marker_on_a_tool_or_the_system_prompt_counts() -> None:
    def request(blocks: int) -> dict:
        return {
            "tools": [{"name": "a", "input_schema": {}} | MARK],
            "messages": [{"role": "user", "content": [text() for _ in range(blocks)]}],
        }

    assert find_cache_warning(request(2), request(40)) is None  # the tools end at the marker


# --- automatic caching ---------------------------------------------------------------------


def test_automatic_caching_puts_the_marker_on_the_last_block() -> None:
    assert level(grown(2, marked=False) | MARK, grown(30, marked=False) | MARK) == "all"


@pytest.mark.parametrize(
    "ineligible",
    [
        {"type": "thinking", "thinking": "hmm", "signature": "s"},
        {"type": "text", "text": ""},
    ],
)
def test_automatic_caching_walks_back_over_a_last_block_that_cannot_be_cached(
    ineligible: dict,
) -> None:
    def request(blocks: int) -> dict:
        return convo(*[text() for _ in range(blocks)], ineligible) | MARK

    # The marker is on the block before the ineligible one: that is position blocks + 1.
    assert level(request(17), request(17)) is None
    assert find_cache_warning(request(2), request(18)) is None  # in reach at 19
    assert level(request(2), request(19)) == "all"  # 20 positions back


# --- tool results --------------------------------------------------------------------------


def test_a_run_of_tool_results_counts_as_one_position() -> None:
    def request(results: int) -> dict:
        blocks = [
            {"type": "tool_result", "tool_use_id": str(i), "content": "r"} for i in range(results)
        ]
        return convo(*blocks, text(True))

    assert find_cache_warning(request(1), request(30)) is None


def test_blocks_inside_a_tool_result_are_not_counted_separately() -> None:
    """Anthropic does not say how they count. Version one assumes the tool result is one."""

    def request(inner: int) -> dict:
        result = {
            "type": "tool_result",
            "tool_use_id": "t",
            "content": [text() for _ in range(inner)],
        }
        return convo(result | MARK)

    assert find_cache_warning(request(1), request(30)) is None


def test_a_marker_inside_a_tool_result_marks_the_tool_result() -> None:
    inner = {"type": "tool_result", "tool_use_id": "t", "content": [text(True)]}
    far = convo(*[text() for _ in range(30)], inner)
    near = convo(inner)
    assert find_cache_warning(near, far) is not None


# --- safety --------------------------------------------------------------------------------


def test_the_requests_are_not_changed() -> None:
    original, optimized = grown(2), grown(30)
    before = copy.deepcopy((original, optimized))
    find_cache_warning(original, optimized)
    assert (original, optimized) == before


@pytest.mark.parametrize(
    "odd",
    [
        {},
        {"messages": None},
        {"messages": "text"},
        {"messages": [None, 5, "x", {"role": "user"}]},
        {"messages": [{"role": "user", "content": None}]},
        {"messages": [{"role": "user", "content": [None, 3, "x", [], {"type": 7}]}]},
        {"messages": [{"role": "user", "content": [text(True)]}], "system": 5},
        {"messages": [{"role": "user", "content": [text(True)]}], "tools": "x"},
        {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": 5}]}]},
    ],
)
def test_a_malformed_request_gives_no_warning_and_no_error(odd: dict) -> None:
    assert find_cache_warning(odd, grown(30)) is None
    assert find_cache_warning(grown(2), odd) is None
    assert find_cache_warning(odd, odd) is None
