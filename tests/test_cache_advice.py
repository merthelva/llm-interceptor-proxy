"""Tests for the caching pay-off advice, with a fake clock and hand-made requests.

The advice says when a large block that keeps coming back would have repaid a cache write.
It sees only hashes of what was sent, and the reply's usage. It never changes a request.

Prices used below (official pricing page, fetched 2026-12-02), per million tokens:
Sonnet 5.5: input 2, 5m write 2.50, 1h write 4, read 0.10.
Haiku 5.5, prompts up to 100k tokens: 0.10, 0.125, 0.20, 0.01. Over 100k: 0.50, 0.625, 1, 0.05.

JS analogy: unit tests for a small stateful class, with a fake timer like `vi.useFakeTimers`.
"""

import copy
import json
import re
from typing import Any

import pytest

from llm_interceptor_proxy.cache_advice import PrefixHistory
from llm_interceptor_proxy.models import CacheAdvice, RequestRecord

SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"
SECRET = "Delivery note, goods arrive on Monday."
BIG = (SECRET + " ") * 400  # about 15,600 characters: the large block that comes back
MARK = {"type": "ephemeral", "ttl": "5m"}


class Clock:
    """A clock that only moves when a test says so. Starts well past zero."""

    def __init__(self) -> None:
        self.now = 10_000.0

    def __call__(self) -> float:
        return self.now

    def wait(self, minutes: float) -> None:
        self.now += minutes * 60


def request(
    question: str = "What day?",
    *,
    model: str = SONNET,
    system: str = "You are a careful assistant.",
    big: str = BIG,
    mark: dict | None = None,
) -> dict:
    """One user message: the large block, then a short question that changes every time."""
    block: dict = {"type": "text", "text": big} | ({"cache_control": mark} if mark else {})
    return {
        "model": model,
        "max_tokens": 16,
        "system": system,
        "messages": [{"role": "user", "content": [block, {"type": "text", "text": question}]}],
    }


def record(*, model: str = SONNET, tokens: int | None = 5200, **fields: Any) -> RequestRecord:
    """The log line of a request that got a reply. `fields` are the cache usage numbers."""
    return RequestRecord(
        request_id="r",
        timestamp="t",
        tag=None,
        model=model,
        stream=False,
        count_only=False,
        policy={},
        tokens_before=None,
        tokens_after=tokens,
        tokens_before_estimated=False,
        saved_tokens=None,
        saved_pct=None,
        actual_input_tokens=None,
        upstream_status=200,
        timings_ms={},
        decisions=[],
        errors=[],
        **fields,  # pyright: ignore[reportArgumentType]
    )


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def history(clock: Clock) -> PrefixHistory:
    return PrefixHistory(clock=clock)


def send_all(
    history: PrefixHistory,
    clock: Clock,
    gaps: list[float],
    *,
    model: str = SONNET,
    tokens: int | None = 5200,
) -> CacheAdvice | None:
    """Send the large block once, then once more after each gap (minutes). The last advice."""
    advice = None
    for number, gap in enumerate([0, *gaps]):
        clock.wait(gap)
        advice = history.advise(
            request(f"Question {number}", model=model), record(model=model, tokens=tokens)
        )
    return advice


def whole(advice: CacheAdvice | None) -> CacheAdvice:
    assert advice is not None, "expected advice, got none"
    return advice


# --- when there is nothing to say -----------------------------------------------------------


def test_the_first_time_a_block_is_seen_gives_no_advice(history: PrefixHistory) -> None:
    assert history.advise(request(), record()) is None


def test_a_different_large_block_is_a_new_block(history: PrefixHistory, clock: Clock) -> None:
    history.advise(request(), record())
    clock.wait(10)
    assert history.advise(request(big="Another text entirely. " * 700), record()) is None


def test_a_changed_system_prompt_is_a_new_prefix(history: PrefixHistory, clock: Clock) -> None:
    # The cache matches a prefix from the start, so the same block after a new system prompt
    # would not be read from it either.
    history.advise(request(system="You are a careful assistant."), record())
    clock.wait(10)
    assert history.advise(request(system="You answer in French."), record()) is None


# --- the break-even rule: 1 hour pays from the third use -----------------------------------


def test_a_second_sighting_says_1h_may_pay_from_the_third_use(
    history: PrefixHistory, clock: Clock
) -> None:
    advice = whole(send_all(history, clock, [10]))
    assert (advice.ttl, advice.basis, advice.sightings) == ("1h", "repeats", 2)
    assert "third use" in advice.message and "may" in advice.message


def test_after_two_sightings_the_1h_cache_has_not_repaid_yet(
    history: PrefixHistory, clock: Clock
) -> None:
    advice = whole(send_all(history, clock, [10]))
    # Sonnet: 2 uses cost 4.00 per MTok uncached, 4.10 with a 1h write and one read.
    assert advice.saving_usd == pytest.approx(-0.10 * advice.est_tokens / 1e6, rel=1e-3)


def test_a_third_sighting_says_1h_would_have_repaid(history: PrefixHistory, clock: Clock) -> None:
    advice = whole(send_all(history, clock, [10, 20]))
    assert (advice.ttl, advice.sightings) == ("1h", 3)
    assert "would have" in advice.message
    # Sonnet: 3 uses cost 6.00 per MTok uncached, 4 + 2 * 0.10 = 4.20 with a 1h write.
    assert advice.saving_usd == pytest.approx(1.80 * advice.est_tokens / 1e6, rel=1e-3)


def test_gaps_under_5_minutes_say_5m(history: PrefixHistory, clock: Clock) -> None:
    advice = whole(send_all(history, clock, [2, 2]))
    assert (advice.ttl, advice.sightings) == ("5m", 3)
    # Sonnet: 6.00 uncached against 2.50 + 2 * 0.10 = 2.70.
    assert advice.saving_usd == pytest.approx(3.30 * advice.est_tokens / 1e6, rel=1e-3)


def test_the_longest_gap_decides_the_lifetime(history: PrefixHistory, clock: Clock) -> None:
    assert whole(send_all(history, clock, [2, 20])).ttl == "1h"


@pytest.mark.parametrize(("gap", "ttl"), [(4.0, "5m"), (4.01, "1h"), (55.0, "1h"), (55.01, None)])
def test_the_gap_boundaries(gap: float, ttl: str | None) -> None:
    # 4 minutes keeps a margin below the 5 that a 5m cache lasts, and 55 one below the 60.
    clock = Clock()
    advice = send_all(PrefixHistory(clock=clock), clock, [gap])
    assert (advice.ttl if advice else None) == ttl


def test_a_gap_over_an_hour_starts_the_count_again(history: PrefixHistory, clock: Clock) -> None:
    assert send_all(history, clock, [70]) is None
    clock.wait(10)
    advice = whole(history.advise(request("Later"), record()))
    assert advice.sightings == 2  # the sighting before the long gap is forgotten


# --- the size rule -------------------------------------------------------------------------


def test_small_blocks_are_not_worth_a_remark(history: PrefixHistory, clock: Clock) -> None:
    assert send_all(history, clock, [10, 10], tokens=900) is None


def test_a_block_over_the_margin_is_worth_one(history: PrefixHistory, clock: Clock) -> None:
    advice = whole(send_all(history, clock, [10], tokens=1100))
    assert 1024 <= advice.est_tokens <= 1100


def test_the_estimate_never_exceeds_the_real_count_of_the_whole_request(
    history: PrefixHistory, clock: Clock
) -> None:
    advice = whole(send_all(history, clock, [10], tokens=5200))
    assert 1024 <= advice.est_tokens <= 5200


def test_without_a_real_count_there_is_no_advice(history: PrefixHistory, clock: Clock) -> None:
    assert send_all(history, clock, [10, 10], tokens=None) is None


# --- prices --------------------------------------------------------------------------------


def test_haiku_up_to_100k_tokens(history: PrefixHistory, clock: Clock) -> None:
    advice = whole(send_all(history, clock, [10, 20], model=HAIKU))
    # 3 * 0.10 = 0.30 uncached; 0.20 + 2 * 0.01 = 0.22 with a 1h write.
    assert advice.saving_usd == pytest.approx(0.08 * advice.est_tokens / 1e6, rel=1e-3)


def test_haiku_over_100k_tokens_uses_the_higher_prices(
    history: PrefixHistory, clock: Clock
) -> None:
    advice = whole(send_all(history, clock, [10, 20], model=HAIKU, tokens=150_000))
    # 3 * 0.50 = 1.50 uncached; 1.00 + 2 * 0.05 = 1.10 with a 1h write.
    assert advice.saving_usd == pytest.approx(0.40 * advice.est_tokens / 1e6, rel=1e-3)


@pytest.mark.parametrize("model", ["claude-haiku-5-5-20261001", "claude-sonnet-5-5-20261001"])
def test_a_dated_model_name_finds_its_prices(model: str) -> None:
    clock = Clock()
    advice = whole(send_all(PrefixHistory(clock=clock), clock, [10], model=model))
    assert advice.saving_usd is not None


@pytest.mark.parametrize("model", ["claude-sonnet-5", "claude-opus-5-5", "something-else"])
def test_an_unknown_price_gives_advice_without_dollars(model: str) -> None:
    clock = Clock()
    advice = whole(send_all(PrefixHistory(clock=clock), clock, [10], model=model))
    assert (advice.ttl, advice.saving_usd) == ("1h", None)


# --- what the reply's usage shows ----------------------------------------------------------

WROTE_5M: dict[str, Any] = {
    "cache_creation_input_tokens": 5000,
    "cache_creation_5m_input_tokens": 5000,
}


def test_two_5m_writes_without_a_read_say_1h_would_have_read(
    history: PrefixHistory, clock: Clock
) -> None:
    history.advise(request(mark=MARK), record(cache_read_input_tokens=0, **WROTE_5M))
    clock.wait(10)
    advice = whole(
        history.advise(request("Other", mark=MARK), record(cache_read_input_tokens=0, **WROTE_5M))
    )
    assert (advice.basis, advice.ttl) == ("usage", "1h")
    assert "5m" in advice.message and "without" in advice.message


def test_the_same_two_requests_without_usage_are_only_repeats(
    history: PrefixHistory, clock: Clock
) -> None:
    history.advise(request(mark=MARK), record())
    clock.wait(10)
    assert whole(history.advise(request("Other", mark=MARK), record())).basis == "repeats"


def test_a_cache_that_is_being_read_gets_no_advice(history: PrefixHistory, clock: Clock) -> None:
    reading = record(cache_read_input_tokens=5000)
    for number in range(4):
        clock.wait(3)
        assert history.advise(request(f"Question {number}", mark=MARK), reading) is None


# --- privacy and limits --------------------------------------------------------------------


def test_the_advice_holds_no_content_and_only_a_short_fingerprint(
    history: PrefixHistory, clock: Clock
) -> None:
    advice = whole(send_all(history, clock, [10]))
    text = json.dumps(advice.model_dump())
    assert "Delivery" not in text and "careful assistant" not in text
    assert re.fullmatch(r"[0-9a-f]{8}", advice.fingerprint)


def test_every_history_has_its_own_key() -> None:
    # So a logged fingerprint cannot be used to check a guess about a file's content.
    prints = []
    for _ in range(2):
        clock = Clock()
        prints.append(whole(send_all(PrefixHistory(clock=clock), clock, [10])).fingerprint)
    assert prints[0] != prints[1]


def test_the_history_stays_within_its_limit(clock: Clock) -> None:
    history = PrefixHistory(clock=clock, max_entries=50)
    for number in range(200):
        history.advise(request(big=f"Unique text {number}. " * 600), record())
    assert 0 < history.size <= 50


def test_entries_older_than_an_hour_are_dropped(history: PrefixHistory, clock: Clock) -> None:
    for number in range(5):
        history.advise(request(big=f"Unique text {number}. " * 600), record())
    clock.wait(120)
    history.advise(request(), record())
    assert history.size <= 6  # only what the last request itself added


def test_the_request_is_never_changed(history: PrefixHistory, clock: Clock) -> None:
    body = request(mark=MARK)
    before = copy.deepcopy(body)
    history.advise(body, record())
    clock.wait(10)
    history.advise(body, record())
    assert body == before


@pytest.mark.parametrize(
    "body",
    [{}, {"messages": "nope"}, {"messages": [None, 5]}, {"system": 3, "messages": [{"role": 1}]}],
)
def test_a_request_that_is_not_well_formed_gives_no_advice_and_no_error(
    history: PrefixHistory, body: dict
) -> None:
    assert history.advise(body, record()) is None


# --- a conversation that grows -------------------------------------------------------------


def test_a_follow_up_turn_finds_the_turn_before_it(history: PrefixHistory, clock: Clock) -> None:
    first = request("First question")
    history.advise(first, record())
    clock.wait(10)
    second = copy.deepcopy(first)
    second["messages"] += [
        {"role": "assistant", "content": "Monday."},
        {"role": "user", "content": [{"type": "text", "text": "And the day after?"}]},
    ]
    advice = whole(history.advise(second, record()))
    assert advice.est_tokens >= 1024 and advice.sightings == 2


# --- how the money is worded (found in the first paid check: "about $-0.0001") --------------


def test_a_cost_so_far_is_worded_as_a_cost_not_as_minus_dollars(
    history: PrefixHistory, clock: Clock
) -> None:
    message = whole(send_all(history, clock, [10])).message  # 2 uses: 1h has not repaid yet
    assert "$-" not in message
    assert re.search(r"cost(ing)? about \$0\.\d{4} more", message), message


def test_a_saving_is_named_as_a_saving(history: PrefixHistory, clock: Clock) -> None:
    message = whole(send_all(history, clock, [10, 20])).message
    assert re.search(r"saving about \$0\.\d{4}", message), message


def test_an_amount_too_small_to_show_is_not_shown_as_zero(
    history: PrefixHistory, clock: Clock
) -> None:
    # About 1,100 tokens on Haiku after 2 uses: the 1h write costs a thousandth of a cent more.
    message = whole(send_all(history, clock, [10], model=HAIKU, tokens=1100)).message
    assert "$0.0000" not in message and "less than $0.0001" in message, message
