"""Tests `scripts/grading.py`: what counts as the right answer, which replies can be
checked at all, and reading the judge. Every reply here is made up.

JS analogy: unit tests for a test runner's own assertion helpers.
"""

import importlib
from pathlib import Path
from types import ModuleType

import pytest

PROJECT = Path(__file__).parents[1]


@pytest.fixture
def grading(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(PROJECT / "scripts"))
    return importlib.import_module("grading")


@pytest.fixture
def accepted(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """The real accepted forms of the real file cases."""
    monkeypatch.syspath_prepend(str(PROJECT / "scripts"))
    cases = importlib.import_module("make_fixtures").CASES
    return {case["id"]: [case["expected"], *case.get("accept", [])] for case in cases}


# Wrong answers that the spec's "contains" check passed.
@pytest.mark.parametrize(
    ("expected", "answer"),
    [
        ("alt", "I don't know which attribute provides alternative text."),
        ("#", "# Answer\nComments start with //."),
        ("Q4", "The chart shows Q1, Q2, Q3 and Q4, but I cannot tell which is highest."),
        ("SHIPPED", "The order has not been shipped yet."),
        ("340", "Widget B: 3,400 units."),
        ("340", "Widget A 120, Widget B 75, Widget C 340."),
        ("340", "3,400"),
        ("7,412", "The value is 17,412."),
        ("7,412", "17,412"),
        ("4,250", "14,250"),
        ("SHIPPED", "NOT SHIPPED"),
        ("95", "950"),
        ("95", "9.5"),
        ("1.8 million", "18 million"),
        # The page also holds the corrected spelling, one line further down.
        ("Alph", "Alpha"),
        ("five", "twenty-five"),
    ],
)
def test_a_wrong_answer_that_contains_the_right_one_fails(
    grading: ModuleType, expected: str, answer: str
) -> None:
    assert not grading.matches(answer, [expected])


@pytest.mark.parametrize(
    ("case", "answer"),
    [
        ("two_column", "$1.8M"),
        ("two_column", "$1,800,000"),
        ("two_column", "**1.8** million."),
        ("two_column", "1.8 Million Dollars"),
        ("mixed_table", "340."),
        ("mixed_table", "`340`\n"),
        ("screenshot_borders", "**Shipped**"),
        ("text_only", "# Blue Heron"),
        ("complex_table", "7412"),
        ("complex_table_islands", "3,278 kEUR"),
        ("large_photo", "€4,250"),
        ("scanned", "__KX-55821__"),
        ("mixed_chart", "  95  "),
        ("web_python_wiki", "Five-fold."),
        ("web_python_wiki", "5×"),
        ("web_python_tutorial", '`"Alph"`'),
        ("web_python_tutorial", "'Alph'"),
        ("web_mdn_img", "The time is 12:45"),
        ("web_mdn_img", '"The time is 12:45."'),
        ("web_mdn_img", '"The time is 12:45".'),
    ],
)
def test_a_right_answer_in_an_accepted_form_passes(
    grading: ModuleType, accepted: dict[str, list[str]], case: str, answer: str
) -> None:
    assert grading.matches(answer, accepted[case])


def test_extra_words_fail_and_an_answer_of_only_a_mark_survives(grading: ModuleType) -> None:
    # The known cost of comparing the whole answer. The report shows every answer.
    assert not grading.matches("The value is 340.", ["340"])
    assert grading.matches("#", ["#"])
    assert not grading.matches("", [""])
    # Only one final period is removed.
    assert not grading.matches("340..", ["340"])


def reply(*content: dict, stop: object = "end_turn", **more) -> dict:
    return {"content": list(content), "stop_reason": stop, "usage": {"output_tokens": 7}, **more}


def block(words: str) -> dict:
    return {"type": "text", "text": words}


def test_only_text_blocks_are_read(grading: ModuleType) -> None:
    thinking = {"type": "thinking", "thinking": "999", "text": "999", "signature": "x"}
    assert grading.read_answer(reply(thinking, block("3"), block("40"))) == (
        "340",
        "end_turn",
        7,
        None,
    )


@pytest.mark.parametrize(
    ("payload", "problem"),
    [
        (reply(block("340"), stop="max_tokens"), "cut off at the token limit"),
        (reply(block("340"), stop="refusal"), "the model refused"),
        (reply(block("340"), stop="pause_turn"), "unexpected stop reason: pause_turn"),
        (reply(block("340"), stop=None), "unexpected stop reason: None"),
        (reply(block("  \n")), "empty answer"),
        (reply({"type": "thinking", "thinking": "340"}), "empty answer"),
        ({"type": "error"}, "the reply had no content"),
        (None, "the reply had no content"),
    ],
)
def test_an_unfinished_or_empty_reply_is_not_a_usable_answer(
    grading: ModuleType, payload: object, problem: str
) -> None:
    assert grading.read_answer(payload)[3] == problem


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        ('{"equivalent": true, "reason": "same"}', (True, "same")),
        ('```json\n{"equivalent": false, "reason": "differs"}\n```', (False, "differs")),
        ('{"equivalent": true, "reason": "both say {x}"} {"equivalent": false}', None),
        ('{"equivalent": true}', (True, "")),
    ],
)
def test_the_judge_verdict_is_read(grading: ModuleType, text: str, verdict: tuple | None) -> None:
    found = grading.parse_judge(text)
    expected = verdict or (True, "both say {x}")
    assert (found["equivalent"], found["reason"]) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "yes, they are equivalent",
        '{"equivalent": "true", "reason": "text, not a yes"}',
        '{"equivalent": 1}',
        '{"equivalent": null}',
        '{"reason": "no verdict"}',
        '{"equivalent": true',
        "{equivalent: true}",
        # Only the object at the FIRST "{" is read, never a later one.
        'Format {x}: {"equivalent": true}',
    ],
)
def test_an_unclear_verdict_is_never_a_pass(grading: ModuleType, text: str) -> None:
    assert grading.parse_judge(text) == {"equivalent": None, "reason": "judge_error"}


def test_the_judge_prompt_is_the_spec_text(grading: ModuleType) -> None:
    assert grading.judge_prompt("Q {x}?", "ref {0}", "cand") == (
        "You are grading whether two answers to the same question are equivalent in meaning "
        "and factual content.\nQuestion: Q {x}?\nReference answer: ref {0}\n"
        'Candidate answer: cand\nReply with JSON only: {"equivalent": true|false, '
        '"reason": "<one sentence>"}'
    )


def sent(*blocks: str) -> dict:
    return {"messages": [{"role": "user", "content": [block(words) for words in blocks]}]}


def test_evidence_is_looked_for_in_the_page_text_only(grading: ModuleType) -> None:
    question = "Did Guido van Rossum design it?"
    page = '<fetched_page url="https://site.test/a">\nDesigned by   GUIDO\nvan Rossum.\n'
    assert grading.evidence_in_request(sent(question, page), "Guido van Rossum") is True
    cut = '<fetched_page url="https://site.test/a">\nSomething else.\n'
    assert grading.evidence_in_request(sent(question, cut), "Guido van Rossum") is False
    # No page block at all: unknown, which is not the same as "not sent".
    assert grading.evidence_in_request(sent(question), "Guido van Rossum") is None
    assert grading.evidence_in_request(None, "x") is None
