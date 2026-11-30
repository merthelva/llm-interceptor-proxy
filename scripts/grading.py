"""How full mode reads and checks a reply. No network and no files.

Every reply here is untrusted text. It is only compared and stored, never run or obeyed.

JS analogy: the pure helper functions behind a test runner's assertions.
"""

import json
import re

_MARKDOWN_MARKS = re.compile(r"\*|`|__")
_HEADING = re.compile(r"^#{1,6}\s+")  # needs the space, so an answer such as "#" survives
_STOP_REASONS = {
    "max_tokens": "cut off at the token limit",
    "refusal": "the model refused",
}


def normalize(text: str) -> str:
    """Lowercase, without Markdown marks, one final period, commas or whitespace."""
    text = _MARKDOWN_MARKS.sub("", text.lower()).strip()
    text = _HEADING.sub("", text).removesuffix(".")
    return "".join(text.replace(",", "").split())


def matches(answer: str, accepted: list[str]) -> bool:
    """The WHOLE answer must be one of the accepted forms.

    "Contains" is not enough: "17,412" contains "7,412", and "not shipped" contains "shipped".
    """
    found = normalize(answer)
    return bool(found) and any(found == normalize(form) for form in accepted)


def read_answer(payload: object) -> tuple[str, str | None, int | None, str | None]:
    """(text, stop reason, output tokens, why the text is not a usable answer or None).

    Only text blocks are read: a reply can also hold thinking blocks, in front of the text.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("content"), list):
        return "", None, None, "the reply had no content"
    text = "".join(
        block["text"]
        for block in payload["content"]
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )
    stop = payload.get("stop_reason")
    stop = stop if isinstance(stop, str) else None
    usage = payload.get("usage")
    output = usage.get("output_tokens") if isinstance(usage, dict) else None
    output = output if isinstance(output, int) else None
    problem = None
    if stop != "end_turn":
        problem = _STOP_REASONS.get(stop or "", f"unexpected stop reason: {stop}")
    elif not text.strip():
        problem = "empty answer"
    return text, stop, output, problem


def judge_prompt(question: str, reference: str, candidate: str) -> str:
    return (
        "You are grading whether two answers to the same question are equivalent in meaning "
        "and factual content.\n"
        f"Question: {question}\n"
        f"Reference answer: {reference}\n"
        f"Candidate answer: {candidate}\n"
        'Reply with JSON only: {"equivalent": true|false, "reason": "<one sentence>"}'
    )


JUDGE_ERROR = {"equivalent": None, "reason": "judge_error"}


def parse_judge(text: str) -> dict:
    """The JSON object that starts at the first "{". Anything unclear is an error, never a pass."""
    start = text.find("{")
    if start < 0:
        return dict(JUDGE_ERROR)
    try:
        # A real JSON reader, so a "}" inside the reason does not end the object early.
        value, _ = json.JSONDecoder().raw_decode(text, start)
    except (ValueError, RecursionError):
        return dict(JUDGE_ERROR)
    if not isinstance(value, dict) or not isinstance(value.get("equivalent"), bool):
        return dict(JUDGE_ERROR)
    reason = value.get("reason")
    return {"equivalent": value["equivalent"], "reason": reason if isinstance(reason, str) else ""}


def _flat(text: str) -> str:
    return " ".join(text.casefold().split())


def _text_blocks(value: object) -> list[str]:
    if isinstance(value, list):
        return [text for item in value for text in _text_blocks(item)]
    if not isinstance(value, dict):
        return []
    if value.get("type") == "text" and isinstance(value.get("text"), str):
        return [value["text"]]
    return [text for item in value.values() for text in _text_blocks(item)]


def evidence_in_request(request: object, evidence: str) -> bool | None:
    """Whether `evidence` is in the web page text that was sent. None: there is none to search.

    Only the blocks the proxy added are searched. The question is the client's own text, and
    it often repeats words of the evidence.
    """
    messages = request.get("messages") if isinstance(request, dict) else None
    pages = [text for text in _text_blocks(messages) if text.startswith("<fetched_page ")]
    if not pages:
        return None
    return any(_flat(evidence) in _flat(page) for page in pages)
