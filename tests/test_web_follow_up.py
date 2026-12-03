# Fixtures are imported from other test files and then named as parameters, which F811 sees
# as a redefinition.
# ruff: noqa: F811
"""Tests that a page linked in an earlier message is added again on a follow-up question.

Without this, a follow-up that does not repeat the link reaches the model without the page,
and the model may guess. The page goes back where it was the first time, with the same bytes,
so the conversation the model sees does not change from one turn to the next.

JS analogy: integration tests with `msw`.
"""

import json
from pathlib import Path

import pytest
import respx
from fastapi.testclient import TestClient
from test_pipeline import fake as router  # noqa: F401
from test_pipeline import records
from test_web_optimizer import URL, article, picture, site  # noqa: F401

from llm_interceptor_proxy import page_memory

OTHER = "https://site.test/other"
QUESTION = f"Read {URL} please"


def body(*messages: dict) -> dict:
    return {"model": "claude-haiku-5-5", "max_tokens": 20, "messages": list(messages)}


def user(content: object) -> dict:
    return {"role": "user", "content": content}


def assistant(text: str = "Done.") -> dict:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def send(client: TestClient, fake: respx.MockRouter, request: dict, web: bool = True) -> list[dict]:  # noqa: F811
    """Sends one request and returns the messages as forwarded to Anthropic."""
    headers = {"X-Optimize-Web": "true"} if web else {}
    response = client.post("/v1/messages", json=request, headers=headers)
    assert response.status_code == 200, response.text
    return json.loads(fake["messages"].calls.last.request.content)["messages"]


def web_decisions(tmp_path: Path) -> list[dict]:
    return [d for d in records(tmp_path)[-1]["decisions"] if d["kind"] == "web"]


def two_turns(
    client: TestClient, router: respx.MockRouter, first: object = QUESTION
) -> tuple[list[dict], list[dict]]:
    """Turn 1 asks with the link; turn 2 asks a follow-up without it."""
    turn1 = send(client, router, body(user(first)))
    turn2 = send(
        client, router, body(user(first), assistant(), user("And when was it first released?"))
    )
    return turn1, turn2


@pytest.mark.parametrize("first", [QUESTION, [{"type": "text", "text": QUESTION}]])
def test_a_follow_up_without_the_link_gets_the_same_page_again(
    client: TestClient, router: respx.MockRouter, site: dict, in_process: None, first: object
) -> None:
    turn1, turn2 = two_turns(client, router, first)
    assert any("<fetched_page" in b.get("text", "") for b in turn1[0]["content"])
    # The earlier message is exactly what the model saw the first time.
    assert turn2[0] == turn1[0]
    assert turn2[2]["content"] == "And when was it first released?"  # the new message as sent
    assert site["asked"] == [URL]  # the page was not downloaded again


def test_a_page_added_again_is_logged(
    client: TestClient, router: respx.MockRouter, site: dict, in_process: None, tmp_path: Path
) -> None:
    two_turns(client, router)
    [decision] = web_decisions(tmp_path)
    assert decision["action"] == "reused"
    assert decision["details"]["urls"] == [URL]
    assert decision["details"]["message_index"] == 0


def test_pictures_come_back_unchanged(
    client: TestClient, router: respx.MockRouter, site: dict, in_process: None
) -> None:
    site[URL] = ("text/html", article('<img src="/one.png" alt="a">', paragraphs=300))
    site["https://site.test/one.png"] = ("image/png", picture())
    turn1, turn2 = two_turns(client, router)
    assert [b["type"] for b in turn1[0]["content"]] == ["text", "text", "image"]
    assert turn2[0] == turn1[0]
    assert site["asked"].count("https://site.test/one.png") == 1


def test_an_expired_page_is_downloaded_again(
    client: TestClient,
    router: respx.MockRouter,
    site: dict,
    in_process: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    send(client, router, body(user(QUESTION)))
    later = page_memory._now() + 3601
    monkeypatch.setattr(page_memory, "_now", lambda: later)
    turn2 = send(client, router, body(user(QUESTION), assistant(), user("And when?")))
    assert site["asked"] == [URL, URL]
    assert any("<fetched_page" in b.get("text", "") for b in turn2[0]["content"])
    [decision] = web_decisions(tmp_path)
    assert decision["action"] in ("optimized", "passthrough")
    assert decision["details"]["message_index"] == 0


def test_a_used_page_stays_for_another_hour(
    client: TestClient,
    router: respx.MockRouter,
    site: dict,
    in_process: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = page_memory._now()
    send(client, router, body(user(QUESTION)))
    for minutes in (50, 100):  # each use starts a new hour
        monkeypatch.setattr(page_memory, "_now", lambda m=minutes: start + m * 60)
        send(client, router, body(user(QUESTION), assistant(), user(f"Question at {minutes}?")))
    assert site["asked"] == [URL]


def test_an_empty_memory_downloads_again(
    client: TestClient, router: respx.MockRouter, site: dict, in_process: None, tmp_path: Path
) -> None:
    turn1 = send(client, router, body(user(QUESTION)))
    for file in (tmp_path / "cache" / "web").iterdir():  # as after deleting the folder
        file.unlink()
    turn2 = send(client, router, body(user(QUESTION), assistant(), user("And when?")))
    assert site["asked"] == [URL, URL]
    assert turn2[0] == turn1[0]  # the page has not changed, so neither has the message


def test_the_memory_is_a_file_and_old_files_are_removed(
    client: TestClient,
    router: respx.MockRouter,
    site: dict,
    in_process: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    send(client, router, body(user(QUESTION)))
    folder = tmp_path / "cache" / "web"
    [first] = list(folder.iterdir())
    later = page_memory._now() + 3601
    monkeypatch.setattr(page_memory, "_now", lambda: later)
    site[OTHER] = ("text/html", article())
    send(client, router, body(user(f"Read {OTHER} now")))
    assert not first.exists()  # expired, so removed when the next page was kept
    assert len(list(folder.iterdir())) == 1


def test_a_repeated_link_is_not_added_twice(
    client: TestClient, router: respx.MockRouter, site: dict, in_process: None, tmp_path: Path
) -> None:
    send(client, router, body(user(QUESTION)))
    turn2 = send(client, router, body(user(QUESTION), assistant(), user(f"Look at {URL} again")))
    pages = [m for m in turn2 if "<fetched_page" in json.dumps(m)]
    assert pages == [turn2[0]]  # only in the earlier message
    assert turn2[2]["content"] == f"Look at {URL} again"
    assert site["asked"] == [URL]
    skipped = [d for d in web_decisions(tmp_path) if d["action"] == "skipped"]
    assert [d["reason"] for d in skipped] == ["already added with an earlier message"]


def test_only_the_newest_earlier_pages_are_added_again(
    client: TestClient, router: respx.MockRouter, site: dict, in_process: None, tmp_path: Path
) -> None:
    links = [f"https://site.test/page{n}" for n in range(6)]
    for link in links:
        site[link] = ("text/html", article())
    history: list[dict] = []
    for link in links:  # six turns, one new page each
        history += [user(f"Read {link}"), assistant()]
    sent = send(client, router, body(*history, user("Which page was longest?")))
    with_page = [i for i, m in enumerate(sent) if "<fetched_page" in json.dumps(m)]
    assert with_page == [2, 4, 6, 8, 10]  # the five newest; the oldest is left out
    skipped = [d for d in web_decisions(tmp_path) if d["action"] == "skipped"]
    assert [d["details"]["message_index"] for d in skipped] == [0]
    assert skipped[0]["reason"] == "over the limit of 5 earlier pages"


def test_the_limit_can_switch_it_off(
    client: TestClient, router: respx.MockRouter, site: dict, in_process: None
) -> None:
    state = client.app.state  # type: ignore[attr-defined]
    levels = state.config.levels
    web = levels.balanced.web.model_copy(update={"max_earlier_pages": 0})
    balanced = levels.balanced.model_copy(update={"web": web})
    state.config = state.config.model_copy(
        update={"levels": levels.model_copy(update={"balanced": balanced})}
    )
    _, turn2 = two_turns(client, router)
    assert turn2[0]["content"] == QUESTION  # as the client sent it


def test_links_outside_the_users_own_text_are_not_fetched(
    client: TestClient, router: respx.MockRouter, site: dict, in_process: None
) -> None:
    tool_turn = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": f"see {URL}"}],
    }
    sent = send(
        client,
        router,
        body(user("Hello"), assistant(f"Maybe {URL}"), tool_turn, assistant(), user("Ok?")),
    )
    assert "<fetched_page" not in json.dumps(sent)
    assert site["asked"] == []


def test_without_the_web_header_nothing_is_added_again(
    client: TestClient, router: respx.MockRouter, site: dict, in_process: None
) -> None:
    send(client, router, body(user(QUESTION)))
    turn2 = send(client, router, body(user(QUESTION), assistant(), user("And when?")), web=False)
    assert turn2[0]["content"] == QUESTION


def test_an_earlier_page_that_cannot_be_fetched_adds_nothing(
    client: TestClient, router: respx.MockRouter, site: dict, in_process: None, tmp_path: Path
) -> None:
    missing = "https://site.test/missing"
    sent = send(client, router, body(user(f"Read {missing}"), assistant(), user("And?")))
    assert sent[0]["content"] == f"Read {missing}"
    [decision] = web_decisions(tmp_path)
    assert decision["action"] == "error"
    assert decision["details"]["message_index"] == 0


def test_before_and_after_both_hold_the_earlier_page(
    client: TestClient, router: respx.MockRouter, site: dict, in_process: None
) -> None:
    send(client, router, body(user(QUESTION)))
    send(client, router, body(user(QUESTION), assistant(), user("And when?")))
    calls = router["count"].calls
    assert len(calls) == 4  # Before and After, for each turn
    counted = [call.request.content.decode() for call in list(calls)[2:]]
    assert all("successor to an earlier teaching language" in text for text in counted)
