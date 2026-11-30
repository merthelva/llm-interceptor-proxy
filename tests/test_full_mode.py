"""Tests full mode of `scripts/benchmark.py` against the real proxy app, with a fake
Anthropic. Nothing leaves this computer, so no call here is paid and every answer is made up.

JS analogy: end-to-end tests of a CLI that spends money, with the payment API mocked.
"""

# F811: pytest passes the imported fixtures in by argument name, which the linter reads as
# defining the name twice.
# ruff: noqa: F811

import builtins
import importlib
import json
from pathlib import Path
from types import ModuleType

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from test_benchmark import (
    IMAGE_CASE,
    PDF_CASE,
    WEB_CASE,
    bench,  # noqa: F401
    row,
    run,
    saved,
    scripts,  # noqa: F401
)
from test_pipeline import counted, failed, fake  # noqa: F401
from test_web_optimizer import site  # noqa: F401

from llm_interceptor_proxy.storage import Storage

PICTURE = IMAGE_CASE


def write_cases(root: Path, *cases: tuple, expected: str | None = "340", **extra: str) -> None:
    """Each case is (id, kind, path or URL, content). `extra` keys go into every case.

    `expected=None` leaves the key out.
    """
    blocks = []
    for name, kind, source, content in cases:
        if content is not None:
            (root / source).parent.mkdir(parents=True, exist_ok=True)
            (root / source).write_bytes(content)
        key = "url" if kind == "web" else "path"
        values = {"id": name, "kind": kind, key: source, "question": f"What is in {name}?"}
        values |= extra if expected is None else {"expected": expected, **extra}
        lines = [f"{k} = {json.dumps(v)}" for k, v in values.items()]
        blocks.append("\n".join(["[[case]]", *lines]))
    manifest = root / "fixtures" / "manifest.toml"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n\n".join(blocks), encoding="utf-8")


def answer(text: str = "340", stop: str = "end_turn") -> httpx.Response:
    content = [
        {"type": "thinking", "thinking": "", "signature": "s"},
        {"type": "text", "text": text},
    ]
    usage = {"input_tokens": 77, "output_tokens": 5}
    return httpx.Response(200, json={"content": content, "stop_reason": stop, "usage": usage})


AGREES = '{"equivalent": true, "reason": "same value"}'


def is_judge(request: httpx.Request) -> bool:
    return b"You are grading" in request.content


def replies(fake: respx.MockRouter, judge: httpx.Response | None = None) -> None:
    """What the fake Anthropic says to questions, and (apart from them) to the judge."""

    def handle(request: httpx.Request) -> httpx.Response:
        if is_judge(request):
            return judge if judge is not None else answer(AGREES)
        return answer()

    fake["messages"].mock(side_effect=handle)


def paid(fake: respx.MockRouter) -> list[dict]:
    return [json.loads(call.request.content) for call in fake["messages"].calls]


def full(bench: ModuleType, client: object, *argv: str) -> int:
    return run(bench, client, "--mode", "full", "--yes", *argv)


# --- a normal run ---------------------------------------------------------------------------


def test_every_case_is_answered_checked_and_judged(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    in_process: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_cases(tmp_path, PICTURE, PDF_CASE)
    replies(fake)

    assert full(bench, client, "--judge-model", "claude-judge-9-9") == 0

    output = capsys.readouterr().out
    assert (
        "at most 10 (6 answers by claude-haiku-5-5 + 4 judge calls by claude-judge-9-9)" in output
    )
    assert "Paid calls sent: 6 answers + 4 judge" in output
    bodies = paid(fake)
    assert len(bodies) == 10
    for body in bodies:
        assert body["max_tokens"] == 4096
        assert not {"temperature", "top_p", "top_k", "thinking", "output_config"} & set(body)
    judges = [body for body in bodies if body["model"] == "claude-judge-9-9"]
    assert len(judges) == 4
    assert (
        "Question: What is in pic?\nReference answer: 340\n" in judges[0]["messages"][0]["content"]
    )

    report = saved(tmp_path)
    assert (report["mode"], report["judge_model"], report["stopped_early"]) == (
        "full",
        "claude-judge-9-9",
        None,
    )
    assert report["planned_calls"] == report["paid_calls"] == {"answers": 6, "judge": 4}
    off, balanced = row(report, "pic", "off"), row(report, "pic", "balanced")
    assert (off["answer"], off["expected_match"], off["judge"]) == ("340", True, None)
    assert balanced["judge"] == {"equivalent": True, "reason": "same value"}
    assert (balanced["stop_reason"], balanced["output_tokens"]) == ("end_turn", 5)
    assert balanced["actual_input_tokens"] == 77  # billed, from the log: not the free count
    assert balanced["tokens_after"] == 100
    records, _ = Storage().latest_records(50)
    tags = [record.tag for record in records if not record.count_only]
    assert sorted(t for t in tags if t and t.startswith("judge:")) == [
        "judge:doc:aggressive",
        "judge:doc:balanced",
        "judge:pic:aggressive",
        "judge:pic:balanced",
    ]
    for record in records:
        if record.tag and record.tag.startswith("judge:"):
            assert (record.policy["level"], record.policy["web_enabled"]) == ("off", False)


def test_a_free_count_comes_before_each_paid_question(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_cases(tmp_path, PICTURE)
    order: list[str] = []

    def count(request: httpx.Request) -> httpx.Response:
        order.append("count")
        return counted(100)

    def message(request: httpx.Request) -> httpx.Response:
        order.append("paid")
        return answer()

    fake["count"].mock(side_effect=count)
    fake["messages"].mock(side_effect=message)

    assert full(bench, client, "--levels", "off") == 0

    # The free check counts once at level off; then the paid request is counted and sent.
    assert order == ["count", "count", "paid"]


@pytest.mark.parametrize("typed", ["n", "", "yes please", None], ids=["n", "enter", "other", "eof"])
def test_nothing_at_all_is_sent_without_a_yes(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    typed: str | None,
) -> None:
    write_cases(tmp_path, PICTURE)

    def ask(prompt: str) -> str:
        if typed is None:
            raise EOFError
        return typed

    monkeypatch.setattr(builtins, "input", ask)

    assert run(bench, client, "--mode", "full") == 1

    assert not fake.calls  # not even a free count
    assert not (tmp_path / "reports").exists()
    output = capsys.readouterr().out
    assert "at most 5 (3 answers" in output and "Nothing was sent" in output


def test_typing_y_starts_the_run(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cases(tmp_path, PICTURE)
    replies(fake)
    monkeypatch.setattr(builtins, "input", lambda prompt: " Y ")
    assert run(bench, client, "--mode", "full", "--levels", "off") == 0
    assert len(paid(fake)) == 1


@pytest.mark.parametrize(
    ("cases", "levels", "skip", "planned"),
    [
        (9, ["off", "balanced", "aggressive"], False, (33, 18)),
        (9, ["off", "balanced", "aggressive"], True, (33, 0)),
        (9, ["balanced", "aggressive"], False, (24, 0)),
    ],
    ids=["the whole set", "skip judge", "no off, so no judge"],
)
def test_the_planned_number_of_calls(
    bench: ModuleType, cases: int, levels: list[str], skip: bool, planned: tuple
) -> None:
    files = [bench.Case(f"f{n}", "pdf", "x", "?") for n in range(cases)]
    pages = [bench.Case(f"w{n}", "web", "x", "?") for n in range(3)]
    assert bench.planned_calls(files + pages, levels, skip) == planned


def test_off_is_never_added_when_it_was_not_chosen(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_cases(tmp_path, PICTURE)
    replies(fake)

    assert full(bench, client, "--levels", "balanced") == 0

    assert len(paid(fake)) == 1
    result = row(saved(tmp_path), "pic", "balanced")
    assert (result["judge"], result["judge_note"]) == (None, "no reference: level off was not run")


def test_skip_judge_makes_no_judge_call(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_cases(tmp_path, PICTURE)
    replies(fake)

    assert full(bench, client, "--skip-judge") == 0

    assert len(paid(fake)) == 3
    assert row(saved(tmp_path), "pic", "balanced")["judge_note"] == "skipped (--skip-judge)"


@pytest.mark.parametrize(
    "first", [answer("wrong"), answer("340", "max_tokens")], ids=["wrong", "cut off"]
)
def test_a_bad_off_answer_is_never_used_as_a_reference(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    first: httpx.Response,
) -> None:
    write_cases(tmp_path, PICTURE)
    fake["messages"].mock(side_effect=[first, answer(), answer()])

    assert full(bench, client) == 0

    assert len(paid(fake)) == 3 and not any(is_judge(c.request) for c in fake["messages"].calls)
    note = row(saved(tmp_path), "pic", "balanced")["judge_note"]
    assert note == "no reference: the off answer failed or was wrong"


def test_a_wrong_candidate_is_still_judged(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_cases(tmp_path, PICTURE)
    differs = answer('{"equivalent": false, "reason": "other value"}')
    fake["messages"].mock(side_effect=[answer(), answer("999"), differs])

    assert full(bench, client, "--levels", "off,balanced") == 0

    result = row(saved(tmp_path), "pic", "balanced")
    assert (result["expected_match"], result["judge"]["equivalent"]) == (False, False)


@pytest.mark.parametrize(
    ("bad", "note"),
    [
        (answer("340", "max_tokens"), "cut off at the token limit"),
        (answer("340", "refusal"), "the model refused"),
        (answer(" "), "empty answer"),
    ],
    ids=["cut off", "refused", "empty"],
)
def test_an_unusable_answer_is_neither_right_nor_wrong_nor_judged(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    bad: httpx.Response,
    note: str,
) -> None:
    write_cases(tmp_path, PICTURE)
    fake["messages"].mock(side_effect=[answer(), bad])

    assert full(bench, client, "--levels", "off,balanced") == 0

    result = row(saved(tmp_path), "pic", "balanced")
    assert (result["answer_note"], result["expected_match"], result["judge"]) == (note, None, None)
    assert result["judge_note"] == "no usable answer to judge"
    assert len(paid(fake)) == 2


# --- no paid call for a broken request, and no pass from one ----------------------------------


def test_a_failed_free_check_skips_the_paid_call(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    # It starts like a picture, so the script sends it. The proxy then cannot read the rest.
    broken = ("broken", "image", "fixtures/broken.png", b"\x89PNG\r\n\x1a\nnot a picture")
    write_cases(tmp_path, broken)
    replies(fake)

    assert full(bench, client, "--levels", "balanced") == 1

    assert not fake["messages"].calls
    report = saved(tmp_path)
    result = row(report, "broken", "balanced")
    assert result["status"] == "failed" and result["error"].startswith("free check: ")
    assert result["answer_note"] == "no paid call: the free check found a problem"
    assert report["paid_calls"] == {"answers": 0, "judge": 0}


@pytest.mark.parametrize("code", [401, 403])
def test_a_refused_key_stops_the_run_before_any_paid_call(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path, code: int
) -> None:
    write_cases(tmp_path, PICTURE, PDF_CASE)
    replies(fake)
    fake["count"].mock(return_value=failed(code, "invalid x-api-key"))

    assert full(bench, client) == 1

    assert not fake["messages"].calls
    report = saved(tmp_path)
    assert report["stopped_early"] == "key or permission error in the free count"
    assert [(r["case"], r["level"]) for r in report["results"]] == [("pic", "off")]


def test_a_problem_logged_for_the_paid_request_beats_a_right_answer(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The free check is clean; the paid request's own log line records a failure.
    write_cases(tmp_path, PICTURE)
    replies(fake)
    find = Storage.find_record

    def with_error(self: Storage, request_id: str):
        record = find(self, request_id)
        assert record is not None
        if record.count_only:
            return record
        return record.model_copy(update={"errors": ["web: RuntimeError: it crashed"]})

    monkeypatch.setattr(Storage, "find_record", with_error)

    assert full(bench, client, "--levels", "off,balanced") == 1

    report = saved(tmp_path)
    for level in ("off", "balanced"):
        result = row(report, "pic", level)
        assert (result["status"], result["answer"]) == ("failed", "340")
        assert (result["expected_match"], result["judge"]) == (None, None)
    assert len(paid(fake)) == 2  # no judge call


@pytest.mark.parametrize("code", [400, 500, 529])
def test_a_failed_paid_call_is_not_retried_and_the_run_goes_on(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    code: int,
) -> None:
    write_cases(tmp_path, PICTURE)
    fake["messages"].mock(side_effect=[failed(code), answer()])

    assert full(bench, client, "--levels", "off,balanced") == 1

    assert len(paid(fake)) == 2
    report = saved(tmp_path)
    off = row(report, "pic", "off")
    assert off["status"] == "failed" and off["error"].startswith(f"HTTP {code}")
    assert (off["expected_match"], off["answer"]) == (None, None)
    assert row(report, "pic", "balanced")["expected_match"] is True
    assert report["paid_calls"] == {"answers": 2, "judge": 0}


@pytest.mark.parametrize("code", [401, 403])
def test_a_paid_call_refused_for_the_key_stops_the_run_and_is_kept(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path, code: int
) -> None:
    write_cases(tmp_path, PICTURE, PDF_CASE)
    fake["messages"].mock(return_value=failed(code))

    assert full(bench, client) == 1

    assert len(paid(fake)) == 1
    report = saved(tmp_path)
    assert report["stopped_early"] == f"key or permission error (HTTP {code})"
    assert [r["status"] for r in report["results"]] == ["failed"]


def break_paid_reply(client: TestClient, monkeypatch: pytest.MonkeyPatch, change) -> list:
    """Alter what the script gets back from PAID requests only."""
    post, made = client.post, []

    def altered(url: str, **kwargs):
        if "X-Proxy-Count-Only" in kwargs["headers"]:
            return post(url, **kwargs)
        made.append(kwargs)
        return change(lambda: post(url, **kwargs))

    monkeypatch.setattr(client, "post", altered)
    return made


def without_id(send):
    response = send()
    del response.headers["x-proxy-request-id"]
    return response


def with_unknown_id(send):
    response = send()
    response.headers["x-proxy-request-id"] = "20260101-000000-000000"
    return response


def with_free_checks_id(send):
    # An id whose log line belongs to the count-only request, not to this paid one.
    records, _ = Storage().latest_records(10)
    [free_id] = [r.request_id for r in records if r.count_only]
    response = send()
    response.headers["x-proxy-request-id"] = free_id
    return response


def with_another_tags_id(send):
    response = send()
    records, _ = Storage().latest_records(10)
    [own] = [r for r in records if r.request_id == response.headers["x-proxy-request-id"]]
    other = own.model_copy(update={"request_id": "20260101-000000-111111", "tag": "bench:x:off"})
    Storage().append_record(other)
    response.headers["x-proxy-request-id"] = other.request_id
    return response


@pytest.mark.parametrize(
    "change", [without_id, with_unknown_id, with_free_checks_id, with_another_tags_id]
)
def test_a_paid_reply_that_cannot_be_traced_stops_the_run_after_one_call(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change,
) -> None:
    write_cases(tmp_path, PICTURE, PDF_CASE)
    replies(fake)
    made = break_paid_reply(client, monkeypatch, change)

    assert full(bench, client) == 1

    assert len(made) == 1
    report = saved(tmp_path)
    assert "unexpected charges" in report["stopped_early"]
    [result] = report["results"]
    assert (result["status"], result["expected_match"]) == ("failed", None)
    assert report["paid_calls"]["answers"] == 1


def test_a_timeout_may_have_been_billed_and_is_not_retried(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cases(tmp_path, PICTURE)

    def time_out(send):
        raise httpx.ReadTimeout("too slow")

    made = break_paid_reply(client, monkeypatch, time_out)

    assert full(bench, client, "--levels", "off") == 1

    assert len(made) == 1
    report = saved(tmp_path)
    assert "may still be billed" in row(report, "pic", "off")["error"]
    assert report["paid_calls"]["answers"] == 1


def test_a_proxy_that_is_gone_stops_the_run_and_counts_no_paid_call(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cases(tmp_path, PICTURE)

    def gone(send):
        raise httpx.ConnectError("refused")

    break_paid_reply(client, monkeypatch, gone)

    assert full(bench, client) == 1

    report = saved(tmp_path)
    assert "cannot be reached" in report["stopped_early"]
    assert report["paid_calls"] == {"answers": 0, "judge": 0}


def test_a_free_check_that_gets_a_real_answer_still_stops(
    bench: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    write_cases(tmp_path, PICTURE, PDF_CASE)
    posts: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        posts.append(request)
        return answer()

    with httpx.Client(
        base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handle)
    ) as server:
        assert full(bench, server) == 1

    assert len(posts) == 1 and posts[0].headers["x-proxy-count-only"] == "true"
    assert "not a count-only reply" in saved(tmp_path)["stopped_early"]


# --- the judge ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        answer("they are the same"),
        answer('{"equivalent": "true", "reason": "x"}'),
        answer(AGREES, "max_tokens"),
        answer(AGREES, "refusal"),
        failed(500),
    ],
    ids=["no JSON", "text for yes", "cut off", "refused", "HTTP error"],
)
def test_a_judge_problem_is_a_question_mark_never_a_pass(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    bad: httpx.Response,
) -> None:
    write_cases(tmp_path, PICTURE)
    replies(fake, judge=bad)

    assert full(bench, client, "--levels", "off,balanced") == 0

    result = row(saved(tmp_path), "pic", "balanced")
    assert result["judge"] == {"equivalent": None, "reason": "judge_error"}
    assert result["judge_note"]
    assert result["expected_match"] is True  # the answer check does not depend on the judge
    assert len(paid(fake)) == 3  # and the judge is not asked again


def test_a_judge_refused_for_the_key_stops_the_run_and_keeps_the_answer(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_cases(tmp_path, PICTURE, PDF_CASE)
    replies(fake, judge=failed(401))

    assert full(bench, client) == 1

    report = saved(tmp_path)
    assert report["stopped_early"] == "key or permission error (HTTP 401)"
    assert [(r["case"], r["level"]) for r in report["results"]] == [
        ("pic", "off"),
        ("pic", "balanced"),
    ]
    assert report["results"][1]["answer"] == "340"
    assert report["paid_calls"] == {"answers": 2, "judge": 1}


# --- paid answers are never lost -------------------------------------------------------------


def test_each_paid_answer_is_on_disk_before_the_next_paid_call(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_cases(tmp_path, PICTURE)
    seen: list[tuple] = []

    def look(request: httpx.Request) -> httpx.Response:
        files = list((tmp_path / "reports").glob("benchmark-*.json"))
        report = json.loads(files[0].read_text()) if files else {"results": []}
        done = [(r["level"], r["answer"]) for r in report["results"]]
        seen.append((is_judge(request), done, report.get("stopped_early")))
        return answer(AGREES) if is_judge(request) else answer()

    fake["messages"].mock(side_effect=look)

    assert full(bench, client, "--levels", "off,balanced") == 0

    unfinished = "the run did not finish"
    assert seen[1] == (False, [("off", "340")], unfinished)
    # When the judge is asked, the answer it judges is already saved.
    assert seen[2] == (True, [("off", "340"), ("balanced", "340")], unfinished)
    assert saved(tmp_path)["stopped_early"] is None


def test_an_interrupted_run_keeps_its_rows_and_says_it_did_not_finish(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cases(tmp_path, PICTURE)
    replies(fake)
    answer_one = bench.answer_one

    def interrupted(client, storage, case, level, model, sent):
        if level == "balanced":
            raise KeyboardInterrupt
        return answer_one(client, storage, case, level, model, sent)

    monkeypatch.setattr(bench, "answer_one", interrupted)

    with pytest.raises(KeyboardInterrupt):
        full(bench, client)

    report = saved(tmp_path)
    assert [r["level"] for r in report["results"]] == ["off"]
    assert report["stopped_early"] == "the run did not finish"


# --- unchanged attachments ------------------------------------------------------------------


def test_a_row_whose_attachment_went_out_unchanged_is_labelled(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    # The real table fixture: at balanced the proxy keeps the original PDF.
    importlib.import_module("make_fixtures").make_complex_table(tmp_path / "table.pdf")
    table = ("table", "pdf", "fixtures/table.pdf", (tmp_path / "table.pdf").read_bytes())
    write_cases(tmp_path, table, PICTURE)
    replies(fake)

    assert full(bench, client, "--levels", "off,balanced", "--skip-judge") == 0

    report = saved(tmp_path)
    assert "passthrough" in row(report, "table", "balanced")["actions"][0]
    assert row(report, "table", "balanced")["unchanged"] is True
    assert row(report, "pic", "balanced")["unchanged"] is False
    assert row(report, "table", "off")["unchanged"] is False
    sent_pdfs = [body["messages"][0]["content"][0] for body in paid(fake)[:2]]
    assert sent_pdfs[0] == sent_pdfs[1]  # "unchanged" is true: the same attachment went out


# --- web pages ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("evidence", "found"),
    [("Guido van Rossum", True), ("a fact the page lacks", False)],
)
def test_a_web_row_says_whether_the_supporting_text_was_sent(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    in_process: None,
    tmp_path: Path,
    evidence: str,
    found: bool,
) -> None:
    write_cases(tmp_path, WEB_CASE, evidence=evidence)
    replies(fake)

    assert full(bench, client) == 0

    report = saved(tmp_path)
    assert row(report, "page", "off")["status"] == "not_applicable"
    for level in ("balanced", "aggressive"):
        result = row(report, "page", level)
        assert (result["evidence_sent"], result["expected_match"]) == (found, True)
        assert (result["judge"], result["judge_note"]) == (None, "web pages are not judged")
        assert result["tokens_simple"] == 100
        assert "the simple-Markdown count is from a separate download" in result["notes"]
    assert len(paid(fake)) == 2  # nothing at off, and no judge
    for call in fake["messages"].calls:
        assert "fetched_page" in call.request.content.decode()
    assert report["planned_calls"] == {"answers": 2, "judge": 0}


def test_evidence_that_cannot_be_checked_is_unknown(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    in_process: None,
    tmp_path: Path,
) -> None:
    write_cases(tmp_path, WEB_CASE, evidence="Guido van Rossum")
    (tmp_path / "optimizer.toml").write_text("[general]\ndebug_artifacts = false\n")
    replies(fake)
    with TestClient(client.app, base_url="http://127.0.0.1:8000") as quiet:
        assert full(bench, quiet, "--levels", "balanced") == 0
    assert row(saved(tmp_path), "page", "balanced")["evidence_sent"] is None


def test_the_simple_count_is_dropped_when_the_two_downloads_differ(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    in_process: None,
    tmp_path: Path,
) -> None:
    write_cases(tmp_path, WEB_CASE, evidence="Guido van Rossum")
    replies(fake)
    # Free check: before, after, simple. Paid request: before, and a DIFFERENT after.
    fake["count"].side_effect = [counted(500), counted(50), counted(90), counted(500), counted(51)]

    assert full(bench, client, "--levels", "balanced") == 0

    result = row(saved(tmp_path), "page", "balanced")
    assert (result["tokens_after"], result["tokens_simple"]) == (51, None)
    assert result["tokens_simple_note"] == "the page counted differently in the free check"


def test_a_page_that_fails_to_download_is_never_paid_for(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    site: dict,
    in_process: None,
    tmp_path: Path,
) -> None:
    write_cases(tmp_path, ("gone", "web", "https://site.test/gone", None), evidence="x")
    replies(fake)

    assert full(bench, client) == 1

    assert not fake["messages"].calls


@pytest.mark.parametrize(
    ("case", "extra"),
    [(WEB_CASE, {}), (PICTURE, {"expected": None})],
    ids=["web without supporting text", "no expected answer"],
)
def test_full_mode_refuses_a_case_it_cannot_check(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: tuple,
    extra: dict,
) -> None:
    write_cases(tmp_path, case, expected=extra.get("expected", "340"))
    replies(fake)

    assert full(bench, client) == 1

    assert not fake.calls
    assert "Cannot start" in capsys.readouterr().err


def test_the_report_builds_from_a_real_full_run(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_cases(tmp_path, PICTURE)
    replies(fake)
    full(bench, client)
    build_report = importlib.import_module("build_report")

    assert build_report.main([]) == 0

    [page] = (tmp_path / "reports").glob("benchmark-*.html")
    html = page.read_text(encoding="utf-8")
    for result in saved(tmp_path)["results"]:
        assert f'href="http://127.0.0.1:8000/_debug/{result["request_id"]}"' in html
        if result["judge_request_id"]:
            assert f'href="http://127.0.0.1:8000/_debug/{result["judge_request_id"]}"' in html
    assert "1 of 1 files passed" in html and "same value" in html
