"""Tests `scripts/build_report.py`: the total rules, and that nothing in the results file can
become part of the page's code. All numbers are made up.

JS analogy: unit tests for the data selectors, plus XSS tests for a server-rendered page.
"""

import importlib
import json
import re
from pathlib import Path
from types import ModuleType

import pytest

REQUEST_ID = "20261129-101500-abc123"


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("build_report")


def result(case: str, level: str = "balanced", before: object = 1000, after: object = 400, **more):
    return {
        "case": case,
        "kind": "pdf",
        "level": level,
        "source": f"fixtures/{case}.pdf",
        "status": "ok",
        "tokens_before": before,
        "tokens_after": after,
        "tokens_before_estimated": False,
        "request_id": REQUEST_ID,
        **more,
    }


def web(case: str, before: int, after: int, simple: int | None, **more) -> dict:
    values = {"kind": "web", "source": f"https://site.test/{case}", "tokens_simple": simple, **more}
    return result(case, before=before, after=after, **values)


def document(*results: dict, **more) -> dict:
    return {
        "started_at": "2026-11-29T10:15:00+03:00",
        "mode": "count",
        "model": "claude-haiku-5-5",
        "proxy": "http://127.0.0.1:8000",
        "stopped_early": None,
        "results": list(results),
        **more,
    }


def parsed(report: ModuleType, *results: dict):
    return report.Report.model_validate(document(*results)).results


def card(report: ModuleType, rows: list, group: str, level: str = "balanced") -> dict:
    [found] = [g for g in report.summaries(rows) if g["title"].startswith(group)]
    [one] = [c for c in found["cards"] if c["level"] == level]
    return one


def html_of(report: ModuleType, *results: dict, **more) -> str:
    return report.render(report.Report.model_validate(document(*results, **more)))


# --- the total rules ------------------------------------------------------------------------


def test_each_level_is_added_up_on_its_own_and_files_never_mix_with_web(
    report: ModuleType,
) -> None:
    rows = parsed(
        report,
        result("a", "off", 1000, 1000),
        result("a", "balanced", 1000, 400),
        result("b", "balanced", 3000, 600),
        result("a", "aggressive", 1000, 100),
        web("w", 500_000, 30_000, 90_000),
    )
    assert card(report, rows, "Files")["total"] == {
        "before": 4000,
        "after": 1000,
        "saved": 3000,
        "pct": 75.0,
    }
    assert card(report, rows, "Files", "off")["total"]["pct"] == 0.0
    assert card(report, rows, "Files", "aggressive")["total"]["before"] == 1000
    assert card(report, rows, "Web")["total"]["before"] == 500_000


def test_a_file_used_by_two_cases_counts_once_using_the_first(report: ModuleType) -> None:
    rows = parsed(
        report,
        result("mixed_table", before=900, after=300, source="fixtures/mixed.pdf"),
        result("mixed_chart", before=905, after=305, source="fixtures/mixed.pdf"),
    )
    one = card(report, rows, "Files")
    assert (one["rows"], one["repeats"], one["left_out"]) == (1, 1, 0)
    assert (one["total"]["before"], one["total"]["after"]) == (900, 300)


def test_if_the_first_case_of_a_file_failed_the_next_usable_one_counts(
    report: ModuleType,
) -> None:
    rows = parsed(
        report,
        result("t", status="failed", problems=["x"], source="fixtures/mixed.pdf"),
        result("c", before=905, after=305, source="fixtures/mixed.pdf"),
    )
    one = card(report, rows, "Files")
    assert (one["rows"], one["left_out"], one["total"]["before"]) == (1, 1, 905)


@pytest.mark.parametrize(
    "bad",
    [
        {"status": "failed", "problems": ["broke"]},
        {"status": "failed"},
        # Each of these says "ok" but must still be left out.
        {"tokens_before_estimated": True},
        {"problems": ["broke"]},
        {"tokens_before": None},
        {"tokens_after": None},
    ],
    ids=["failed", "only marked failed", "estimated", "has problems", "no before", "no after"],
)
def test_an_unusable_row_is_left_out_of_both_sides(report: ModuleType, bad: dict) -> None:
    rows = parsed(report, result("good"), {**result("bad", before=999_999, after=1), **bad})
    one = card(report, rows, "Files")
    assert (one["rows"], one["left_out"]) == (1, 1)
    assert (one["total"]["before"], one["total"]["after"]) == (1000, 400)


def test_no_usable_rows_means_no_number_rather_than_zero(report: ModuleType) -> None:
    failed = result("bad", status="failed", problems=["broke"])
    assert card(report, parsed(report, failed), "Files")["total"] is None
    page = html_of(report, failed)
    assert "no usable rows" in page and "% saved" not in page


def test_not_applicable_rows_are_not_counted_as_left_out(report: ModuleType) -> None:
    off = web("w", 0, 0, None, level="off", status="not_applicable")
    off |= {"tokens_before": None, "tokens_after": None}
    one = card(report, parsed(report, off), "Web", "off")
    assert (one["left_out"], one["not_applicable"], one["total"], one["simple"]) == (
        0,
        1,
        None,
        None,
    )


def test_the_simple_total_uses_only_rows_with_both_real_counts(report: ModuleType) -> None:
    rows = parsed(
        report,
        web("a", 5000, 300, 900, truncated_chars=0, web_images_sent=2),
        web("b", 8000, 500, 1100, truncated_chars=4000, web_images_sent=0),
        web("c", 7000, 700, None),
        web("d", 9000, 100, 9999, status="failed", problems=["broke"], truncated_chars=5),
    )
    one = card(report, rows, "Web")
    # A missing third count leaves the row in the raw-HTML total.
    assert (one["rows"], one["total"]["before"], one["total"]["after"]) == (3, 20_000, 1500)
    simple = one["simple"]
    assert simple["total"] == {"before": 2000, "after": 800, "saved": 1200, "pct": 60.0}
    assert (simple["rows"], simple["without"]) == (2, 1)
    assert (simple["truncated_chars"], simple["cut_rows"], simple["images"]) == (4000, 1, 2)


def test_sending_more_than_before_is_said_plainly(report: ModuleType) -> None:
    page = html_of(report, web("w", 1000, 600, 400))
    assert "50.0% MORE sent" in page
    assert "40.0% saved" in page  # against raw HTML


def test_a_before_of_zero_has_no_percentage(report: ModuleType) -> None:
    assert report.saving(0, 0)["pct"] is None


def test_the_web_card_at_off_says_not_applicable(report: ModuleType) -> None:
    off = web("w", 0, 0, None, level="off", status="not_applicable")
    page = html_of(report, off | {"tokens_before": None, "tokens_after": None})
    assert "no page is fetched at level off" in page and "no usable rows" not in page


# --- full mode: quality and the headline ----------------------------------------------------


def asked(case: str, level: str = "balanced", match: object = True, **more) -> dict:
    values = {"question": "What?", "expected": "340", "answer": "340", "expected_match": match}
    return result(case, level, **{**values, **more})


def headline(report: ModuleType, *results: dict, noun: str = "files", level: str = "balanced"):
    [found] = [h for h in report.headlines(parsed(report, *results)) if h["noun"] == noun]
    [card_] = [c for c in found["cards"] if c["level"] == level]
    return card_


def test_a_file_counts_only_if_every_question_about_it_passed(report: ModuleType) -> None:
    mixed = {"source": "fixtures/mixed.pdf"}
    one = headline(
        report,
        asked("table", before=1000, after=500, **mixed),
        asked("chart", match=False, before=1001, after=501, **mixed),
        asked("other", before=3000, after=2700),
    )
    assert (one["passed"], one["of"], one["questions"]) == (1, 2, 3)
    assert (one["total"]["before"], one["total"]["after"]) == (3000, 2700)
    # Beside it: every usable file, passed or not, the repeated one counted once.
    assert (one["all"]["total"]["before"], one["all"]["total"]["after"]) == (4000, 3200)


def test_a_passed_file_counts_once_and_savings_are_of_the_totals(report: ModuleType) -> None:
    mixed = {"source": "fixtures/mixed.pdf"}
    one = headline(
        report,
        asked("table", before=100, after=10, **mixed),
        asked("chart", before=101, after=11, **mixed),
        asked("big", before=900, after=900),
    )
    # 90 of 1,000 tokens. The spec's average of percentages would say 45%.
    assert (one["total"]["before"], one["total"]["after"], one["total"]["pct"]) == (1000, 910, 9.0)


@pytest.mark.parametrize(
    "bad",
    [
        {"match": False},
        {"match": None},
        {"answer_note": "cut off at the token limit"},
        # Each of these claims a match but cannot be trusted.
        {"status": "failed", "problems": ["broke"]},
        {"problems": ["broke"]},
        {"tokens_before_estimated": True},
    ],
)
def test_only_a_trusted_right_answer_passes(report: ModuleType, bad: dict) -> None:
    one = headline(report, asked("a", **bad))
    assert (one["passed"], one["of"], one["total"]) == (0, 1, None)
    assert "nothing passed" in html_of(report, asked("a", **bad), mode="full")


@pytest.mark.parametrize("agrees", [False, None, True])
def test_the_judge_does_not_decide_the_headline(report: ModuleType, agrees: object) -> None:
    right = asked("a", judge={"equivalent": agrees, "reason": "r"})
    wrong = asked("b", match=False, judge={"equivalent": agrees, "reason": "r"})
    assert headline(report, right, wrong)["passed"] == 1


def test_off_has_no_headline_and_files_never_mix_with_web(report: ModuleType) -> None:
    rows = parsed(
        report,
        asked("a", "off", before=500, after=500),
        asked("a", before=1000, after=400),
        {**web("w", 9000, 100, 200, expected_match=True, evidence_sent=True)},
    )
    files, pages = report.headlines(rows)
    assert [c["level"] for c in files["cards"]] == ["balanced"]
    assert files["cards"][0]["total"]["before"] == 1000
    assert pages["cards"][0]["total"]["before"] == 9000
    assert pages["cards"][0]["simple"]["total"] == {
        "before": 200,
        "after": 100,
        "saved": 100,
        "pct": 50.0,
    }


@pytest.mark.parametrize("sent", [False, None])
def test_a_web_page_passes_only_if_the_supporting_text_was_sent(
    report: ModuleType, sent: object
) -> None:
    page_row = web("w", 9000, 100, None, expected_match=True, evidence_sent=sent)
    assert headline(report, page_row, noun="web pages")["passed"] == 0
    page = html_of(report, page_row, mode="full")
    label = "right answer, supporting text not sent" if sent is False else "could not check"
    assert label in page


def test_a_stopped_run_has_no_headline(report: ModuleType) -> None:
    page = html_of(report, asked("a"), mode="full", stopped_early="the proxy cannot be reached")
    assert "No headline: the run stopped early" in page
    assert "that passed their check questions" not in page and "files passed" not in page
    # The rows themselves are still shown.
    assert "✓ matches" in page


def test_a_full_report_names_both_models_and_shows_the_answers(report: ModuleType) -> None:
    verdict = {"equivalent": None, "reason": "judge_error"}
    page = html_of(
        report,
        asked("a", unchanged=True, judge=verdict, actual_input_tokens=1234, output_tokens=56),
        asked("b", match=None, answer="", answer_note="empty answer"),
        mode="full",
        model="claude-answers-1",
        judge_model="claude-judges-2",
        paid_calls={"answers": 2, "judge": 1},
    )
    flat = " ".join(page.split())
    for text in (
        "answers by claude-answers-1",
        "judged by claude-judges-2",
        "paid calls sent: 2 answers, 1 judge",
        "unchanged: original sent",
        "<strong>?</strong>",
        "billed in 1,234",
        "out 56",
        "no usable answer",
        "empty answer",
        "Only one or two questions were asked per file",
    ):
        assert text in flat
    assert "No question was answered" not in flat


def test_a_count_report_has_no_quality_section(report: ModuleType) -> None:
    page = html_of(report, result("a"))
    assert "Answer quality" not in page and "check questions" not in page


# --- charts and tables ----------------------------------------------------------------------


def test_bars_are_scaled_within_each_case(report: ModuleType) -> None:
    rows = parsed(
        report, result("small", before=40, after=10), result("big", "balanced", 100_000, 1)
    )
    small, big = report.charts(rows)
    assert [bar["width"] for bar in small["levels"][0]["bars"]] == [100.0, 25.0]
    assert [bar["width"] for bar in big["levels"][0]["bars"]] == [100.0, 0.5]


def test_a_failed_or_estimated_row_gets_no_bar_and_no_saving(report: ModuleType) -> None:
    rows = [
        result("failed", status="failed", problems=["broke"], tokens_simple=5),
        result(
            "guess",
            before=87_654,
            status="failed",
            tokens_before_estimated=True,
            problems=["Before is an estimate, not a real count"],
        ),
    ]
    page = html_of(report, *rows)
    assert "<rect" not in page and "% saved" not in page
    assert page.count("no bar, this row failed") == 2
    # The estimate itself never appears beside real counts.
    assert "87,654" not in page and "87654" not in page
    assert "only an estimate" in page


def test_the_page_says_what_the_numbers_do_not_prove(report: ModuleType) -> None:
    page = " ".join(html_of(report, web("w", 5000, 300, None)).split())
    for text in (
        "No question was answered",
        "not billed usage",
        "Before is the page's raw HTML.</strong> This overstates the gain",
        "— before is raw HTML, which overstates the gain",
        "before = raw HTML",
        "links kept",
        "no usable row has this count",
    ):
        assert text in page


def test_a_run_that_stopped_early_says_so(report: ModuleType) -> None:
    page = html_of(report, result("a"), stopped_early="the proxy cannot be reached")
    assert "rows are missing" in page and "the proxy cannot be reached" in page


# --- everything in the results file is untrusted --------------------------------------------

HOSTILE = '"><script>alert(1)</script><a href="javascript:x">'


def test_no_text_from_the_results_becomes_part_of_the_page(report: ModuleType) -> None:
    page = html_of(
        report,
        web(
            HOSTILE,
            1000,
            400,
            None,
            tokens_simple_note=HOSTILE,
            notes=[HOSTILE],
            actions=[HOSTILE],
            source=HOSTILE,
        ),
        result(HOSTILE + "2", status="failed", problems=[HOSTILE], request_id=HOSTILE),
        model=HOSTILE,
        started_at=HOSTILE,
        stopped_early=HOSTILE,
    )
    assert "<script" not in page and 'href="javascript' not in page
    assert "&lt;script&gt;alert(1)" in page
    assert re.findall(r'href="([^"]*)"', page) == [f"http://127.0.0.1:8000/_debug/{REQUEST_ID}"]
    assert "default-src 'none'" in page


def test_no_model_reply_becomes_part_of_the_page(report: ModuleType) -> None:
    page = html_of(
        report,
        asked(
            "a",
            answer=HOSTILE,
            question=HOSTILE,
            expected=HOSTILE,
            answer_note=HOSTILE,
            judge={"equivalent": True, "reason": HOSTILE},
            judge_note=HOSTILE,
            judge_request_id=HOSTILE,
        ),
        mode="full",
        judge_model=HOSTILE,
    )
    assert "<script" not in page and 'href="javascript' not in page
    # The row's own request is linked from both tables; the hostile judge id is not a link.
    assert re.findall(r'href="([^"]*)"', page) == [f"http://127.0.0.1:8000/_debug/{REQUEST_ID}"] * 2
    assert "judge request" not in page


@pytest.mark.parametrize(
    "request_id",
    ["../../x", "javascript:alert(1)", "https://example.com/", f"{REQUEST_ID}/..", ""],
)
def test_only_a_real_request_id_becomes_a_link(report: ModuleType, request_id: str) -> None:
    assert "href=" not in html_of(report, result("a", request_id=request_id))


@pytest.mark.parametrize(
    "proxy", ["javascript:alert(1)//", "https://example.com", "http://127.0.0.1@example.com"]
)
def test_links_only_point_at_this_computer(report: ModuleType, proxy: str) -> None:
    page = html_of(report, result("a"), proxy=proxy)
    assert re.findall(r'href="([^"]*)"', page) == [f"http://127.0.0.1:8000/_debug/{REQUEST_ID}"]


def test_another_local_port_is_used_for_links(report: ModuleType) -> None:
    page = html_of(report, result("a"), proxy="http://localhost:9000")
    assert f'href="http://localhost:9000/_debug/{REQUEST_ID}"' in page


# --- the files ------------------------------------------------------------------------------


def write(folder: Path, name: str, content: object) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_the_newest_benchmark_is_used_and_other_json_is_ignored(
    report: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = tmp_path / "reports"
    write(reports, "benchmark-20261128-090000.json", document(result("old")))
    write(reports, "benchmark-20261129-090000.json", document(result("new")))
    write(reports, "zzz.json", {"not": "a benchmark"})
    write(reports / "metadata", "benchmark-29990101-000000.json", {})

    assert report.main([]) == 0

    assert capsys.readouterr().out.strip() == "reports/benchmark-20261129-090000.html"
    assert "<strong>new</strong>" in (reports / "benchmark-20261129-090000.html").read_text()
    assert not (reports / "benchmark-20261128-090000.html").exists()


def test_a_given_file_is_used(report: ModuleType, tmp_path: Path) -> None:
    path = write(tmp_path / "elsewhere", "mine.json", document(result("a")))
    assert report.main([str(path)]) == 0
    assert path.with_suffix(".html").is_file()


def test_broken_text_does_not_stop_the_report(report: ModuleType, tmp_path: Path) -> None:
    path = write(tmp_path, "b.json", document(result("a", notes=["half an emoji \ud83d"])))
    assert report.main([str(path)]) == 0
    assert "half an emoji" in path.with_suffix(".html").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "content",
    [
        {"results": []},
        document(result("a", before="1000")),
        document(result("a", level="<b>")),
        document(result("a"), mode="paid"),
        document(result("a", expected_match="yes"), mode="full"),
        document(result("a", judge={"equivalent": "false"}), mode="full"),
    ],
    ids=[
        "missing fields",
        "count as text",
        "unknown level",
        "unknown mode",
        "match as text",
        "verdict as text",
    ],
)
def test_an_unusable_file_is_refused(
    report: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], content: dict
) -> None:
    path = write(tmp_path, "bad.json", content)
    assert report.main([str(path)]) == 1
    assert "Cannot read" in capsys.readouterr().err
    assert not path.with_suffix(".html").exists()


def test_with_nothing_to_report_it_says_what_to_run(
    report: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    assert report.main([]) == 1
    assert "benchmark.py first" in capsys.readouterr().err
