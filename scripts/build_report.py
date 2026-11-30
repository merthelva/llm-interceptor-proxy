"""Turns a benchmark JSON file into one HTML page: totals, charts and tables.

Total rules: each level is added up on its own, files and web pages are never added
together, a file used by several cases counts once, and only rows with two real counts and
no problems are added. Real counts are never mixed with local estimates.

A full run also gets a quality table, and a headline for the files (and, apart from them,
the web pages) that passed. A file passes only if EVERY selected question about it did.
A run that stopped early gets no headline, because a question may never have been asked.

The page is opened straight from disk. It has no JavaScript, and everything from the JSON
(file names, reasons that quote web pages) is treated as untrusted text.

JS analogy: a static-site generation step, with Jinja2 in place of server-side JSX.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Literal

from benchmark import DEFAULT_PROXY, LEVELS, REPORTS, local_proxy_url
from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel, StrictBool, StrictInt, ValidationError

from llm_interceptor_proxy.storage import is_request_id

_TEMPLATES = Path(__file__).parent / "templates"
_GROUPS = (("Files (images and PDFs)", ("image", "pdf")), ("Web pages", ("web",)))


# The shape of the JSON file, checked before anything is shown. Strict: "5" is not a count.
class Verdict(BaseModel):
    equivalent: StrictBool | None  # strict: "false" must never be read as a yes or a no
    reason: str = ""


class Row(BaseModel):
    case: str
    kind: Literal["image", "pdf", "web"]
    level: Literal["off", "balanced", "aggressive"]
    source: str
    status: Literal["ok", "failed", "not_applicable"]
    tokens_before: StrictInt | None
    tokens_after: StrictInt | None
    tokens_before_estimated: StrictBool
    request_id: str | None = None
    problems: list[str] = []
    notes: list[str] = []
    actions: list[str] = []
    tokens_simple: StrictInt | None = None
    tokens_simple_note: str | None = None
    truncated_chars: StrictInt | None = None
    web_images_sent: StrictInt | None = None
    optimize_ms: float | None = None
    # Full mode only:
    question: str | None = None
    expected: str | None = None
    answer: str | None = None
    answer_note: str | None = None
    expected_match: StrictBool | None = None
    stop_reason: str | None = None
    judge: Verdict | None = None
    judge_note: str | None = None
    judge_request_id: str | None = None
    judge_input_tokens: StrictInt | None = None
    judge_output_tokens: StrictInt | None = None
    actual_input_tokens: StrictInt | None = None
    output_tokens: StrictInt | None = None
    unchanged: StrictBool = False
    evidence_sent: StrictBool | None = None


class Calls(BaseModel):
    answers: StrictInt
    judge: StrictInt


class Report(BaseModel):
    started_at: str
    mode: Literal["count", "full"]
    model: str
    judge_model: str | None = None
    skip_judge: StrictBool = False
    planned_calls: Calls | None = None
    paid_calls: Calls | None = None
    proxy: str = DEFAULT_PROXY
    stopped_early: str | None = None
    results: list[Row]


def usable(row: Row) -> bool:
    """Two real counts and nothing wrong. Checked again here, not just taken from `status`."""
    return (
        row.status == "ok"
        and not row.problems
        and not row.tokens_before_estimated
        and row.tokens_before is not None
        and row.tokens_after is not None
    )


def saving(before: int, after: int) -> dict:
    """`pct` is negative when more is sent than before, and None when there is no base."""
    saved = before - after
    pct = round(saved / before * 100, 1) if before else None
    return {"before": before, "after": after, "saved": saved, "pct": pct}


def _once_per_source(rows: list[Row]) -> list[Row]:
    """The first of `rows` for each file or URL."""
    first: dict[str, Row] = {}
    for row in rows:
        first.setdefault(row.source, row)
    return list(first.values())


def _total(rows: list[Row]) -> dict:
    """One summary card: the rows of one group at one level."""
    good = [row for row in rows if usable(row)]
    counted = _once_per_source(good)
    card: dict = {
        "rows": len(counted),
        "left_out": sum(row.status != "not_applicable" and not usable(row) for row in rows),
        "repeats": len(good) - len(counted),
        "not_applicable": sum(row.status == "not_applicable" for row in rows),
        "total": None,  # no usable row means no number, not "0% saved"
    }
    if counted:
        card["total"] = saving(
            sum(row.tokens_before or 0 for row in counted),
            sum(row.tokens_after or 0 for row in counted),
        )
    return card


def _simple_total(rows: list[Row]) -> dict:
    """Web pages against simple Markdown, using only rows that have both real counts."""
    good = _once_per_source([row for row in rows if usable(row)])
    counted = [row for row in good if row.tokens_simple is not None]
    card: dict = {
        "rows": len(counted),
        "without": len(good) - len(counted),
        "truncated_chars": sum(row.truncated_chars or 0 for row in counted),
        "cut_rows": sum(bool(row.truncated_chars) for row in counted),
        "images": sum(row.web_images_sent or 0 for row in counted),
        "total": None,
    }
    if counted:
        card["total"] = saving(
            sum(row.tokens_simple or 0 for row in counted),
            sum(row.tokens_after or 0 for row in counted),
        )
    return card


def summaries(rows: list[Row]) -> list[dict]:
    levels = [level for level in LEVELS if any(row.level == level for row in rows)]
    groups = []
    for title, kinds in _GROUPS:
        members = [row for row in rows if row.kind in kinds]
        if not members:
            continue
        web = kinds == ("web",)
        cards = []
        for level in levels:
            at_level = [row for row in members if row.level == level]
            card = {"level": level, **_total(at_level)}
            # At "off" no page is fetched, so there is nothing to compare.
            card["simple"] = _simple_total(at_level) if web and level != "off" else None
            cards.append(card)
        groups.append({"title": title, "web": web, "cards": cards})
    return groups


def passed(row: Row) -> bool:
    """A trustworthy measurement with the right answer. Checked again here from the parts.

    For a web page the supporting text must also have been sent. Without it, a right answer
    may come from the model's memory.
    """
    return (
        usable(row)
        and row.answer_note is None
        and row.expected_match is True
        and (row.kind != "web" or row.evidence_sent is True)
    )


def headlines(rows: list[Row]) -> list[dict]:
    """Per group and level: the savings on what passed, with the all-usable savings beside it."""
    result = []
    for _, kinds in _GROUPS:
        web = kinds == ("web",)
        cards = []
        for level in LEVELS:
            at_level = [
                row
                for row in rows
                if row.kind in kinds and row.level == level and row.status != "not_applicable"
            ]
            if level == "off" or not at_level:
                continue
            sources: dict[str, list[Row]] = {}
            for row in at_level:
                sources.setdefault(row.source, []).append(row)
            good = [m for m in sources.values() if all(passed(row) for row in m)]
            good_rows = [row for members in good for row in members]
            cards.append(
                {
                    "level": level,
                    "passed": len(good),
                    "of": len(sources),
                    "questions": len(at_level),
                    "total": _total(good_rows)["total"],
                    "all": _total(at_level),
                    "simple": _simple_total(good_rows) if web else None,
                }
            )
        if cards:
            noun = "web pages" if web else "files"
            result.append(
                {
                    "title": f"Savings on {noun} that passed their check questions",
                    "noun": noun,
                    "web": web,
                    "cards": cards,
                }
            )
    return result


def charts(rows: list[Row]) -> list[dict]:
    """One chart per case. Bars are scaled to the largest number within that case only."""
    cases: dict[str, list[Row]] = {}
    for row in rows:
        if row.status != "not_applicable":
            cases.setdefault(row.case, []).append(row)
    result = []
    for name, members in cases.items():
        numbers = [
            n for row in members if usable(row) for n in (row.tokens_before, row.tokens_after) if n
        ]
        largest = max(numbers, default=0)
        bars = []
        for row in members:
            entry: dict = {"level": row.level, "bars": None}
            if usable(row):  # a failed or estimated row gets words, never a bar
                entry["bars"] = [
                    {
                        "label": label,
                        "tokens": tokens,
                        # At least a sliver, so a small number is not mistaken for nothing.
                        "width": max(round(100 * tokens / largest, 2), 0.5) if tokens else 0,
                    }
                    for label, tokens in (
                        ("before", row.tokens_before or 0),
                        ("after", row.tokens_after or 0),
                    )
                ]
            bars.append(entry)
        result.append({"case": name, "web": members[0].kind == "web", "levels": bars})
    return result


def table_rows(report: Report) -> list[dict]:
    try:
        base = local_proxy_url(report.proxy)
    except argparse.ArgumentTypeError:
        base = DEFAULT_PROXY

    def link_to(request_id: str | None) -> str | None:
        # Only an id in the proxy's own format ever becomes part of a link.
        if request_id and is_request_id(request_id):
            return f"{base}/_debug/{request_id}"
        return None

    rows = []
    for row in report.results:
        result = None
        if usable(row):
            result = saving(row.tokens_before or 0, row.tokens_after or 0)
        simple = None
        if usable(row) and row.tokens_simple is not None:
            simple = saving(row.tokens_simple, row.tokens_after or 0)
        rows.append(
            {
                "row": row,
                "link": link_to(row.request_id),
                "judge_link": link_to(row.judge_request_id),
                "passed": passed(row),
                "saving": result,
                "simple": simple,
            }
        )
    return rows


def _number(value: int | None) -> str:
    return "—" if value is None else f"{value:,}"


def _percent(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value}% saved" if value >= 0 else f"{-value}% MORE sent"


def render(report: Report) -> str:
    # autoescape=True: every {{ value }} is HTML-escaped. Plain Jinja2 leaves this off.
    environment = Environment(
        loader=FileSystemLoader(_TEMPLATES),
        autoescape=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters["number"] = _number
    environment.filters["percent"] = _percent
    rows = table_rows(report)
    return environment.get_template("report.html").render(
        report=report,
        groups=summaries(report.results),
        charts=charts(report.results),
        rows=rows,
        full=report.mode == "full",
        headlines=headlines(report.results) if report.mode == "full" else [],
        quality=[r for r in rows if r["row"].status != "not_applicable"],
        web_rows=[r for r in rows if r["row"].kind == "web" and r["row"].level != "off"],
        failed=sum(row.status == "failed" for row in report.results),
    )


def newest_report(folder: Path) -> Path | None:
    # The names hold the start time, so the last name in order is the newest run.
    return max(folder.glob("benchmark-*.json"), default=None, key=lambda path: path.name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make the HTML report from a benchmark.")
    parser.add_argument("path", nargs="?", type=Path, help="default: newest in reports/")
    args = parser.parse_args(argv)
    path = args.path or newest_report(REPORTS)
    if path is None:
        print("No benchmark results in reports/. Run scripts/benchmark.py first.", file=sys.stderr)
        return 1
    try:
        # Python's reader first: Pydantic's own refuses a whole file over half of a two-part
        # character, such as an emoji that was cut in the middle. The shape is still checked.
        report = Report.model_validate(json.loads(path.read_bytes()))
    except (OSError, ValueError, RecursionError, ValidationError) as error:
        print(f"Cannot read {path}: {error}", file=sys.stderr)
        return 1
    target = path.with_suffix(".html")
    if target == path:
        print(f"{path} is already an HTML file; give the JSON file", file=sys.stderr)
        return 1
    # errors="replace": broken text from a web page must not stop the report.
    target.write_text(render(report), encoding="utf-8", errors="replace")
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
