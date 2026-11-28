"""Runs every benchmark case at every level through the proxy and saves the token counts.

Count mode only: each request asks the proxy to count and stop, which is free. The counting
does send the content to Anthropic, so use only generated, public or non-sensitive files.
This script never reads the API key. The proxy has it.

The proxy's reply does not say whether an optimizer failed (a page that could not be
downloaded looks like "0% saved"), so each request is also looked up in the proxy's log,
logs/requests.jsonl. Run this from the same folder as the proxy.

JS analogy: a Node script that runs a table of test requests and writes `results.json`.
"""

import argparse
import base64
import json
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx

from llm_interceptor_proxy.models import RequestRecord
from llm_interceptor_proxy.storage import Storage

MANIFEST = Path("fixtures/manifest.toml")
REPORTS = Path("reports")
LEVELS = ("off", "balanced", "aggressive")
KINDS = ("image", "pdf", "web")
DEFAULT_PROXY = "http://127.0.0.1:8000"
DEFAULT_MODEL = "claude-haiku-5-5"
_LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
_IMAGE_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
# One web page can take minutes: downloading, reading it in its own process, and counting.
_TIMEOUT = httpx.Timeout(600, connect=10)


class StopRun(Exception):
    """Carrying on would be pointless or unsafe."""


@dataclass
class Case:
    id: str
    kind: str
    source: str  # a file path, or the URL of a web case
    question: str


def local_proxy_url(text: str) -> str:
    """Only this computer is accepted.

    "Count only" is a request header that this proxy understands. Anthropic itself would
    ignore it and answer, which costs money, so the script must never talk to anything else.
    """
    try:
        url = httpx.URL(text)  # the same reading of the address that will be used to send
    except httpx.InvalidURL:
        url = None
    if (
        url is None
        or url.scheme != "http"
        or url.host not in _LOCAL_HOSTS
        or url.userinfo
        or url.path != "/"
        or url.query
    ):
        raise argparse.ArgumentTypeError(
            "must be a proxy on this computer, such as http://127.0.0.1:8000"
        )
    return text.rstrip("/")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure token savings (free, count only).")
    parser.add_argument("--mode", choices=["count", "full"], default="count")
    parser.add_argument("--cases", default="all", help='"all" or ids such as text_only,scanned')
    parser.add_argument("--levels", default=",".join(LEVELS), help="default: %(default)s")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="default: %(default)s")
    parser.add_argument("--proxy", default=DEFAULT_PROXY, type=local_proxy_url)
    args = parser.parse_args(argv)
    if args.mode == "full":
        parser.error("full mode is not built yet (Step 11)")
    return args


def load_cases(path: Path) -> list[Case]:
    with path.open("rb") as file:
        entries = tomllib.load(file).get("case", [])
    cases = []
    for entry in entries:
        kind = entry.get("kind")
        source = entry.get("url" if kind == "web" else "path")
        if kind not in KINDS or not all((entry.get("id"), source, entry.get("question"))):
            raise ValueError(f"unusable case in {path}: {entry.get('id') or entry}")
        cases.append(Case(entry["id"], kind, source, entry["question"]))
    ids = Counter(case.id for case in cases)
    repeated = [name for name, count in ids.items() if count > 1]
    if repeated:
        raise ValueError(f"case ids used twice in {path}: {', '.join(repeated)}")
    return cases


def _names(text: str) -> list[str]:
    return list(dict.fromkeys(part.strip() for part in text.split(",") if part.strip()))


def select_cases(cases: list[Case], wanted: str) -> list[Case]:
    if wanted == "all":
        return cases
    names = _names(wanted)
    unknown = [name for name in names if name not in {case.id for case in cases}]
    if unknown or not names:
        known = ", ".join(case.id for case in cases)
        raise ValueError(f"unknown case: {', '.join(unknown) or '(none given)'}. Known: {known}")
    return [case for case in cases if case.id in names]


def select_levels(wanted: str) -> list[str]:
    names = _names(wanted)
    if not names or any(name not in LEVELS for name in names):
        raise ValueError(f"levels must be chosen from: {', '.join(LEVELS)}")
    return [level for level in LEVELS if level in names]


def build_body(case: Case, model: str) -> dict:
    """One user message: the attachment and the question, or the link and the question."""
    if case.kind == "web":
        content: object = f"{case.source}\n\n{case.question}"
    else:
        path = Path(case.source)
        if case.kind == "pdf":
            block, media_type = "document", "application/pdf"
        else:
            block, media_type = "image", _IMAGE_TYPES[path.suffix.lower()]
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        source = {"type": "base64", "media_type": media_type, "data": data}
        content = [{"type": block, "source": source}, {"type": "text", "text": case.question}]
    return {
        "model": model,
        "max_tokens": 512,
        "messages": [{"role": "user", "content": content}],
    }


def tag_of(case: Case, level: str) -> str:
    return f"bench:{case.id}:{level}"


def build_headers(case: Case, level: str) -> dict[str, str]:
    headers = {
        "x-api-key": "dummy",  # the proxy swaps in the real key
        "X-Proxy-Count-Only": "true",  # always: this is what keeps the run free
        "X-Optimize-Level": level,
        "X-Proxy-Tag": tag_of(case, level),
    }
    if case.kind == "web":
        headers["X-Optimize-Web"] = "true"
        headers["X-Proxy-Count-Simple"] = "true"
    return headers


def empty_row(case: Case, level: str) -> dict:
    return {
        "case": case.id,
        "kind": case.kind,
        "level": level,
        "tokens_before": None,
        "tokens_after": None,
        "saved_pct": None,
        "request_id": None,
        "answer": None,  # the next three are for full mode (Step 11)
        "expected_match": None,
        "judge": None,
        "error": None,
        # Not in the spec's file shape:
        "source": case.source,
        "status": "failed",  # "ok", "failed" or "not_applicable"
        "problems": [],
        "notes": [],
        "actions": [],
        "tokens_before_estimated": False,
        "saved_tokens": None,
        "tokens_simple": None,
        "tokens_simple_note": None,
        "truncated_chars": None,
        "web_images_sent": None,
        "optimize_ms": None,
    }


def _finish(row: dict, problems: list[str]) -> dict:
    row["problems"] = problems
    row["error"] = problems[0] if problems else None
    row["status"] = "failed" if problems else "ok"
    return row


def find_problems(case: Case, level: str, record: RequestRecord) -> list[str]:
    """Why this row must not be trusted as a measurement. Empty means it can be."""
    problems = list(record.errors)
    problems += [f"{d.id}: {d.reason}" for d in record.decisions if d.action == "error"]
    if record.tokens_before_estimated:
        problems.append("Before is an estimate, not a real count")
    elif record.tokens_before is None:
        problems.append("no Before count")
    if record.tokens_after is None:
        problems.append("no After count")
    if level == "off":  # nothing is optimized, so there are no decisions to check
        return problems
    # No error is not enough: also require proof that the optimizer saw this attachment.
    own = [d for d in record.decisions if d.kind == case.kind]
    if not own:
        problems.append(f"the proxy recorded no {case.kind} attachment")
    elif case.kind == "web":
        problems += [f"{d.id}: nothing added ({d.reason})" for d in own if d.action == "skipped"]
    return problems


def _describe_record(row: dict, record: RequestRecord) -> None:
    """Copy into the row what the proxy did, including things that are worth knowing."""
    row["actions"] = [f"{d.id} {d.kind} {d.action}: {d.reason}" for d in record.decisions]
    row["optimize_ms"] = record.timings_ms.get("optimize_ms")
    web = [d for d in record.decisions if d.kind == "web"]
    if not web:
        return
    row["truncated_chars"] = sum(d.details.get("truncated_chars") or 0 for d in web)
    row["web_images_sent"] = sum(len(d.details.get("images") or []) for d in web)
    for decision in web:
        skipped = decision.details.get("skipped_images") or []
        if skipped:
            reasons = Counter(str(item.get("reason")) for item in skipped)
            listed = "; ".join(f"{count} x {reason}" for reason, count in reasons.items())
            row["notes"].append(f"{decision.id}: pictures not used: {listed}")
        if decision.details.get("images_left_out"):
            row["notes"].append(f"{decision.id}: {decision.details['images_left_out']}")


def run_one(client: httpx.Client, storage: Storage, case: Case, level: str, model: str) -> dict:
    row = empty_row(case, level)
    if case.kind == "web" and level == "off":
        row["status"] = "not_applicable"
        row["notes"] = ["no page is fetched at level off"]
        return row
    try:
        response = client.post(
            "/v1/messages", json=build_body(case, model), headers=build_headers(case, level)
        )
    except httpx.ConnectError as error:
        raise StopRun(f"the proxy cannot be reached: {error}") from error
    except httpx.HTTPError as error:
        return _finish(row, [f"request failed: {type(error).__name__}: {error}"])
    try:
        reply = response.json()
    except ValueError:
        reply = None
    if not response.is_success:
        return _finish(row, [f"HTTP {response.status_code}: {response.text[:300]}"])
    if not isinstance(reply, dict) or reply.get("proxy_count_only") is not True:
        raise StopRun(
            "a reply was not a count-only reply, so this may not be the proxy. Check the "
            "address, and check your Anthropic usage page for unexpected charges."
        )

    for name in (
        "tokens_before",
        "tokens_after",
        "tokens_before_estimated",
        "saved_tokens",
        "saved_pct",
        "request_id",
        "tokens_simple",
        "tokens_simple_note",
    ):
        if name in reply:
            row[name] = reply[name]

    record = storage.find_record(str(row["request_id"]))
    if record is None or record.tag != tag_of(case, level) or not record.count_only:
        return _finish(
            row,
            [
                "no matching line in logs/requests.jsonl, so failures cannot be ruled out "
                "(run this from the folder the proxy runs in)"
            ],
        )
    _describe_record(row, record)
    if case.kind == "web" and "tokens_simple" not in reply:
        row["tokens_simple_note"] = "the proxy did not return a simple-Markdown count"
    return _finish(row, find_problems(case, level, record))


def progress_line(row: dict) -> str:
    name = f"{row['case']} {row['level']}"
    if row["status"] == "not_applicable":
        return f"{name}: not applicable ({row['notes'][0]})"
    if row["status"] == "failed":
        return f"{name}: FAILED: {row['error']}"
    line = f"{name}: {row['tokens_before']:,} -> {row['tokens_after']:,}"
    if row["saved_pct"] is not None:
        line += f" ({row['saved_pct']}% saved)"
    if row["tokens_simple"] is not None:
        line += f"; simple Markdown {row['tokens_simple']:,}"
    elif row["tokens_simple_note"]:
        line += f"; no simple-Markdown count: {row['tokens_simple_note']}"
    return line


def run(
    client: httpx.Client, storage: Storage, cases: list[Case], levels: list[str], model: str
) -> tuple[list[dict], str | None]:
    """Every case at every level, one at a time. Returns the rows and why it stopped early."""
    results: list[dict] = []
    total = len(cases) * len(levels)
    for case in cases:
        for level in levels:
            try:
                row = run_one(client, storage, case, level, model)
            except StopRun as stop:
                return results, str(stop)
            results.append(row)
            print(f"[{len(results)}/{total}] {progress_line(row)}", flush=True)
    return results, None


def check_proxy(client: httpx.Client) -> str | None:
    """Why the address cannot be used, or None. Sends no content."""
    try:
        reply = client.get("/health")
        if reply.is_success and reply.json().get("status") == "ok":
            return None
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        return f"{type(error).__name__}: {error}"
    return f"/health answered HTTP {reply.status_code}"


def benchmark(client: httpx.Client, args: argparse.Namespace) -> int:
    try:
        cases = select_cases(load_cases(MANIFEST), args.cases)
        levels = select_levels(args.levels)
    except (OSError, ValueError) as error:
        print(f"Cannot start: {error}", file=sys.stderr)
        return 1
    missing = [c.source for c in cases if c.kind != "web" and not Path(c.source).is_file()]
    if missing:
        print(f"Missing files: {', '.join(missing)}. Run `make fixtures`.", file=sys.stderr)
        return 1
    unknown = [c.source for c in cases if c.kind == "image"]
    unknown = [source for source in unknown if Path(source).suffix.lower() not in _IMAGE_TYPES]
    if unknown:
        print(f"Unsupported image type: {', '.join(unknown)}", file=sys.stderr)
        return 1
    problem = check_proxy(client)
    if problem:
        print(f"No proxy at {args.proxy} ({problem}). Start it with `make dev`.", file=sys.stderr)
        return 1

    started = datetime.now().astimezone()
    print(f"Count only (free). Content is sent to Anthropic for counting. Model: {args.model}")
    results, stopped = run(client, Storage(), cases, levels, args.model)

    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"benchmark-{started:%Y%m%d-%H%M%S}.json"
    report = {
        "started_at": started.isoformat(timespec="seconds"),
        "mode": args.mode,
        "model": args.model,
        "proxy": args.proxy,
        "stopped_early": stopped,
        "results": results,
    }
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    failed = sum(row["status"] == "failed" for row in results)
    if stopped:
        print(f"STOPPED EARLY: {stopped}", file=sys.stderr)
    print(f"{len(results)} rows, {failed} failed")
    print(path)
    return 1 if failed or stopped else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # trust_env=False: never send a local request through a system proxy. No redirects either.
    with httpx.Client(
        base_url=args.proxy, timeout=_TIMEOUT, trust_env=False, follow_redirects=False
    ) as client:
        return benchmark(client, args)


if __name__ == "__main__":
    sys.exit(main())
