"""Runs every benchmark case at every level through the proxy and saves the results.

Count mode (the default): each request asks the proxy to count and stop, which is free.
Full mode: each question is really answered, which COSTS MONEY. It asks before it starts,
counts for free before each paid call, and never retries a paid call.

Both modes send the content to Anthropic, so use only generated, public or non-sensitive
files. This script never reads the API key. The proxy has it.

Your own cases go in their own file, in the folder `my_cases/`, which Git ignores:
`--manifest my_cases/cases.toml` uses only the cases in that file. Paths inside it are read
from the folder you run this in, like the ones in the built-in file.

The proxy's reply does not say whether an optimizer failed (a page that could not be
downloaded looks like "0% saved"), so each request is also looked up in the proxy's log,
logs/requests.jsonl. Run this from the same folder as the proxy.

JS analogy: a Node script that runs a table of test requests and writes `results.json`.
"""

import argparse
import base64
import json
import re
import sys
import tomllib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import grading
import httpx

from llm_interceptor_proxy.models import RequestRecord
from llm_interceptor_proxy.storage import Storage

# A case may only name files inside this folder. Taken from where this script lives, not from
# where it is run: run from your home folder, "inside this folder" would allow almost anything.
PROJECT_DIR = Path(__file__).resolve().parents[1]
MANIFEST = Path("fixtures/manifest.toml")
REPORTS = Path("reports")
LEVELS = ("off", "balanced", "aggressive")
KINDS = ("image", "pdf", "web")
DEFAULT_PROXY = "http://127.0.0.1:8000"
DEFAULT_MODEL = "claude-haiku-5-5"
_LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
# An id travels in a request header, which cannot hold every character. Spelled out because
# "\w" would also allow letters and digits of other alphabets.
_CASE_ID = re.compile(r"[A-Za-z0-9_-]+")
_IMAGE_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
# The first bytes of each kind of file. WebP is checked separately: its mark comes in two parts.
_FILE_STARTS = {
    "application/pdf": (b"%PDF-",),
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/gif": (b"GIF87a", b"GIF89a"),
}
# One web page can take minutes: downloading, reading it in its own process, and counting.
_TIMEOUT = httpx.Timeout(600, connect=10)
# Thinking counts toward this limit, so a small one can end a reply before any text.
# Free counts ignore it.
MAX_TOKENS = 4096
_UNFINISHED = "the run did not finish"
_COUNT_REFUSED = re.compile(r"count (before|after): HTTP (401|403):")  # as the proxy logs it
_CHECK_USAGE = "Check the address, and your Anthropic usage page for unexpected charges."


class StopRun(Exception):
    """Carrying on would be pointless or unsafe. `row` is a result that must still be saved."""

    def __init__(self, reason: str, row: dict | None = None) -> None:
        super().__init__(reason)
        self.row = row


@dataclass
class Case:
    id: str
    kind: str
    source: str  # a file path, or the URL of a web case
    question: str
    # Only full mode needs these:
    expected: str | None = None
    accept: tuple[str, ...] = ()  # other ways to write the expected answer
    evidence: str | None = None  # web only: text that must be in what was sent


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
    parser = argparse.ArgumentParser(description="Measure token savings and answer quality.")
    parser.add_argument(
        "--mode",
        choices=["count", "full"],
        default="count",
        help="count is free; full makes PAID calls (default: %(default)s)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST,
        help="the file that lists the cases; only its cases are used (default: %(default)s)",
    )
    parser.add_argument("--cases", default="all", help='"all" or ids such as text_only,scanned')
    parser.add_argument("--levels", default=",".join(LEVELS), help="default: %(default)s")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="default: %(default)s")
    parser.add_argument("--judge-model", default=DEFAULT_MODEL, help="default: %(default)s")
    parser.add_argument("--skip-judge", action="store_true", help="full mode: no judge calls")
    parser.add_argument("--yes", action="store_true", help="full mode: start without asking")
    parser.add_argument("--proxy", default=DEFAULT_PROXY, type=local_proxy_url)
    return parser.parse_args(argv)


def load_cases(path: Path) -> list[Case]:
    with path.open("rb") as file:
        entries = tomllib.load(file).get("case", [])
    cases = []
    for entry in entries:
        kind = entry.get("kind")
        source = entry.get("url" if kind == "web" else "path")
        if kind not in KINDS or not all((entry.get("id"), source, entry.get("question"))):
            raise ValueError(f"unusable case in {path}: {entry.get('id') or entry}")
        # Checked here, so one bad id stops the run before any case is sent.
        case_id = entry["id"]
        if not isinstance(case_id, str) or not _CASE_ID.fullmatch(case_id):
            raise ValueError(
                f"unusable case id {case_id!r} in {path}: use only English letters, numbers, "
                "underscores and hyphens"
            )
        expected, accept = entry.get("expected"), entry.get("accept", [])
        evidence = entry.get("evidence")
        texts = [t for t in (expected, evidence) if t is not None]
        if not isinstance(accept, list) or not all(
            isinstance(t, str) and t.strip() for t in [*texts, *accept]
        ):
            raise ValueError(f"unusable answer settings in {path}: {entry['id']}")
        cases.append(
            Case(entry["id"], kind, source, entry["question"], expected, tuple(accept), evidence)
        )
    if not cases:  # such as a misspelled heading: a run of nothing must not look successful
        raise ValueError(f"no [[case]] entries in {path}")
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


def _starts_like(path: Path, kind: str) -> bool:
    """Do the first bytes match the type the file will be sent as? Not a check of the rest."""
    media_type = "application/pdf" if kind == "pdf" else _IMAGE_TYPES[path.suffix.lower()]
    with path.open("rb") as file:
        start = file.read(12)
    if media_type == "image/webp":
        return start[:4] == b"RIFF" and start[8:12] == b"WEBP"
    return start.startswith(_FILE_STARTS[media_type])


def refused_files(cases: list[Case]) -> list[str]:
    """Why files that the cases name must not be sent. Empty means all of them may be.

    A case file can come from someone else, and whatever it names goes to Anthropic, even in
    the free count mode. So a file must be inside the project folder, after following any
    shortcuts, and must start like a PDF or image. The second rule is what protects other
    files in the project, such as the secrets file. A real PDF or image inside the project
    can still be named.
    """
    project = PROJECT_DIR.resolve()
    problems = []
    for case in cases:
        if case.kind == "web":
            continue
        path = Path(case.source)
        try:
            if not path.resolve().is_relative_to(project):
                problems.append(f"{case.source} is outside the project folder")
            elif not _starts_like(path, case.kind):
                wanted = "a PDF" if case.kind == "pdf" else "the image type its name says"
                problems.append(f"{case.source} does not start like {wanted}")
        except OSError as error:
            problems.append(f"{case.source} cannot be read ({type(error).__name__})")
    return problems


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
    # No temperature, top_p or top_k: current models reject them, and a model override must work.
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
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
        "answer": None,  # the next three are only filled in full mode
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


# --- full mode: paid calls ------------------------------------------------------------------


def full_row(case: Case, level: str) -> dict:
    return {
        **empty_row(case, level),
        "question": case.question,
        "expected": case.expected,
        "answer_note": None,  # why there is no answer that can be checked
        "stop_reason": None,
        "output_tokens": None,
        "actual_input_tokens": None,  # what the API says it billed, from the proxy's log
        "unchanged": False,  # every attachment went out exactly as it came in
        "evidence_sent": None,  # web only
        "judge_note": None,
        "judge_request_id": None,
        "judge_input_tokens": None,
        "judge_output_tokens": None,
    }


def planned_calls(cases: list[Case], levels: list[str], skip_judge: bool) -> tuple[int, int]:
    """The most answer calls and judge calls a run can make."""
    answers = sum(not (c.kind == "web" and level == "off") for c in cases for level in levels)
    judged = 0
    if not skip_judge and "off" in levels:  # without "off" there is nothing to compare with
        judged = sum(c.kind != "web" for c in cases) * sum(level != "off" for level in levels)
    return answers, judged


def confirmed(args: argparse.Namespace) -> bool:
    if args.yes:
        return True
    try:
        return input("Type y to make these paid calls: ").strip().lower() == "y"
    except EOFError:  # nobody is there to answer
        return False


def _paid_post(
    client: httpx.Client,
    storage: Storage,
    body: dict,
    headers: dict[str, str],
    sent: dict[str, int],
    counter: str,
) -> tuple[httpx.Response | None, RequestRecord | None, str | None, str | None]:
    """One paid request, never retried: (reply, log line, problem, reason to stop the run).

    A successful reply must carry the proxy's request id and have its own line in the log.
    Anything else means the money may be going somewhere this script cannot see.
    """
    try:
        response = client.post("/v1/messages", json=body, headers=headers)
    except httpx.ConnectError as error:  # nothing was sent, so it is not counted
        reason = f"the proxy cannot be reached: {error}"
        return None, None, reason, reason
    except httpx.HTTPError as error:
        sent[counter] += 1
        problem = f"request failed, it may still be billed: {type(error).__name__}: {error}"
        return None, None, problem, None
    sent[counter] += 1
    request_id = response.headers.get("x-proxy-request-id")
    record = storage.find_record(request_id) if request_id else None
    if record is not None and (record.tag != headers["X-Proxy-Tag"] or record.count_only):
        record = None
    if not response.is_success:
        problem = f"HTTP {response.status_code}: {response.text[:300]}"
        stop = None
        if response.status_code in (401, 403):  # every later call would fail the same way
            stop = f"key or permission error (HTTP {response.status_code})"
        return response, record, problem, stop
    if record is None:
        problem = (
            "no matching line in logs/requests.jsonl for this paid reply (run this from the "
            "folder the proxy runs in)"
            if request_id
            else "the reply had no X-Proxy-Request-Id, so it may not be from the proxy"
        )
        return response, None, problem, f"{problem}. {_CHECK_USAGE}"
    return response, record, None, None


def _json_of(response: httpx.Response) -> object:
    try:
        return response.json()
    except (ValueError, RecursionError):
        return None


def _evidence_sent(storage: Storage, request_id: str, evidence: str) -> bool | None:
    """Read back what the proxy saved for THIS paid request. None: it cannot be checked."""
    path = storage.debug_dir / request_id / "optimized_request.json"
    try:
        request = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return None
    return grading.evidence_in_request(request, evidence)


def _describe_paid(
    row: dict, case: Case, level: str, record: RequestRecord, free: dict, storage: Storage
) -> None:
    for name in (
        "request_id",
        "tokens_before",
        "tokens_after",
        "tokens_before_estimated",
        "saved_tokens",
        "saved_pct",
        "actual_input_tokens",
    ):
        row[name] = getattr(record, name)
    _describe_record(row, record)
    own = [d for d in record.decisions if d.kind == case.kind]
    if level != "off" and case.kind != "web":
        row["unchanged"] = bool(own) and all(d.action == "passthrough" for d in own)
    if case.kind != "web":
        return
    if case.evidence:
        row["evidence_sent"] = _evidence_sent(storage, record.request_id, case.evidence)
    # The simple-Markdown count comes from the free check, which downloaded the page again.
    # It is only used when both downloads led to the same number of tokens sent.
    if free["tokens_simple"] is None:
        row["tokens_simple_note"] = free["tokens_simple_note"]
    elif free["tokens_after"] != record.tokens_after:
        row["tokens_simple_note"] = "the page counted differently in the free check"
    else:
        row["tokens_simple"] = free["tokens_simple"]
        row["notes"].append("the simple-Markdown count is from a separate download")


def answer_one(
    client: httpx.Client,
    storage: Storage,
    case: Case,
    level: str,
    model: str,
    sent: dict[str, int],
) -> dict:
    """A free check, then the paid question. The paid call is skipped if the check fails."""
    row = full_row(case, level)
    free = run_one(client, storage, case, level, model)
    if free["status"] == "not_applicable":
        row.update(status="not_applicable", notes=free["notes"])
        return row
    if free["status"] != "ok":
        for name in ("request_id", "actions", "notes"):
            row[name] = free[name]
        row["answer_note"] = "no paid call: the free check found a problem"
        _finish(row, [f"free check: {problem}" for problem in free["problems"]])
        # A bad key shows up here first, as a failed count. Every later row would fail too.
        if any(_COUNT_REFUSED.match(problem) for problem in free["problems"]):
            raise StopRun("key or permission error in the free count", row)
        return row

    headers = build_headers(case, level)
    del headers["X-Proxy-Count-Only"]  # this one is meant to be answered
    headers.pop("X-Proxy-Count-Simple", None)  # the proxy allows it on free requests only
    response, record, problem, stop = _paid_post(
        client, storage, build_body(case, model), headers, sent, "answers"
    )
    problems = [problem] if problem else []
    if record is not None:
        _describe_paid(row, case, level, record, free, storage)
        problems += find_problems(case, level, record)
    if response is not None and response.is_success and record is not None:
        text, row["stop_reason"], row["output_tokens"], row["answer_note"] = grading.read_answer(
            _json_of(response)
        )
        row["answer"] = text
    else:
        row["answer_note"] = "no reply"
    _finish(row, problems)
    # A right answer from a broken request proves nothing: a model can answer from memory.
    if row["status"] == "ok" and row["answer_note"] is None and case.expected:
        row["expected_match"] = grading.matches(row["answer"], [case.expected, *case.accept])
    if stop:
        raise StopRun(stop, row)
    return row


def _no_judge_reason(row: dict, reference: dict | None, skip_judge: bool) -> str | None:
    if row["kind"] == "web":
        return "web pages are not judged"
    if skip_judge:
        return "skipped (--skip-judge)"
    if row["status"] != "ok" or row["answer_note"] is not None:
        return "no usable answer to judge"
    if reference is None:
        return "no reference: level off was not run"
    if reference["expected_match"] is not True:
        return "no reference: the off answer failed or was wrong"
    return None


def judge_one(
    client: httpx.Client,
    storage: Storage,
    row: dict,
    reference: dict,
    judge_model: str,
    sent: dict[str, int],
) -> None:
    """Ask whether the two answers agree, and put the verdict into `row`."""
    prompt = grading.judge_prompt(row["question"], reference["answer"], row["answer"])
    body = {
        "model": judge_model,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {
        "x-api-key": "dummy",
        "X-Optimize-Level": "off",  # the prompt goes through untouched, and no link is fetched
        "X-Proxy-Tag": f"judge:{row['case']}:{row['level']}",
    }
    response, record, problem, stop = _paid_post(client, storage, body, headers, sent, "judge")
    row["judge"] = dict(grading.JUDGE_ERROR)
    if record is not None:
        row["judge_request_id"] = record.request_id
        row["judge_input_tokens"] = record.actual_input_tokens
    if problem is None and response is not None:
        text, _, row["judge_output_tokens"], problem = grading.read_answer(_json_of(response))
        if problem is None:
            row["judge"] = grading.parse_judge(text)
            if row["judge"]["equivalent"] is None:
                problem = "the verdict could not be read"
    row["judge_note"] = problem
    if stop:
        raise StopRun(stop)


def full_line(row: dict) -> str:
    line = progress_line(row)
    if row["status"] != "ok":
        return line
    if row["expected_match"] is None:
        line += f"; no usable answer: {row['answer_note']}"
    else:
        line += "; expected answer: " + ("yes" if row["expected_match"] else "NO")
    if row["judge"] is not None:
        verdicts = {True: "agrees", False: "DIFFERS", None: "? (judge error)"}
        line += f"; judge: {verdicts[row['judge']['equivalent']]}"
    return line


def run_full(
    client: httpx.Client,
    storage: Storage,
    cases: list[Case],
    levels: list[str],
    args: argparse.Namespace,
    report: dict,
    save: Callable[[], None],
) -> str | None:
    """Fills `report` and saves it after every paid call. Returns why it stopped early."""
    results, sent = report["results"], report["paid_calls"]
    total = len(cases) * len(levels)

    def keep(row: dict) -> None:
        results.append(row)
        save()

    for case in cases:
        reference = None  # this case's answer at level off, which always runs first
        for level in levels:
            try:
                try:
                    row = answer_one(client, storage, case, level, args.model, sent)
                except StopRun as stop:
                    if stop.row is not None:  # a paid call is never left out of the results
                        keep(stop.row)
                        print(f"[{len(results)}/{total}] {full_line(stop.row)}", flush=True)
                    return str(stop)
                keep(row)  # before judging: a paid answer must not be lost
                if level == "off":
                    reference = row
                elif row["status"] != "not_applicable":
                    row["judge_note"] = _no_judge_reason(row, reference, args.skip_judge)
                    if row["judge_note"] is None and reference is not None:
                        judge_one(client, storage, row, reference, args.judge_model, sent)
                        save()
            except StopRun as stop:  # from the judge
                save()
                return str(stop)
            print(f"[{len(results)}/{total}] {full_line(row)}", flush=True)
    return None


def write_report(path: Path, report: dict) -> None:
    # Written beside the file and then swapped in, so an interrupted save keeps the last one.
    draft = path.with_name(path.name + ".tmp")
    draft.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    draft.replace(path)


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
        cases = select_cases(load_cases(args.manifest), args.cases)
        levels = select_levels(args.levels)
    except (OSError, ValueError) as error:
        print(f"Cannot start: {error}", file=sys.stderr)
        return 1
    missing = [c.source for c in cases if c.kind != "web" and not Path(c.source).is_file()]
    if missing:
        advice = (
            "Run `make fixtures`."
            if args.manifest == MANIFEST
            else "Check each path in your case file; it is read from the project folder."
        )
        print(f"Missing files: {', '.join(missing)}. {advice}", file=sys.stderr)
        return 1
    unknown = [c.source for c in cases if c.kind == "image"]
    unknown = [source for source in unknown if Path(source).suffix.lower() not in _IMAGE_TYPES]
    if unknown:
        print(f"Unsupported image type: {', '.join(unknown)}", file=sys.stderr)
        return 1
    # Every file is checked before the first one is sent.
    refused = refused_files(cases)
    if refused:
        print(
            f"Cannot start: {'; '.join(refused)}. Nothing was sent. A case may only name a PDF "
            f"or an image inside {PROJECT_DIR}; copy yours into my_cases/.",
            file=sys.stderr,
        )
        return 1
    full = args.mode == "full"
    if full:
        unready = [c.id for c in cases if not c.expected or (c.kind == "web" and not c.evidence)]
        if unready:
            print(
                f"Cannot start full mode: {', '.join(unready)} lack an expected answer, or "
                "(web) the supporting text to look for. Choose other cases with --cases.",
                file=sys.stderr,
            )
            return 1
    problem = check_proxy(client)
    if problem:
        print(f"No proxy at {args.proxy} ({problem}). Start it with `make dev`.", file=sys.stderr)
        return 1

    if full:
        answers, judged = planned_calls(cases, levels, args.skip_judge)
        print(
            f"Full mode makes PAID calls: at most {answers + judged} "
            f"({answers} answers by {args.model} + {judged} judge calls by {args.judge_model}), "
            f"each with up to {MAX_TOKENS} output tokens. Nothing is retried."
        )
        print("Free token counts are made too. All content is sent to Anthropic.")
        if not confirmed(args):
            print("Not confirmed. Nothing was sent.")
            return 1
    else:
        print(f"Count only (free). Content is sent to Anthropic for counting. Model: {args.model}")

    started = datetime.now().astimezone()
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"benchmark-{started:%Y%m%d-%H%M%S}.json"
    report: dict = {
        "started_at": started.isoformat(timespec="seconds"),
        "mode": args.mode,
        "model": args.model,
        "proxy": args.proxy,
        "stopped_early": None,
        "results": [],
    }
    if full:
        report.update(
            judge_model=args.judge_model,
            skip_judge=args.skip_judge,
            max_tokens=MAX_TOKENS,
            planned_calls={"answers": answers, "judge": judged},
            paid_calls={"answers": 0, "judge": 0},
            # What the file says if the script is interrupted and never gets to the end.
            stopped_early=_UNFINISHED,
        )
        stopped = run_full(
            client, Storage(), cases, levels, args, report, lambda: write_report(path, report)
        )
    else:
        report["results"], stopped = run(client, Storage(), cases, levels, args.model)
    report["stopped_early"] = stopped
    write_report(path, report)

    results = report["results"]
    failed = sum(row["status"] == "failed" for row in results)
    if stopped:
        print(f"STOPPED EARLY: {stopped}", file=sys.stderr)
    print(f"{len(results)} rows, {failed} failed")
    if full:
        sent = report["paid_calls"]
        print(f"Paid calls sent: {sent['answers']} answers + {sent['judge']} judge")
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
