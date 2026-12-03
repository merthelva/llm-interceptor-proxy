"""The debug viewer's three pages: the request list, one request, and one saved file.

Everything shown here came from a client or from a file on disk, so none of it is trusted.

JS analogy: Route Handlers for an `/admin` section that renders server-side pages.
"""

import json
import re
from pathlib import Path

from fastapi import APIRouter, Request
from jinja2 import Environment, PackageLoader
from starlette.responses import FileResponse, HTMLResponse, Response

from llm_interceptor_proxy.models import RequestRecord
from llm_interceptor_proxy.providers.anthropic import error_response
from llm_interceptor_proxy.storage import Storage, is_request_id

LIST_LIMIT = 200
PAGE_TEXT_LIMIT = 20_000  # characters of one page's Markdown shown on the detail page

# Sent with every page and file. In order: do not guess a file's type; do not let other
# sites embed it; keep no copy in the browser cache; do not tell other sites this address.
_SAFETY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
}

# HTML pages only: if escaping ever failed, the browser would still run no script. It is not
# sent with files, where it could get in the way of the browser's built-in viewers.
_PAGE_POLICY = (
    "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)

# The browser is told a file's type from this list only. Anything else is a plain download,
# so a saved file can never be opened as a web page.
_MEDIA_TYPES = {
    ".json": "application/json; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",  # a downloaded page's source, shown as text only
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
}

_ARTIFACT_LINKS = ("original_request.json", "optimized_request.json", "decisions.json")

# Half of a two-part character such as an emoji. It cannot be sent as UTF-8.
_SURROGATES = re.compile("[\ud800-\udfff]")

# autoescape=True: every {{ value }} is HTML-escaped. Plain Jinja2 leaves this off.
_templates = Environment(
    loader=PackageLoader("llm_interceptor_proxy.debug"),
    autoescape=True,
    trim_blocks=True,
    lstrip_blocks=True,
)
# So templates can ask: {% if record.request_id is request_id %}
_templates.tests["request_id"] = is_request_id

router = APIRouter()


def _page(template: str, **values: object) -> HTMLResponse:
    html = _templates.get_template(template).render(**values)
    # Cleaned once, on the finished page, so no field can be forgotten.
    return HTMLResponse(
        _SURROGATES.sub("\N{REPLACEMENT CHARACTER}", html),
        headers={**_SAFETY_HEADERS, "Content-Security-Policy": _PAGE_POLICY},
    )


def _not_found() -> Response:
    response = error_response(404, "not_found_error", "Not found")
    response.headers.update(_SAFETY_HEADERS)
    return response


def _count(value: int | None) -> str:
    return "unknown" if value is None else str(value)


def _before(record: RequestRecord) -> str:
    # An estimate is not a count, so it never appears where a count belongs.
    return "unknown" if record.tokens_before_estimated else _count(record.tokens_before)


def _pretty(value: object) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)


def _summary(record: RequestRecord) -> list[tuple[str, object]]:
    rows: list[tuple[str, object]] = [
        ("request_id", record.request_id),
        ("timestamp", record.timestamp),
        ("tag", record.tag),
        ("model", record.model),
        ("stream", record.stream),
        ("count_only", record.count_only),
        ("tokens_before", _before(record)),
    ]
    if record.tokens_before_estimated and record.tokens_before is not None:
        rows.append(("rough estimate, not a real count", record.tokens_before))
    rows += [
        ("tokens_after", _count(record.tokens_after)),
        ("tokens_before_estimated", record.tokens_before_estimated),
        ("saved_tokens", record.saved_tokens),
        ("saved_pct", record.saved_pct),
        ("actual_input_tokens", record.actual_input_tokens),
        ("cache_creation_input_tokens", record.cache_creation_input_tokens),
        ("cache_creation_5m_input_tokens", record.cache_creation_5m_input_tokens),
        ("cache_creation_1h_input_tokens", record.cache_creation_1h_input_tokens),
        ("cache_read_input_tokens", record.cache_read_input_tokens),
        ("upstream_status", record.upstream_status),
        ("stop_reason", record.stop_reason),
        ("server_tool_use", _server_tools(record.server_tool_use)),
    ]
    if record.cache_warning:
        rows.append(
            ("cache_warning", f"{record.cache_warning.level}: {record.cache_warning.message}")
        )
    else:
        rows.append(("cache_warning", None))
    advice = record.cache_advice
    rows.append(
        ("cache_advice", f"{advice.ttl} ({advice.basis}): {advice.message}" if advice else None)
    )
    if record.policy.get("count_simple"):
        rows += [
            ("tokens_simple (whole page as simple Markdown)", _count(record.tokens_simple)),
            ("tokens_simple_note", record.tokens_simple_note),
        ]
    return rows


def _server_tools(counts: dict[str, int] | None) -> str | None:
    """Such as "web_fetch_requests: 1", in a fixed order."""
    if not counts:
        return None
    return ", ".join(f"{name}: {value}" for name, value in sorted(counts.items()))


def _image_rows(storage: Storage, record: RequestRecord) -> list[dict]:
    """One row per image: the original beside the optimized one."""
    rows = []
    for decision in record.decisions:
        if decision.kind != "image":
            continue
        sides = []
        for label, folder, metrics in (
            ("original", "originals/", decision.before),
            ("optimized", "optimized/", decision.after),
        ):
            name = next((item for item in decision.artifacts if item.startswith(folder)), None)
            # The name comes from the log, so it goes through the same guard as a URL.
            if name and _artifact_path(storage, record.request_id, name) is None:
                name = None
            sides.append({"label": label, "file": name, "metrics": metrics})
        steps = decision.details.get("steps")
        rows.append(
            {
                "decision": decision,
                "sides": sides,
                "steps": ", ".join(map(str, steps)) if isinstance(steps, list) else None,
            }
        )
    return rows


def _page_text(storage: Storage, request_id: str, names: object) -> str | None:
    """The start of a page's saved Markdown, or None if there is nothing safe to read."""
    for name in names if isinstance(names, list) else []:
        if not (isinstance(name, str) and name.endswith(".md")):
            continue
        # The name comes from the log, so it goes through the same guard as a URL.
        target = _artifact_path(storage, request_id, name)
        if target is None:
            continue
        try:
            with target.open(encoding="utf-8", errors="replace") as file:
                text = file.read(PAGE_TEXT_LIMIT + 1)  # never more than this into memory
        except OSError:
            continue
        if len(text) > PAGE_TEXT_LIMIT:
            return text[:PAGE_TEXT_LIMIT] + "\n[... shortened by the viewer]"
        return text
    return None


def _page_images(storage: Storage, request_id: str, names: object) -> list[str]:
    """The page picture or figure crops saved for one page, if they are safe to show."""
    return [
        name
        for name in (names if isinstance(names, list) else [])
        if isinstance(name, str)
        and name.startswith("optimized/")
        and name.endswith((".jpg", ".png"))
        # The name comes from the log, so it goes through the same guard as a URL.
        and _artifact_path(storage, request_id, name) is not None
    ]


def _pdf_rows(storage: Storage, record: RequestRecord) -> list[dict]:
    """One entry per PDF, each with one row per analyzed page."""
    documents = []
    for decision in record.decisions:
        if decision.kind != "pdf":
            continue
        # `details` is read back from the log, which could have been edited: check shapes.
        entries = decision.details.get("pages")
        pages = []
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            features = entry.get("features")
            removed = entry.get("removed_lines")
            pages.append(
                {
                    "page": entry.get("page"),
                    "class": entry.get("class"),
                    "output": entry.get("output"),
                    "reason": entry.get("reason"),
                    "features": features if isinstance(features, dict) else {},
                    "removed": removed if isinstance(removed, list) else [],
                    "markdown": _page_text(storage, record.request_id, entry.get("artifacts")),
                    "images": _page_images(storage, record.request_id, entry.get("artifacts")),
                }
            )
        ignored = decision.details.get("ignored_forced_pages")
        estimate = decision.details.get("estimate")
        documents.append(
            {
                "decision": decision,
                "mode": decision.details.get("mode"),
                "estimate": estimate if isinstance(estimate, dict) else None,
                "pages": pages,
                "ignored": ", ".join(map(str, ignored)) if isinstance(ignored, list) else "",
            }
        )
    return documents


def _web_rows(storage: Storage, record: RequestRecord) -> list[dict]:
    """One entry per fetched link. Titles, addresses and text all come from other people."""
    rows = []
    for decision in record.decisions:
        if decision.kind != "web":
            continue
        details = decision.details  # read back from the log, so shapes are checked
        listed = details.get("images")
        listed = listed if isinstance(listed, list) else []
        files = [item.get("file") for item in listed if isinstance(item, dict)]
        skipped = details.get("skipped_images")
        rows.append(
            {
                "decision": decision,
                "details": details,
                "naive": details.get("naive_markdown_est_tokens"),
                "markdown": _page_text(storage, record.request_id, decision.artifacts),
                "images": _page_images(storage, record.request_id, files),
                "skipped": [item for item in skipped if isinstance(item, dict)]
                if isinstance(skipped, list)
                else [],
            }
        )
    return rows


def _artifact_path(storage: Storage, request_id: str, path: str) -> Path | None:
    """The saved file to serve, or None if it is missing or must not be served."""
    # The id comes from the URL too. Without this check, an id of ".." would move the
    # allowed folder itself up to the project root, and the check below would still pass.
    if not is_request_id(request_id):
        return None
    try:
        folder = (storage.debug_dir / request_id).resolve()
        # resolve() works out every ".." and symlink, giving the file's real location.
        target = (folder / path).resolve()
        if target.is_relative_to(folder) and target.is_file():
            return target
    except (OSError, ValueError, RuntimeError):  # null byte, too long a name, link loop
        pass
    return None


# Plain `def`, not `async def`: FastAPI then runs these in a separate thread, so reading a
# long log does not pause a response that is being streamed at the same time.
@router.get("/_debug")
def index(request: Request) -> Response:
    records, unreadable = request.app.state.storage.latest_records(LIST_LIMIT)
    rows = [
        {"record": record, "level": record.policy.get("level"), "before": _before(record)}
        for record in records
    ]
    return _page("index.html", rows=rows, unreadable=unreadable, limit=LIST_LIMIT, count=_count)


@router.get("/_debug/files/{request_id}/{path:path}")
def artifact(request: Request, request_id: str, path: str) -> Response:
    target = _artifact_path(request.app.state.storage, request_id, path)
    if target is None:
        return _not_found()
    media_type = _MEDIA_TYPES.get(target.suffix.lower(), "application/octet-stream")
    return FileResponse(target, media_type=media_type, headers=_SAFETY_HEADERS)


@router.get("/_debug/{request_id}")
def detail(request: Request, request_id: str) -> Response:
    storage: Storage = request.app.state.storage
    record = storage.find_record(request_id) if is_request_id(request_id) else None
    if record is None:
        return _not_found()
    # Debug files may be switched off, or may have failed to write, so check each one.
    links = [
        (name, _artifact_path(storage, request_id, name) is not None) for name in _ARTIFACT_LINKS
    ]
    return _page(
        "detail.html",
        record=record,
        summary=_summary(record),
        policy=_pretty(record.policy),
        timings=_pretty(record.timings_ms),
        links=links,
        images=_image_rows(storage, record),
        pdfs=_pdf_rows(storage, record),
        web=_web_rows(storage, record),
    )
