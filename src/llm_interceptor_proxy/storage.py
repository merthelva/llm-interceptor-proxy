"""Request ids, the JSON Lines log (writing and reading) and the per-request debug files.

JS analogy: a small server-only module that wraps `fs.writeFile` and `fs.appendFile`.
"""

import base64
import json
import re
import secrets
from collections import deque
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_interceptor_proxy.models import RequestRecord

# File extensions come only from this table. Text sent by a client never becomes part of a
# file name, so it cannot point a write outside the request's folder.
_EXTENSIONS = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/gif": "gif",
    "image/webp": "webp",
    "application/pdf": "pdf",
}

KeyPath = tuple[str | int, ...]

# The exact shape new_request_id() makes: date, time, 6 hex characters.
_REQUEST_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}")


def new_request_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def is_request_id(text: str) -> bool:
    return _REQUEST_ID.fullmatch(text) is not None


def _attachment_id(path: KeyPath) -> str | None:
    """Name a base64 source by position: m0.b1, or m0.b1.t0 inside a tool result."""
    match path:
        case ("messages", int(msg), "content", int(block), "source"):
            return f"m{msg}.b{block}"
        case ("messages", int(msg), "content", int(block), "content", int(inner), "source"):
            return f"m{msg}.b{block}.t{inner}"
    return None


def _extension(media_type: object) -> str:
    return _EXTENSIONS.get(str(media_type), "bin")


def original_artifact(attachment_id: str, media_type: object) -> str:
    """Where an attachment's original is saved, inside the request's debug folder."""
    return f"originals/{attachment_id}.{_extension(media_type)}"


def optimized_artifact(attachment_id: str, media_type: str) -> str:
    return f"optimized/{attachment_id}/image.{_extension(media_type)}"


def page_artifact(attachment_id: str, page: int) -> str:
    return f"optimized/{attachment_id}/page-{page:03}.md"


def pdf_image_artifact(attachment_id: str, filename: str) -> str:
    """`filename` is made by the PDF optimizer from page and figure numbers only."""
    return f"optimized/{attachment_id}/{filename}"


def web_source_artifact(web_id: str) -> str:
    """A downloaded page, saved as plain text so that it can never open as a web page."""
    return f"originals/{web_id}-source.txt"


def web_markdown_artifact(web_id: str) -> str:
    return f"optimized/{web_id}/page.md"


def web_image_artifact(web_id: str, number: int, media_type: str) -> str:
    return f"optimized/{web_id}/image-{number}.{_extension(media_type)}"


def _decode(data: str) -> bytes | None:
    try:
        return base64.b64decode(data, validate=True)
    except ValueError:
        return None


def _is_base64_source(value: dict) -> bool:
    return value.get("type") == "base64" and isinstance(value.get("data"), str)


def _write_json(path: Path, value: Any) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False)
    # backslashreplace: half an emoji (valid in JSON) becomes \udXXX instead of failing.
    path.write_text(text, encoding="utf-8", errors="backslashreplace")


class Storage:
    def __init__(self, root: Path = Path(".")) -> None:
        self._log_file = root / "logs" / "requests.jsonl"
        self.debug_dir = root / "debug"

    def append_record(self, record: RequestRecord) -> None:
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.model_dump(), ensure_ascii=False)
        with self._log_file.open("a", encoding="utf-8", errors="backslashreplace") as file:
            file.write(line + "\n")

    def _read_log(self) -> Iterator[RequestRecord | None]:
        """Yield the records oldest first, and None for each line that is not a record."""
        try:
            file = self._log_file.open(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return
        with file:
            # Not str.splitlines(): it also splits on characters such as U+2028, which
            # can appear unescaped inside a tag or model name.
            for line in file:
                if not line.strip():
                    continue
                try:
                    yield RequestRecord.model_validate(json.loads(line))
                except (ValueError, RecursionError):  # half-written or hand-edited
                    yield None

    def latest_records(self, limit: int) -> tuple[list[RequestRecord], int]:
        """The last `limit` records written, newest first, and how many lines were unreadable."""
        latest: deque[RequestRecord] = deque(maxlen=limit)
        unreadable = 0
        for record in self._read_log():
            if record is None:
                unreadable += 1
            else:
                latest.append(record)
        return list(reversed(latest)), unreadable

    def find_record(self, request_id: str) -> RequestRecord | None:
        found = None
        for record in self._read_log():
            if record is not None and record.request_id == request_id:
                found = record
        return found

    def write_artifacts(
        self,
        request_id: str,
        original: dict,
        optimized: dict,
        decisions: list[dict],
        images: dict[str, bytes] | None = None,
        texts: dict[str, str] | None = None,
    ) -> None:
        """Save both request bodies, with every base64 attachment moved out into a file.

        `images` and `texts` hold what the optimizers made: a file path inside the debug
        folder (from the `*_artifact` functions) -> its content.
        """
        images = images or {}
        folder = self.debug_dir / request_id
        folder.mkdir(parents=True, exist_ok=True)
        # Which file holds which content, so the optimized body can point at it. The key is
        # the content, not the position: a PDF turned into several blocks moves everything
        # after it. Lists, because one request can hold the same attachment twice.
        saved: dict[str, list[str]] = {}  # base64 text -> notes, in the order saved
        made: dict[bytes, list[str]] = {}  # new image bytes -> file paths
        for relative, content in images.items():
            made.setdefault(content, []).append(relative)
        unusual = 0

        def next_of(names: list[str]) -> str:
            return names.pop(0) if len(names) > 1 else names[0]

        def save(data: str, source: dict, path: KeyPath) -> str:
            nonlocal unusual
            content = _decode(data)
            if content is None:
                return f"<base64 invalid, {len(data)} characters, not saved>"
            name = _attachment_id(path)
            if name is None:
                unusual += 1
                name = f"other-{unusual}"
            relative = original_artifact(name, source.get("media_type"))
            (folder / "originals").mkdir(exist_ok=True)
            (folder / relative).write_bytes(content)
            return f"<base64 {len(content)} bytes → {relative}>"

        def redact(value: Any, path: KeyPath, save_files: bool) -> Any:
            """Return a copy of `value`. The real request body is never changed."""
            if isinstance(value, list):
                return [redact(item, (*path, i), save_files) for i, item in enumerate(value)]
            if not isinstance(value, dict):
                return value
            copy = {k: redact(v, (*path, k), save_files) for k, v in value.items()}
            if _is_base64_source(value):
                data = value["data"]
                if save_files:
                    copy["data"] = save(data, value, path)
                    saved.setdefault(data, []).append(copy["data"])
                elif data in saved:  # unchanged by the optimizers
                    copy["data"] = next_of(saved[data])
                else:
                    content = _decode(data)
                    size = f"{len(content)} bytes" if content is not None else "invalid"
                    if content is not None and content in made:
                        size += f" → {next_of(made[content])}"
                    copy["data"] = f"<base64 {size}>"
            return copy

        for relative, content in images.items():
            target = folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        for relative, text in (texts or {}).items():
            target = folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", errors="backslashreplace")
        _write_json(folder / "original_request.json", redact(original, (), True))
        _write_json(folder / "optimized_request.json", redact(optimized, (), False))
        _write_json(folder / "decisions.json", decisions)
