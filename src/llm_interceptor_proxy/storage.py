"""Request ids, the JSON Lines log and the per-request debug files.

JS analogy: a small server-only module that wraps `fs.writeFile` and `fs.appendFile`.
"""

import base64
import json
import secrets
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


def new_request_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def _attachment_id(path: KeyPath) -> str | None:
    """Name a base64 source by position: m0.b1, or m0.b1.t0 inside a tool result."""
    match path:
        case ("messages", int(msg), "content", int(block), "source"):
            return f"m{msg}.b{block}"
        case ("messages", int(msg), "content", int(block), "content", int(inner), "source"):
            return f"m{msg}.b{block}.t{inner}"
    return None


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
        self._debug_dir = root / "debug"

    def append_record(self, record: RequestRecord) -> None:
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.model_dump(), ensure_ascii=False)
        with self._log_file.open("a", encoding="utf-8", errors="backslashreplace") as file:
            file.write(line + "\n")

    def write_artifacts(
        self, request_id: str, original: dict, optimized: dict, decisions: list[dict]
    ) -> None:
        """Save both request bodies, with every base64 attachment moved out into a file."""
        folder = self._debug_dir / request_id
        folder.mkdir(parents=True, exist_ok=True)
        # What was saved at each position, so both bodies can point at the same file. The
        # position is the key because one request can hold the same attachment twice.
        saved: dict[KeyPath, tuple[str, str]] = {}
        unusual = 0

        def save(data: str, source: dict, path: KeyPath) -> str:
            nonlocal unusual
            content = _decode(data)
            if content is None:
                return f"<base64 invalid, {len(data)} characters, not saved>"
            name = _attachment_id(path)
            if name is None:
                unusual += 1
                name = f"other-{unusual}"
            extension = _EXTENSIONS.get(str(source.get("media_type")), "bin")
            relative = f"originals/{name}.{extension}"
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
                earlier = saved.get(path)
                if save_files:
                    copy["data"] = save(data, value, path)
                    saved[path] = (data, copy["data"])
                elif earlier and earlier[0] == data:  # unchanged by the optimizers
                    copy["data"] = earlier[1]
                else:
                    content = _decode(data)
                    size = f"{len(content)} bytes" if content is not None else "invalid"
                    copy["data"] = f"<base64 {size}>"
            return copy

        _write_json(folder / "original_request.json", redact(original, (), True))
        _write_json(folder / "optimized_request.json", redact(optimized, (), False))
        _write_json(folder / "decisions.json", decisions)
