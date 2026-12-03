"""Keeps what the web step added to a user message, so a later turn can add it again.

A client sends the whole conversation every time, but the proxy only adds pages to the copy
it forwards. On the next turn the earlier message arrives without its page. Kept here, the
same blocks go back into that message, byte for byte, so the model sees the conversation it
saw before, and a prompt cache over it can still be read.

An entry is found by the message's own content, as the client sent it, and the settings that
shaped the page. It lasts `keep_s` seconds after its last use. Entries are JSON files, so they
survive a restart. Expired files are removed when a new entry is written.

JS analogy: a tiny file-backed cache keyed by a content hash.
"""

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_now = time.time  # replaced in tests


@dataclass
class SavedPages:
    """The blocks added to one message, for each copy of the request that got them."""

    urls: list[str]
    working: list[dict[str, Any]]  # what was forwarded
    baseline: list[dict[str, Any]]  # what "Before" was measured on
    simple: list[dict[str, Any]] | None = None  # the whole-page Markdown copy, if one was made


def memory_key(content: object, settings: dict[str, Any]) -> str:
    text = json.dumps(
        {"content": content, "settings": settings}, sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PageMemory:
    def __init__(self, folder: Path, keep_s: float) -> None:
        self._folder = folder
        self._keep_s = keep_s

    @property
    def enabled(self) -> bool:
        return self._keep_s > 0

    def _path(self, key: str) -> Path:
        return self._folder / f"{key}.json"

    def get(self, key: str) -> SavedPages | None:
        """The saved blocks, or None. A use starts the entry's time again."""
        if not self.enabled:
            return None
        path = self._path(key)
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        now = _now()
        if not isinstance(entry, dict) or now - entry.get("used_at", 0) > self._keep_s:
            path.unlink(missing_ok=True)
            return None
        entry["used_at"] = now
        self._write(path, entry)
        return SavedPages(**entry["pages"])

    def put(self, key: str, pages: SavedPages) -> None:
        if not self.enabled:
            return
        self._folder.mkdir(parents=True, exist_ok=True)
        self._remove_expired()
        self._write(self._path(key), {"used_at": _now(), "pages": asdict(pages)})

    def _remove_expired(self) -> None:
        now = _now()
        for path in self._folder.glob("*.json"):
            try:
                used = json.loads(path.read_text(encoding="utf-8")).get("used_at", 0)
            except (OSError, ValueError, AttributeError):
                used = 0
            if now - used > self._keep_s:
                path.unlink(missing_ok=True)

    @staticmethod
    def _write(path: Path, entry: dict) -> None:
        # Written whole, then renamed, so a reader never sees half a file.
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)
