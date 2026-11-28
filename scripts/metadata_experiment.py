"""Tests whether PDF metadata costs input tokens (decision D6).

Builds three versions of one PDF, asks Anthropic's free counting endpoint about each, and
compares the numbers. It talks to Anthropic directly, not through the proxy, and never sends a
paid request. Each of the three files is uploaded, so use only files that are not sensitive.

JS analogy: a one-off Node script that A/B tests three payloads against the same API route.
"""

import argparse
import asyncio
import base64
import io
import sys
from pathlib import Path

import httpx
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject

from llm_interceptor_proxy.policy import load_config
from llm_interceptor_proxy.providers.anthropic import AnthropicAdapter
from llm_interceptor_proxy.settings import load_settings

OUTPUT_DIR = Path("reports/metadata")
QUESTION = "Summarize."
# The bloated file must cost more than this many extra tokens to count as "tokenized".
TOKENIZED_ABOVE = 50
SUBJECT_CHARS = 200_000
KEYWORDS_CHARS = 50_000
# Metadata that can hang off a single page, and so comes along when the page is copied.
_PAGE_METADATA_KEYS = ("/Metadata", "/PieceInfo")


class PdfProblem(Exception):
    """The input cannot be used. The message is safe to show."""


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count the input tokens of one PDF: original, stripped and bloated (free)."
    )
    parser.add_argument("path", type=Path, metavar="PATH", help="a PDF that is not sensitive")
    parser.add_argument("--model", default="claude-haiku-5-5", help="default: %(default)s")
    args = parser.parse_args(argv)
    if not args.path.is_file():
        parser.error(f"file not found: {args.path}")
    return args


def _lorem(length: int) -> str:
    return ("lorem " * (length // 6 + 1))[:length]


def _to_bytes(writer: PdfWriter) -> bytes:
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _strip(original: bytes) -> bytes:
    """Copy only the pages into an empty document, leaving document-level metadata behind."""
    writer = PdfWriter()
    for page in PdfReader(io.BytesIO(original)).pages:
        writer.add_page(page)
    # A new document has no XML metadata of its own, so this is a safeguard the spec asks for.
    # It only matters if the copy above is ever changed to bring the whole document along.
    if "/Metadata" in writer.root_object:
        del writer.root_object[NameObject("/Metadata")]
    # pypdf adds an info list by itself ("Producer: pypdf"). None removes the whole list.
    writer.metadata = None
    return _to_bytes(writer)


def _bloat(original: bytes) -> bytes:
    """Copy the whole document, then make three of its info fields huge."""
    # clone_from keeps everything. Copying page by page would drop the original's metadata.
    writer = PdfWriter(clone_from=io.BytesIO(original))
    writer.add_metadata(
        {
            "/Title": "Bloat test",
            "/Subject": _lorem(SUBJECT_CHARS),
            "/Keywords": _lorem(KEYWORDS_CHARS),
        }
    )
    return _to_bytes(writer)


def build_variants(original: bytes) -> dict[str, bytes]:
    """The three files to compare, in the order they are counted and shown."""
    try:
        if PdfReader(io.BytesIO(original)).is_encrypted:
            raise PdfProblem("it is encrypted (password or permission protected)")
        return {
            "original.pdf": original,
            "stripped.pdf": _strip(original),
            "bloated.pdf": _bloat(original),
        }
    except PdfProblem:
        raise
    except Exception as error:  # pypdf raises many types; any of them means "unusable file"
        raise PdfProblem(f"pypdf could not process it ({type(error).__name__})") from None


def page_leftovers(pdf: bytes) -> dict[str, list[int]]:
    """Which pages (counted from 1) still carry metadata of their own."""
    found: dict[str, list[int]] = {}
    for number, page in enumerate(PdfReader(io.BytesIO(pdf)).pages, start=1):
        for key in _PAGE_METADATA_KEYS:
            if key in page:
                found.setdefault(key, []).append(number)
    return found


def describe_leftovers(found: dict[str, list[int]]) -> str:
    limit = "Only pages are checked, not pictures or other objects nested inside them."
    if not found:
        return f"Page check: stripped.pdf has no page-level /Metadata or /PieceInfo. {limit}"
    details = "; ".join(
        f"{key} on page(s) {', '.join(map(str, pages))}" for key, pages in found.items()
    )
    return f"WARNING: stripped.pdf still has page-level metadata: {details}. {limit}"


def count_body(model: str, pdf: bytes) -> dict:
    data = base64.b64encode(pdf).decode("ascii")
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": data,
                        },
                    },
                    {"type": "text", "text": QUESTION},
                ],
            }
        ],
    }


async def count_variants(variants: dict[str, bytes], model: str, api_key: str) -> dict[str, int]:
    """Input tokens for each file. Raises RuntimeError at the first count that fails."""
    general = load_config().general
    timeout = httpx.Timeout(connect=10, read=600, write=60, pool=10)
    async with httpx.AsyncClient(timeout=timeout) as client:
        adapter = AnthropicAdapter(
            client,
            api_key=api_key,
            base_url=general.upstream_base_url,
            default_version=general.default_anthropic_version,
        )
        counts: dict[str, int] = {}
        # One at a time: after a failure there is no verdict, so nothing more is uploaded.
        for name, pdf in variants.items():
            result = await adapter.count_tokens(count_body(model, pdf), headers={})
            if result.tokens is None:
                raise RuntimeError(f"counting {name} failed: {result.error}")
            counts[name] = result.tokens
        return counts


def format_table(variants: dict[str, bytes], counts: dict[str, int]) -> str:
    rows = [f"{'file':<14}{'bytes':>12}{'input_tokens':>15}{'delta vs original':>20}"]
    for name, pdf in variants.items():
        delta = counts[name] - counts["original.pdf"]
        shown = f"{delta:+,}" if delta else "0"
        rows.append(f"{name:<14}{len(pdf):>12,}{counts[name]:>15,}{shown:>20}")
    return "\n".join(rows)


def verdict(counts: dict[str, int]) -> str:
    if counts["bloated.pdf"] - counts["original.pdf"] > TOKENIZED_ABOVE:
        return "Metadata IS tokenized"
    return "Metadata is NOT tokenized (only adds bytes)"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Everything local happens first, so a bad file stops before the key is loaded.
    try:
        variants = build_variants(args.path.read_bytes())
    except PdfProblem as problem:
        print(f"Cannot use {args.path}: {problem}. Nothing was sent.", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, pdf in variants.items():
        (OUTPUT_DIR / name).write_bytes(pdf)
    print(f"Files written to {OUTPUT_DIR}/")
    print(describe_leftovers(page_leftovers(variants["stripped.pdf"])))

    try:
        key = load_settings().proxy_anthropic_key.get_secret_value()
        print(f"Counting tokens with {args.model} (free; uploads all three files)...", flush=True)
        counts = asyncio.run(count_variants(variants, args.model, key))
    except RuntimeError as error:
        print(f"No verdict: {error}", file=sys.stderr)
        return 1

    print()
    print(format_table(variants, counts))
    print()
    print(f"Verdict: {verdict(counts)}")
    print(
        f"Scope: only the /Info fields Title, Subject and Keywords were enlarged, in one file "
        f"({args.path.name}), counted with {args.model}. XMP (XML) metadata was not tested."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
