"""Manual-test client: sends one question, with optional attachments, through the proxy.

JS analogy: a small Node CLI script that calls the app with `fetch`.
"""

import argparse
import base64
import json
import sys
from collections.abc import Iterable
from pathlib import Path

import httpx

IMAGE_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send one message through the proxy.")
    parser.add_argument("question")
    parser.add_argument("--image", action="append", default=[], type=Path, metavar="PATH")
    parser.add_argument("--pdf", action="append", default=[], type=Path, metavar="PATH")
    parser.add_argument("--level", choices=["off", "balanced", "aggressive"])
    parser.add_argument("--pdf-mode", metavar="M")
    parser.add_argument("--pdf-complex", metavar="S")
    parser.add_argument("--pdf-force-pages", metavar="PAGES", help='for example "3,7-9"')
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--count-only", action="store_true")
    parser.add_argument("--model", default="claude-haiku-5-5")
    # The limit covers thinking plus the answer, so a low one can leave no room for any text.
    parser.add_argument("--max-tokens", type=int, default=4096, help="default: %(default)s")
    parser.add_argument("--tag", metavar="TEXT")
    parser.add_argument("--proxy", default="http://127.0.0.1:8000")

    args = parser.parse_args()
    for path in [*args.image, *args.pdf]:
        if not path.is_file():
            parser.error(f"file not found: {path}")
    for path in args.image:
        if path.suffix.lower() not in IMAGE_TYPES:
            parser.error(f"unsupported image type: {path} (use {', '.join(IMAGE_TYPES)})")
    return args


def _file_block(block_type: str, path: Path, media_type: str) -> dict:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "type": block_type,
        "source": {"type": "base64", "media_type": media_type, "data": data},
    }


def build_body(args: argparse.Namespace) -> dict:
    """One user message: the attachments first, then the question."""
    content = [_file_block("image", p, IMAGE_TYPES[p.suffix.lower()]) for p in args.image]
    content += [_file_block("document", p, "application/pdf") for p in args.pdf]
    content.append({"type": "text", "text": args.question})
    body = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "messages": [{"role": "user", "content": content}],
    }
    if args.stream:
        body["stream"] = True
    return body


def build_headers(args: argparse.Namespace) -> dict[str, str]:
    """Only send the proxy headers that were asked for, so the proxy's defaults apply."""
    optional = {
        "X-Optimize-Level": args.level,
        "X-PDF-Mode": args.pdf_mode,
        "X-PDF-Complex-Strategy": args.pdf_complex,
        "X-PDF-Force-Image-Pages": args.pdf_force_pages,
        "X-Optimize-Web": "true" if args.web else None,
        "X-Proxy-Count-Only": "true" if args.count_only else None,
        "X-Proxy-Tag": args.tag,
    }
    headers = {"x-api-key": "dummy"}  # the proxy swaps in the real key
    headers.update({name: value for name, value in optional.items() if value is not None})
    return headers


def print_stream(lines: Iterable[str]) -> bool:
    """Print text as it arrives. Returns False if the stream reported an error."""
    printed_text, stop_reason, ok = False, None, True
    for line in lines:
        if not line.startswith("data:"):
            continue
        event = json.loads(line.removeprefix("data:"))
        delta = event.get("delta", {})
        if delta.get("type") == "text_delta":
            print(delta["text"], end="", flush=True)  # flush: show it now, not at the end
            printed_text = True
        elif event.get("type") == "message_delta":
            stop_reason = delta.get("stop_reason")
        elif event.get("type") == "error":
            print(f"\nStream error: {json.dumps(event['error'])}")
            ok = False
    print() if printed_text else print(f"(no text; stop_reason={stop_reason})")
    return ok


def print_message(data: dict) -> None:
    # A reply can start with a thinking block, so pick the text blocks by type.
    text = "".join(b["text"] for b in data.get("content", []) if b.get("type") == "text")
    print(text or f"(no text; stop_reason={data.get('stop_reason')})")


def main() -> int:
    args = parse_args()
    url = f"{args.proxy.rstrip('/')}/v1/messages"
    try:
        with (
            httpx.Client(timeout=600) as client,
            client.stream(
                "POST", url, json=build_body(args), headers=build_headers(args)
            ) as response,
        ):
            print(f"HTTP {response.status_code}")
            for name, value in response.headers.items():
                if name.startswith("x-proxy-"):
                    print(f"{name}: {value}")
            print()

            is_sse = response.headers.get("content-type", "").startswith("text/event-stream")
            if response.is_success and is_sse:
                return 0 if print_stream(response.iter_lines()) else 1

            response.read()
            try:
                data = response.json()
            except ValueError:
                print(response.text)
                return 1
            if response.is_success and not data.get("proxy_count_only"):
                print_message(data)
            else:
                print(json.dumps(data, indent=2))
            return 0 if response.is_success else 1
    except httpx.HTTPError as error:
        print(f"Request failed: {type(error).__name__}: {error}", file=sys.stderr)
        print(f"Is the proxy running at {args.proxy}? Start it with `make dev`.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
