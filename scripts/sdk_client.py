"""Proves the proxy is drop-in: the official SDK works after changing only the base URL.

JS analogy: `new Anthropic({ baseURL })` from `@anthropic-ai/sdk`.
"""

import argparse

import anthropic

DEFAULT_MODEL = "claude-haiku-5-5"  # the cheapest model, for development test calls


def main(argv: list[str] | None = None) -> None:
    # argv=None makes argparse read the terminal's arguments; tests pass their own list.
    parser = argparse.ArgumentParser(description="Say hello through the proxy with the SDK.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="default: %(default)s")
    args = parser.parse_args(argv)

    client = anthropic.Anthropic(base_url="http://127.0.0.1:8000", api_key="dummy")
    message = client.messages.create(
        model=args.model,
        max_tokens=1024,  # leaves room for thinking, which this model does by default
        messages=[{"role": "user", "content": "Say hello in one word."}],
    )
    # The first block may be a thinking block, so select by type.
    print("".join(block.text for block in message.content if block.type == "text"))


if __name__ == "__main__":
    main()
