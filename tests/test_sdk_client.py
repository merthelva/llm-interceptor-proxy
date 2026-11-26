"""Tests which model `scripts/sdk_client.py` asks for, using a fake SDK client (no network).

JS analogy: `vi.mock("@anthropic-ai/sdk")`.
"""

import importlib
from pathlib import Path
from types import SimpleNamespace

import anthropic
import pytest


@pytest.mark.parametrize(
    ("argv", "model"),
    [
        ([], "claude-haiku-5-5"),
        (["--model", "claude-sonnet-5-5"], "claude-sonnet-5-5"),
    ],
)
def test_model_default_and_override(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    model: str,
) -> None:
    asked: dict = {}

    def create(**request: object) -> SimpleNamespace:
        asked.update(request)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Hello")])

    def fake_client(**options: object) -> SimpleNamespace:
        return SimpleNamespace(messages=SimpleNamespace(create=create))

    monkeypatch.setattr(anthropic, "Anthropic", fake_client)
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))

    importlib.import_module("sdk_client").main(argv)

    assert asked["model"] == model
    assert capsys.readouterr().out == "Hello\n"
