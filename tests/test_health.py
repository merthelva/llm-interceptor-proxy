"""Tests for the health route, unknown routes and startup settings.

JS analogy: a `health.test.ts` using Supertest.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llm_interceptor_proxy.settings import load_settings

NOT_FOUND = {
    "type": "error",
    "error": {"type": "not_found_error", "message": "Route not supported by proxy"},
}


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.1.0"}


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/nope"),
        ("GET", "/docs"),  # FastAPI adds this page unless it is switched off
        ("GET", "/openapi.json"),
        ("GET", "/v1/messages"),  # known path, wrong method
        ("POST", "/health"),
        ("GET", "/health/"),  # FastAPI would redirect this by default
        ("POST", "/v1/messages/count_tokens"),
    ],
)
def test_unsupported_route_is_404(client: TestClient, method: str, path: str) -> None:
    response = client.request(method, path, follow_redirects=False)
    assert response.status_code == 404
    assert response.json() == NOT_FOUND


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_api_key_fails_with_clear_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str | None
) -> None:
    monkeypatch.chdir(tmp_path)  # a folder with no secrets file
    if value is None:
        monkeypatch.delenv("PROXY_ANTHROPIC_KEY", raising=False)
    else:
        monkeypatch.setenv("PROXY_ANTHROPIC_KEY", value)
    with pytest.raises(RuntimeError, match="PROXY_ANTHROPIC_KEY missing in .env"):
        load_settings()


@pytest.mark.parametrize(
    "line",
    [
        "PROXY_ANTHROPIC_KEY=sk-ant-from-file",
        'PROXY_ANTHROPIC_KEY="sk-ant-from-file"',  # quotes around the value
        "proxy_anthropic_key=sk-ant-from-file",
    ],
)
def test_api_key_name_in_the_secrets_file_matches_in_any_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, line: str
) -> None:
    monkeypatch.chdir(tmp_path)  # a temporary folder, so the real file is never read
    monkeypatch.delenv("PROXY_ANTHROPIC_KEY", raising=False)
    (tmp_path / ".env").write_text(f"{line}\n")
    assert load_settings().proxy_anthropic_key.get_secret_value() == "sk-ant-from-file"


def test_api_key_is_trimmed_and_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROXY_ANTHROPIC_KEY", "  sk-ant-secret\n")
    settings = load_settings()
    assert settings.proxy_anthropic_key.get_secret_value() == "sk-ant-secret"
    assert "sk-ant-secret" not in repr(settings)
