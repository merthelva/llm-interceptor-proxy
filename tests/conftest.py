"""Shared test setup: a dummy API key and an in-process test client.

JS analogy: a Vitest `setupFiles` module.
"""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from llm_interceptor_proxy.main import app

TEST_KEY = "sk-ant-test-key"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    # Environment variables win over the secrets file, so tests never use the real key.
    monkeypatch.setenv("ANTHROPIC_API_KEY", TEST_KEY)
    # `with` runs the app's startup and shutdown code.
    # The default base URL uses the host "testserver", which is not a local host name.
    with TestClient(app, base_url="http://127.0.0.1:8000") as test_client:
        yield test_client
