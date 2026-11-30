"""Shared test setup: a dummy API key and an in-process test client.

JS analogy: a Vitest `setupFiles` module.
"""

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llm_interceptor_proxy.job_process import JobRunner
from llm_interceptor_proxy.main import app

TEST_KEY = "sk-ant-test-key"


@pytest.fixture
def in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run PDF and web page jobs inside this process, so that fakes and spies reach the code.

    A function swapped in by a test does not exist in a separate process. Without this, a
    test that checks something never happens would pass even when it does happen.
    `tests/test_job_process.py` covers the real separate process.
    """

    async def run(self, budget, function, *args):
        return await asyncio.to_thread(function, *args)

    monkeypatch.setattr(JobRunner, "run", run)


@pytest.fixture
def row_check_off(client: TestClient) -> None:
    """For tests of something else that need `mixed.pdf` or `two_column.pdf` to go through.

    With the row-order check on, both are kept as they are. `tests/test_row_order.py` tests
    that. Only the PDF settings differ from the ones the test app starts with.
    """
    state = client.app.state  # type: ignore[attr-defined]
    rules = state.config.pdf.model_copy(update={"row_order_check": False})
    state.config = state.config.model_copy(update={"pdf": rules})


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[TestClient]:
    # Run in an empty folder, so logs and debug files never land in the project. There is no
    # optimizer.toml there, so the app uses its built-in defaults.
    monkeypatch.chdir(tmp_path)
    # Environment variables win over the secrets file, so tests never use the real key.
    monkeypatch.setenv("PROXY_ANTHROPIC_KEY", TEST_KEY)
    # `with` runs the app's startup and shutdown code.
    # The default base URL uses the host "testserver", which is not a local host name.
    with TestClient(app, base_url="http://127.0.0.1:8000") as test_client:
        yield test_client
