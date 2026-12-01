"""Start to finish: a real proxy server, a real PDF and a stand-in for the Anthropic API.

The proxy runs as its own process and is reached over the network, as in normal use. HTTP 200
alone proves nothing here: when PDF processing fails, the proxy still forwards the original. So
the main checks are on what the stand-in received. The real API is never contacted.

JS analogy: a Playwright test with a `webServer`, plus a mock server for the third-party API.
"""

import base64
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "fixtures" / "generated" / "text_only.pdf"
DUMMY_KEY = "sk-ant-smoke-dummy"
REAL_UPSTREAM = 'upstream_base_url = "https://api.anthropic.com"'
QUESTION = "What is the project codename?"
REPLY = {
    "id": "msg_smoke",
    "type": "message",
    "role": "assistant",
    "content": [{"type": "text", "text": "stand-in reply"}],
    "usage": {"input_tokens": 1},
}
# Generous, so that a slow computer does not fail the test.
STARTUP_LIMIT_S = 60
REQUEST_LIMIT_S = 180


@dataclass
class Received:
    path: str
    api_key: str | None
    body: dict


@dataclass
class StandIn:
    url: str
    received: list[Received] = field(default_factory=list)

    def bodies(self, path: str) -> list[dict]:
        return [item.body for item in self.received if item.path == path]


@pytest.fixture
def stand_in() -> Iterator[StandIn]:
    """A local server that answers the two Anthropic routes and keeps what it was sent."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers["content-length"]))
            api.received.append(Received(self.path, self.headers["x-api-key"], json.loads(raw)))
            if self.path == "/v1/messages/count_tokens":
                self._answer(200, {"input_tokens": len(raw) // 4})  # made up, not real tokens
            elif self.path == "/v1/messages":
                self._answer(200, REPLY)
            else:
                self._answer(404, {"type": "error"})

        def _answer(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass  # keeps the test output clean

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)  # port 0: any free port
    api = StandIn(f"http://127.0.0.1:{server.server_port}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield api
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _proxy_environment() -> dict[str, str]:
    env = {name: value for name, value in os.environ.items() if "_proxy" not in name.lower()}
    # An environment variable wins over the secrets file, so no real key can be read.
    env["PROXY_ANTHROPIC_KEY"] = DUMMY_KEY
    # A safety net: anything that is not local goes to a dead address. If the settings below
    # were ever ignored, the request would fail instead of reaching the real API.
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    return env


def _wait_until_healthy(client: httpx.Client, process: subprocess.Popen) -> httpx.Response:
    deadline = time.monotonic() + STARTUP_LIMIT_S
    while time.monotonic() < deadline:
        assert process.poll() is None, f"the proxy stopped with exit code {process.returncode}"
        try:
            return client.get("/health")
        except httpx.TransportError:  # not listening yet
            time.sleep(0.2)
    pytest.fail(f"the proxy did not answer /health within {STARTUP_LIMIT_S} s")


@pytest.fixture
def proxy(stand_in: StandIn, tmp_path: Path) -> Iterator[httpx.Client]:
    """The real server, started in an empty folder with the shipped settings file, in which
    only the upstream address is changed. Its logs and debug files stay in that folder."""
    settings = (ROOT / "optimizer.toml").read_text(encoding="utf-8")
    assert REAL_UPSTREAM in settings, "optimizer.toml changed: update REAL_UPSTREAM"
    settings = settings.replace(REAL_UPSTREAM, f'upstream_base_url = "{stand_in.url}"')
    (tmp_path / "optimizer.toml").write_text(settings, encoding="utf-8")

    port = _free_port()
    output = tmp_path / "server.log"
    command = [sys.executable, "-m", "uvicorn", "llm_interceptor_proxy.main:app"]
    command += ["--host", "127.0.0.1", "--port", str(port)]
    # A file, not a pipe: a full pipe that nobody reads would freeze the server.
    with output.open("wb") as log:
        process = subprocess.Popen(
            command, cwd=tmp_path, env=_proxy_environment(), stdout=log, stderr=subprocess.STDOUT
        )
        try:
            # trust_env=False: a system proxy must not get between the test and the server.
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", timeout=REQUEST_LIMIT_S, trust_env=False
            ) as client:
                health = _wait_until_healthy(client, process)
                assert health.status_code == 200
                assert health.json()["status"] == "ok"
                yield client
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            # pytest shows this only when the test fails.
            print(output.read_text(encoding="utf-8", errors="replace"))


def test_a_pdf_is_optimized_before_it_is_forwarded(
    proxy: httpx.Client, stand_in: StandIn, tmp_path: Path
) -> None:
    assert PDF.is_file(), "sample files are missing: run `make fixtures`"
    document = {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": base64.b64encode(PDF.read_bytes()).decode("ascii"),
        },
    }
    content = [document, {"type": "text", "text": QUESTION}]
    request = {
        "model": "claude-haiku-5-5",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": content}],
    }

    response = proxy.post("/v1/messages", json=request)

    assert response.status_code == 200, response.text
    assert response.json() == REPLY

    # What the proxy says it did. Checked first, because its reason explains a failure.
    (line,) = (tmp_path / "logs" / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(line)
    (decision,) = record["decisions"]
    assert decision["action"] == "optimized", decision["reason"]
    assert record["errors"] == []

    # What really left the proxy.
    (forwarded,) = stand_in.bodies("/v1/messages")
    blocks = forwarded["messages"][0]["content"]
    assert [block["type"] for block in blocks if block["type"] != "text"] == []
    text = "\n".join(block["text"] for block in blocks)
    assert "--- Page 12 ---" in text
    assert "BLUE HERON" in text  # a fact from page 7 is still there
    assert "ACME Corp - Internal Report" not in text  # the repeated header was removed
    assert blocks[-1]["text"].endswith(QUESTION)

    # Both counts reached the stand-in: the request as sent, and as changed.
    counted = stand_in.bodies("/v1/messages/count_tokens")
    assert len(counted) == 2
    assert request["messages"] in [body["messages"] for body in counted]
    assert forwarded["messages"] in [body["messages"] for body in counted]
    assert {item.api_key for item in stand_in.received} == {DUMMY_KEY}
