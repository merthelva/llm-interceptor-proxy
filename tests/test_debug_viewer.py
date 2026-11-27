"""Tests for the debug viewer. All data is fake.

JS analogy: Supertest-style requests against the `/admin` pages.
"""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_pipeline import COUNT_ONLY, ENCODED, PIXELS, failed, fake  # noqa: F401
from test_proxy_passthrough import BODY

from llm_interceptor_proxy.models import AttachmentDecision, Metrics, RequestRecord
from llm_interceptor_proxy.policy import AppConfig, GeneralConfig
from llm_interceptor_proxy.storage import Storage

SECRET = "FAKE-SECRET-OUTSIDE"
SCRIPT = "<script>alert(1)</script>"
FAKE_ID = "20260101-000000-abcdef"


def send(client: TestClient, body: dict = BODY, **headers: str) -> str:
    response = client.post("/v1/messages", json=body, headers={**COUNT_ONLY, **headers})
    assert response.status_code == 200
    return response.json()["request_id"]


def record(**changes: object) -> RequestRecord:
    values: dict = {
        "request_id": FAKE_ID,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "tag": None,
        "model": "fake-model",
        "stream": False,
        "count_only": True,
        "policy": {"level": "balanced"},
        "tokens_before": 100,
        "tokens_after": 80,
        "tokens_before_estimated": False,
        "saved_tokens": 20,
        "saved_pct": 20.0,
        "actual_input_tokens": None,
        "upstream_status": None,
        "timings_ms": {},
        "decisions": [],
        "errors": [],
    }
    return RequestRecord.model_validate({**values, **changes})


def cells(html: str, label: str) -> str:
    """The value next to a label in the summary table."""
    found = re.search(rf"<th>{re.escape(label)}</th><td>(.*?)</td>", html)
    assert found, label
    return found[1]


# --- list and detail pages -------------------------------------------------------------


def test_empty_list_page(client: TestClient) -> None:
    response = client.get("/_debug")
    assert response.status_code == 200
    assert "No requests logged yet." in response.text


@pytest.mark.usefixtures("fake")
def test_list_is_newest_first_and_links_to_details(client: TestClient) -> None:
    first = send(client, BODY, **{"X-Proxy-Tag": "tag-a"})
    second = send(client, BODY, **{"X-Proxy-Tag": "tag-b"})
    html = client.get("/_debug").text
    assert html.index(second) < html.index(first)
    assert f'href="/_debug/{first}"' in html
    for value in ("tag-a", "tag-b", "balanced", "100", "0.0"):
        assert value in html


def test_list_shows_at_most_200_records(client: TestClient, tmp_path: Path) -> None:
    storage = Storage(tmp_path)
    for number in range(201):
        storage.append_record(record(tag=f"number-{number}."))
    html = client.get("/_debug").text
    assert "number-200." in html and "number-1." in html
    assert "number-0." not in html


@pytest.mark.usefixtures("fake")
def test_detail_page(client: TestClient) -> None:
    request_id = send(client)
    response = client.get(f"/_debug/{request_id}")
    assert response.status_code == 200
    assert cells(response.text, "tokens_before") == "100"
    assert cells(response.text, "saved_tokens") == "0"
    for heading in ("Attachments", "Images", "PDF pages", "Web"):
        assert f"<h2>{heading}</h2>\n<p>none</p>" in response.text
    for name in ("original_request.json", "optimized_request.json", "decisions.json"):
        assert f'href="/_debug/files/{request_id}/{name}"' in response.text
        assert client.get(f"/_debug/files/{request_id}/{name}").status_code == 200


def test_attachment_decisions_are_listed(client: TestClient, tmp_path: Path) -> None:
    decision = AttachmentDecision(
        id="m0.b0",
        kind="image",
        action="passthrough",
        reason="no gain",
        before=Metrics(width=640),
        after=Metrics(),
    )
    Storage(tmp_path).append_record(record(decisions=[decision]))
    html = client.get(f"/_debug/{FAKE_ID}").text
    assert "m0.b0" in html and "no gain" in html and "width: 640" in html


@pytest.mark.parametrize("request_id", ["20260101-000000-000000", "nope", "%2e%2e"])
def test_unknown_request_is_404(client: TestClient, request_id: str) -> None:
    assert client.get(f"/_debug/{request_id}").status_code == 404


# --- estimates and missing values ------------------------------------------------------


def test_estimate_never_looks_like_a_count(client: TestClient, fake) -> None:  # noqa: F811
    fake["count"].mock(return_value=failed(400, "count broke"))
    request_id = send(client, {**BODY, "messages": [{"role": "user", "content": "x" * 4000}]})
    log = json.loads((Path("logs") / "requests.jsonl").read_text())
    estimate = str(log["tokens_before"])

    detail = client.get(f"/_debug/{request_id}").text
    assert cells(detail, "tokens_before") == "unknown"
    assert cells(detail, "rough estimate, not a real count") == estimate
    assert cells(detail, "tokens_after") == "unknown"
    assert cells(detail, "saved_tokens") == "—"
    assert cells(detail, "saved_pct") == "—"
    assert "count broke" in detail  # the reason is visible

    listing = client.get("/_debug").text
    assert f"<td>{estimate}</td>" not in listing
    assert "<td>unknown</td>" in listing


def test_real_count_has_no_estimate_row(client: TestClient, tmp_path: Path) -> None:
    Storage(tmp_path).append_record(record())
    assert "rough estimate" not in client.get(f"/_debug/{FAKE_ID}").text


# --- untrusted text --------------------------------------------------------------------


def test_logged_text_is_escaped(client: TestClient, tmp_path: Path) -> None:
    decision = AttachmentDecision(
        id=SCRIPT,
        kind="image",
        action="error",
        reason=SCRIPT,
        before=Metrics(),
        after=Metrics(),
    )
    Storage(tmp_path).append_record(
        record(
            tag=SCRIPT,
            model=SCRIPT,
            policy={"level": SCRIPT},
            timings_ms={SCRIPT: 1},
            errors=[SCRIPT],
            decisions=[decision],
        )
    )
    for url in ("/_debug", f"/_debug/{FAKE_ID}"):
        html = client.get(url).text
        assert "<script" not in html
        assert "&lt;script&gt;" in html


def test_a_badly_formed_id_in_the_log_gets_no_link(client: TestClient, tmp_path: Path) -> None:
    Storage(tmp_path).append_record(record(request_id='x" onclick="y'))
    html = client.get("/_debug").text
    assert "<a href" not in html
    assert 'onclick="y' not in html


@pytest.mark.usefixtures("fake")
def test_unpaired_surrogate_does_not_crash_the_pages(client: TestClient) -> None:
    response = client.post(
        "/v1/messages",
        content=b'{"model":"m\\ud800","messages":[]}',
        headers={"content-type": "application/json", **COUNT_ONLY},
    )
    request_id = response.json()["request_id"]
    for url in ("/_debug", f"/_debug/{request_id}"):
        page = client.get(url)
        assert page.status_code == 200
        assert "m\N{REPLACEMENT CHARACTER}" in page.text


def test_unusual_line_separators_do_not_split_a_record(client: TestClient, tmp_path: Path) -> None:
    tag = "a\N{LINE SEPARATOR}b\N{PARAGRAPH SEPARATOR}c\N{NEXT LINE}d"
    Storage(tmp_path).append_record(record(tag=tag))
    html = client.get("/_debug").text
    assert tag in html
    assert "Skipped unreadable" not in html


def test_bad_log_lines_are_skipped_and_counted(client: TestClient, tmp_path: Path) -> None:
    storage = Storage(tmp_path)
    storage.append_record(record())
    with (tmp_path / "logs" / "requests.jsonl").open("ab") as file:
        file.write(b'\n{"half": \n{"wrong": "shape"}\n[]\n\xff\xfe\n')
        file.write(b"[" * 100_000 + b"\n")
    response = client.get("/_debug")
    assert response.status_code == 200
    assert FAKE_ID in response.text
    assert "Skipped unreadable log lines: 5" in response.text
    assert client.get(f"/_debug/{FAKE_ID}").status_code == 200


# --- missing debug files ---------------------------------------------------------------


@pytest.mark.usefixtures("fake")
def test_detail_page_without_debug_files(client: TestClient) -> None:
    client.app.state.config = AppConfig(general=GeneralConfig(debug_artifacts=False))  # type: ignore[attr-defined]
    request_id = send(client)
    response = client.get(f"/_debug/{request_id}")
    assert response.status_code == 200
    assert response.text.count("not available (turned off or failed to write)") == 3
    assert "/_debug/files/" not in response.text
    assert client.get(f"/_debug/files/{request_id}/decisions.json").status_code == 404


@pytest.mark.usefixtures("fake")
def test_detail_page_with_only_some_debug_files(client: TestClient, tmp_path: Path) -> None:
    request_id = send(client)
    (tmp_path / "debug" / request_id / "decisions.json").unlink()
    html = client.get(f"/_debug/{request_id}").text
    assert f"/_debug/files/{request_id}/original_request.json" in html
    assert f"/_debug/files/{request_id}/decisions.json" not in html


# --- the file guard --------------------------------------------------------------------


@pytest.fixture
def planted(client: TestClient, tmp_path: Path) -> str:
    """A request folder with one good file, and secrets everywhere around it."""
    folder = tmp_path / "debug" / FAKE_ID
    folder.mkdir(parents=True)
    (folder / "ok.json").write_text("{}")
    (tmp_path / "outside.txt").write_text(SECRET)
    (tmp_path / "debug" / "beside.txt").write_text(SECRET)
    (folder / "link.txt").symlink_to(tmp_path / "outside.txt")
    # A folder the proxy did not name.
    (tmp_path / "debug" / "other").mkdir()
    (tmp_path / "debug" / "other" / "file.txt").write_text(SECRET)
    return FAKE_ID


def test_file_route_serves_a_real_file(client: TestClient, planted: str) -> None:
    """The control: without it, every 404 below could just mean the route is broken."""
    response = client.get(f"/_debug/files/{planted}/ok.json")
    assert response.status_code == 200
    assert response.text == "{}"


# The dots and slashes are percent-encoded because the test client, like a browser,
# tidies a literal "../" out of the address before sending it.
@pytest.mark.parametrize(
    "url",
    [
        "/_debug/files/{id}/%2e%2e/%2e%2e/outside.txt",
        "/_debug/files/{id}/..%2F..%2Foutside.txt",
        "/_debug/files/{id}/%2e%2e/beside.txt",
        "/_debug/files/%2e%2e/outside.txt",
        "/_debug/files/%2e/beside.txt",
        "/_debug/files/other/file.txt",
        "/_debug/files/{id}/link.txt",
        "/_debug/files/{id}/%2F{absolute}",
        "/_debug/files/{id}/a%00b",
        "/_debug/files/{id}/" + "a" * 5000,
        "/_debug/files/{id}/missing.json",
        "/_debug/files/{id}/%2e",
    ],
)
def test_file_route_refuses(client: TestClient, planted: str, tmp_path: Path, url: str) -> None:
    absolute = str(tmp_path / "outside.txt").lstrip("/")
    response = client.get(url.format(id=planted, absolute=absolute))
    # Proof that the test client did not rewrite the address into another route's.
    assert response.request.url.raw_path.startswith(b"/_debug/files/")
    assert response.status_code == 404
    assert SECRET not in response.text
    # Only the file route adds this, so the 404 did not come from the catch-all handler.
    assert response.headers["x-content-type-options"] == "nosniff"


# --- browser protections ---------------------------------------------------------------


def _assert_safety_headers(headers) -> None:
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["cross-origin-resource-policy"] == "same-origin"
    assert headers["cache-control"] == "no-store"
    assert headers["referrer-policy"] == "no-referrer"


@pytest.mark.usefixtures("fake")
def test_pages_block_scripts_and_framing(client: TestClient) -> None:
    request_id = send(client)
    for url in ("/_debug", f"/_debug/{request_id}"):
        headers = client.get(url).headers
        _assert_safety_headers(headers)
        policy = headers["content-security-policy"]
        assert "default-src 'none'" in policy and "frame-ancestors 'none'" in policy
        assert "script-src" not in policy


@pytest.mark.parametrize(
    ("name", "media_type"),
    [
        ("a.json", "application/json; charset=utf-8"),
        ("a.png", "image/png"),
        ("a.jpg", "image/jpeg"),
        ("a.md", "text/plain; charset=utf-8"),
        ("a.html", "application/octet-stream"),
        ("a.svg", "application/octet-stream"),
        ("a.bin", "application/octet-stream"),
    ],
)
def test_file_types_come_from_a_fixed_list(
    client: TestClient, planted: str, tmp_path: Path, name: str, media_type: str
) -> None:
    (tmp_path / "debug" / planted / name).write_text(SCRIPT)
    response = client.get(f"/_debug/files/{planted}/{name}")
    assert response.status_code == 200
    assert response.headers["content-type"] == media_type
    _assert_safety_headers(response.headers)


@pytest.mark.usefixtures("fake")
def test_saved_original_in_a_subfolder_is_served(client: TestClient) -> None:
    source = {"type": "base64", "media_type": "image/png", "data": ENCODED}
    block = {"type": "image", "source": source}
    request_id = send(client, {**BODY, "messages": [{"role": "user", "content": [block]}]})
    response = client.get(f"/_debug/files/{request_id}/originals/m0.b0.png")
    assert response.content == PIXELS


@pytest.mark.parametrize("url", ["/_debug", f"/_debug/{FAKE_ID}", f"/_debug/files/{FAKE_ID}/x"])
def test_viewer_rejects_foreign_host_names(client: TestClient, url: str) -> None:
    response = client.get(url, headers={"host": "attacker.example"})
    assert response.status_code == 400
