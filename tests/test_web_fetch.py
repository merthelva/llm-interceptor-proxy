"""Tests the guarded downloader: which addresses it refuses, and what it sends and accepts.

Names are looked up in a fake table and replies come from respx, so nothing leaves this
computer. The certificate test uses a real HTTPS server on 127.0.0.1 with its own
throwaway certificate.

JS analogy: tests with a mocked `dns.lookup` and a mocked `fetch`.
"""

import asyncio
import datetime
import gzip
import socket
import ssl
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import respx
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from llm_interceptor_proxy.optimizers import web_fetch
from llm_interceptor_proxy.optimizers.web_fetch import (
    BLOCKED,
    FetchError,
    fetch,
    is_public,
    request_once,
)

PUBLIC = "93.184.215.14"
OTHER_PUBLIC = "1.1.1.1"


@pytest.fixture
def names(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """The fake name table. A literal address looks itself up, as with a real lookup."""
    table = {"example.com": [PUBLIC], "other.test": [OTHER_PUBLIC]}

    def lookup(host: str, port: int, **kwargs: object) -> list:
        if host not in table:
            try:
                socket.inet_pton(socket.AF_INET6 if ":" in host else socket.AF_INET, host)
            except OSError:
                raise socket.gaierror("unknown name") from None
        return [(0, 0, 0, "", (address, port)) for address in table.get(host, [host])]

    monkeypatch.setattr(web_fetch.socket, "getaddrinfo", lookup)
    return table


@pytest.fixture
def web() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        yield router


def get(url: str, timeout_s: float = 5, max_bytes: int = 1000):
    return asyncio.run(fetch(url, timeout_s, max_bytes))


def refused(url: str, **options) -> str:
    with pytest.raises(FetchError) as raised:
        get(url, **options)
    return str(raised.value)


# --- which addresses are public -------------------------------------------------------------


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "127.9.9.9",
        "0.0.0.0",
        "10.0.0.5",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",  # cloud servers hand out credentials here
        "100.64.0.1",
        "100.100.100.200",
        "224.0.0.1",
        "255.255.255.255",
        "::1",
        "::",
        "fe80::1",
        "fe80::1%en0",
        "fc00::1",
        "fec0::1",
        "ff02::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:100.100.100.200",
        "64:ff9b::7f00:1",  # a translated form of 127.0.0.1
        "2002:7f00:1::",  # 6to4 form of 127.0.0.1
        "2001:0:4136:e378:8000:63bf:3fff:fdd2",  # Teredo
        "not an address",
    ],
)
def test_addresses_that_are_not_public_are_refused(address: str) -> None:
    assert not is_public(address)


@pytest.mark.parametrize("address", [PUBLIC, OTHER_PUBLIC, "8.8.8.8", "2606:4700::1111"])
def test_public_addresses_pass(address: str) -> None:
    assert is_public(address)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/health",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://internal.test/",
    ],
)
def test_a_private_target_is_blocked_before_any_request(
    names: dict, web: respx.MockRouter, url: str
) -> None:
    names["internal.test"] = ["10.1.2.3"]
    assert refused(url) == BLOCKED
    assert not web.calls


def test_one_private_address_among_public_ones_blocks_the_host(
    names: dict, web: respx.MockRouter
) -> None:
    names["mixed.test"] = [PUBLIC, "127.0.0.1"]
    assert refused("http://mixed.test/") == BLOCKED
    assert not web.calls


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("ftp://example.com/x", "only http and https"),
        ("file:///etc/hosts", "only http and https"),
        ("http://user:secret@example.com/", "user name or password"),
        ("http://user@example.com/", "user name or password"),
        ("http://", "not a valid URL"),
        ("http://example.com:99999/", "not a valid URL"),
        ("http://unknown.test/", "could not resolve"),
    ],
)
def test_other_unusable_urls_are_refused(
    names: dict, web: respx.MockRouter, url: str, reason: str
) -> None:
    assert reason in refused(url)
    assert not web.calls


# --- what is sent ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "connects_to", "host", "server_name"),
    [
        ("https://example.com/a?b=1", f"https://{PUBLIC}/a?b=1", "example.com", "example.com"),
        ("http://example.com:8080/", f"http://{PUBLIC}:8080/", "example.com:8080", "example.com"),
        ("https://v6.test/", "https://[2606:4700::1111]/", "v6.test", "v6.test"),
    ],
)
def test_the_connection_goes_to_the_checked_address_under_the_real_name(
    names: dict, web: respx.MockRouter, url: str, connects_to: str, host: str, server_name: str
) -> None:
    names["v6.test"] = ["2606:4700::1111"]
    web.route().respond(200, text="ok")

    result = get(url)

    sent = web.calls.last.request
    assert str(sent.url) == connects_to
    assert sent.headers["host"] == host
    assert sent.extensions["sni_hostname"] == server_name
    assert result.url == url


def test_the_name_is_looked_up_only_once_per_request(
    monkeypatch: pytest.MonkeyPatch, web: respx.MockRouter
) -> None:
    answers = [PUBLIC, "127.0.0.1"]  # a name that changes its answer between lookups
    lookups: list[str] = []

    def lookup(host: str, port: int, **kwargs: object) -> list:
        lookups.append(host)
        return [(0, 0, 0, "", (answers[min(len(lookups), 2) - 1], port))]

    monkeypatch.setattr(web_fetch.socket, "getaddrinfo", lookup)
    web.route().respond(200, text="ok")

    get("http://rebinding.test/")

    assert lookups == ["rebinding.test"]
    assert web.calls.last.request.url.host == PUBLIC


def test_the_request_headers(names: dict, web: respx.MockRouter) -> None:
    web.route().respond(200, text="ok")
    get("https://example.com/")
    headers = web.calls.last.request.headers
    assert headers["user-agent"] == "llm-interceptor-proxy/0.1"
    assert headers["accept-encoding"] == "identity"
    assert "cookie" not in headers and "authorization" not in headers
    assert "x-api-key" not in headers


def test_cookies_are_not_sent_back_after_a_redirect(names: dict, web: respx.MockRouter) -> None:
    web.get(f"https://{PUBLIC}/start").respond(
        302, headers={"location": "/next", "set-cookie": "session=abc; Path=/"}
    )
    web.get(f"https://{PUBLIC}/next").respond(200, text="ok")

    get("https://example.com/start")

    assert "cookie" not in web.calls.last.request.headers


def test_system_proxy_settings_are_ignored(
    names: dict, web: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[dict] = []
    real = httpx.AsyncClient

    def client(**options):
        created.append(options)
        return real(**options)

    monkeypatch.setattr(web_fetch.httpx, "AsyncClient", client)
    web.route().respond(200, text="ok")
    get("https://example.com/")
    assert [options["trust_env"] for options in created] == [False]


def test_another_checked_address_is_tried_if_one_cannot_be_reached(
    names: dict, web: respx.MockRouter
) -> None:
    names["two.test"] = [PUBLIC, OTHER_PUBLIC]
    web.get(f"http://{PUBLIC}/").mock(side_effect=httpx.ConnectError("no route"))
    web.get(f"http://{OTHER_PUBLIC}/").respond(200, text="ok")
    assert get("http://two.test/").body == b"ok"


@pytest.mark.parametrize(("count", "attempts"), [(1, 1), (2, 2), (3, 3), (5, 3)])
def test_each_address_is_tried_once_and_at_most_three(
    names: dict, web: respx.MockRouter, count: int, attempts: int
) -> None:
    names["down.test"] = [f"1.1.1.{number}" for number in range(1, count + 1)]
    web.route().mock(side_effect=httpx.ConnectError("no route"))
    assert refused("http://down.test/") == "fetch failed: ConnectError"
    tried = [call.request.url.host for call in web.calls]
    assert tried == names["down.test"][:attempts]


# --- redirects ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target", ["http://127.0.0.1:8000/health", "http://internal.test/", "//127.0.0.1/x"]
)
def test_a_redirect_to_a_private_address_is_blocked(
    names: dict, web: respx.MockRouter, target: str
) -> None:
    names["internal.test"] = ["10.1.2.3"]
    web.get(f"http://{PUBLIC}/").respond(302, headers={"location": target})
    assert refused("http://example.com/") == BLOCKED
    assert len(web.calls) == 1


def test_a_redirect_to_another_scheme_is_refused(names: dict, web: respx.MockRouter) -> None:
    web.route().respond(302, headers={"location": "file:///etc/hosts"})
    assert "only http and https" in refused("http://example.com/")


def test_a_redirect_is_followed_and_the_final_url_kept(names: dict, web: respx.MockRouter) -> None:
    web.get(f"http://{PUBLIC}/old").respond(301, headers={"location": "http://other.test/new"})
    web.get(f"http://{OTHER_PUBLIC}/new").respond(200, text="moved here")

    result = get("http://example.com/old")

    assert (result.url, result.body) == ("http://other.test/new", b"moved here")
    assert web.calls.last.request.headers["host"] == "other.test"


@pytest.mark.parametrize(("redirects", "works"), [(5, True), (6, False)])
def test_at_most_five_redirects(
    names: dict, web: respx.MockRouter, redirects: int, works: bool
) -> None:
    for step in range(redirects):
        web.get(f"http://{PUBLIC}/{step}").respond(302, headers={"location": f"/{step + 1}"})
    web.get(f"http://{PUBLIC}/{redirects}").respond(200, text="end")
    if works:
        assert get("http://example.com/0").body == b"end"
    else:
        assert refused("http://example.com/0") == "more than 5 redirects"


# --- what is accepted -----------------------------------------------------------------------


class Chunked(httpx.AsyncByteStream):
    def __init__(self, count: int, size: int, pause_s: float = 0) -> None:
        self.count, self.size, self.pause_s = count, size, pause_s
        self.sent = 0

    async def __aiter__(self):
        for _ in range(self.count):
            await asyncio.sleep(self.pause_s)
            self.sent += 1
            yield b"x" * self.size


def test_reading_stops_at_the_size_limit(names: dict, web: respx.MockRouter) -> None:
    stream = Chunked(count=1000, size=100)  # no declared length
    web.route().mock(return_value=httpx.Response(200, stream=stream))
    assert refused("http://example.com/", max_bytes=1000) == (
        "larger than the download limit of 1000 bytes"
    )
    assert stream.sent == 11


def test_a_declared_length_over_the_limit_is_not_read(names: dict, web: respx.MockRouter) -> None:
    stream = Chunked(count=1000, size=100)
    web.route().mock(
        return_value=httpx.Response(200, headers={"content-length": "100000"}, stream=stream)
    )
    assert "download limit" in refused("http://example.com/")
    assert stream.sent == 0


def test_a_body_exactly_at_the_limit_is_accepted(names: dict, web: respx.MockRouter) -> None:
    web.route().mock(return_value=httpx.Response(200, stream=Chunked(count=10, size=100)))
    assert len(get("http://example.com/").body) == 1000


def test_a_compressed_reply_is_refused_without_unpacking_it(
    names: dict, web: respx.MockRouter
) -> None:
    packed = gzip.compress(b"0" * 10_000_000)
    web.route().mock(
        return_value=httpx.Response(
            200,
            headers={"content-encoding": "gzip"},
            stream=httpx.ByteStream(packed),
        )
    )
    assert refused("http://example.com/", max_bytes=100_000) == (
        "the server sent a compressed reply"
    )


def test_one_time_limit_covers_a_slowly_arriving_body(names: dict, web: respx.MockRouter) -> None:
    stream = Chunked(count=100, size=1, pause_s=0.1)
    web.route().mock(return_value=httpx.Response(200, stream=stream))
    assert refused("http://example.com/", timeout_s=0.5) == "fetch timed out (limit 0.5 s)"


@pytest.mark.parametrize("status", [404, 500])
def test_an_error_status_is_a_failure(names: dict, web: respx.MockRouter, status: int) -> None:
    web.route().respond(status, text="nope")
    assert refused("http://example.com/") == f"HTTP {status}"


def test_a_network_error_is_reported_by_type_only(names: dict, web: respx.MockRouter) -> None:
    web.route().mock(side_effect=httpx.ReadError("text from the other side"))
    assert refused("http://example.com/") == "fetch failed: ReadError"


def test_content_type_and_charset_are_read(names: dict, web: respx.MockRouter) -> None:
    web.route().respond(200, headers={"content-type": "TEXT/HTML; Charset=ISO-8859-9"})
    result = get("http://example.com/")
    assert (result.content_type, result.charset) == ("text/html", "iso-8859-9")


# --- the certificate, against a real HTTPS server on this computer --------------------------


def _make_certificate(folder: Path, name: str) -> tuple[Path, Path]:
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.datetime.now(datetime.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    certificate_file, key_file = folder / "cert.pem", folder / "key.pem"
    certificate_file.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return certificate_file, key_file


@pytest.fixture
def https_server(tmp_path: Path) -> Iterator[tuple[int, ssl.SSLContext, list]]:
    """A server whose certificate is only valid for the name good.test."""
    certificate, key = _make_certificate(tmp_path, "good.test")
    seen: list[tuple[str | None, str | None]] = []  # (name asked for in TLS, Host header)
    asked: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append((asked[-1], self.headers.get("Host")))
            self.send_response(200)
            self.send_header("Content-Length", "6")
            self.end_headers()
            self.wfile.write(b"secure")

        def log_message(self, *args: object) -> None:
            pass

    class Server(ThreadingHTTPServer):
        def handle_error(self, request, client_address) -> None:
            pass  # a refused certificate ends the connection; that is expected

    server_side = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_side.load_cert_chain(certificate, key)
    server_side.sni_callback = lambda sock, name, context: asked.append(name)
    server = Server(("127.0.0.1", 0), Handler)
    server.socket = server_side.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, ssl.create_default_context(cafile=str(certificate)), seen
    finally:
        server.shutdown()
        server.server_close()


def test_the_certificate_is_checked_against_the_host_name(https_server) -> None:
    port, trusting, seen = https_server
    url = httpx.URL(f"https://good.test:{port}/")

    response, body = asyncio.run(request_once(url, "127.0.0.1", 100, verify=trusting))

    assert (response.status_code, body) == (200, b"secure")
    assert seen == [("good.test", f"good.test:{port}")]


def test_a_certificate_for_another_name_is_rejected(https_server) -> None:
    port, trusting, seen = https_server
    url = httpx.URL(f"https://evil.test:{port}/")
    with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
        asyncio.run(request_once(url, "127.0.0.1", 100, verify=trusting))
    assert seen == []


def test_an_untrusted_certificate_is_rejected_by_default(https_server) -> None:
    port, _, seen = https_server
    url = httpx.URL(f"https://good.test:{port}/")
    with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
        asyncio.run(request_once(url, "127.0.0.1", 100))
    assert seen == []
