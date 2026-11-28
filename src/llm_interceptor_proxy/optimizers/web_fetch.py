"""Downloads a URL taken from a prompt without letting it reach private places.

The URL is untrusted. Without these guards, anyone who can put text into a prompt could make
the proxy read pages that only this computer or its network can see (known as SSRF).

At every step of a redirect chain: the name is looked up once, every address it gives must be
public, and the connection goes to exactly a checked address. The certificate is still checked
against the real host name. No cookies, no system proxy, no compressed replies, a size limit
and one time limit for the whole download.

JS analogy: a hardened `fetch` wrapper for a Route Handler that fetches user-supplied links.
"""

import asyncio
import ipaddress
import socket
import ssl
from dataclasses import dataclass

import httpx

USER_AGENT = "llm-interceptor-proxy/0.1"
MAX_REDIRECTS = 5
_REDIRECT_CODES = (301, 302, 303, 307, 308)
# A name can have many addresses. A few are enough when the first cannot be reached.
_MAX_ADDRESSES = 3
BLOCKED = "blocked private address"


class FetchError(Exception):
    """The URL was not downloaded. The message is meant for the request log."""


class TooLarge(FetchError):
    pass


@dataclass
class Fetched:
    url: str  # where the content finally came from, after redirects
    content_type: str  # lower case, without parameters; "" if the server sent none
    charset: str | None
    body: bytes


def is_public(address: str) -> bool:
    """Only addresses that are clearly on the public internet pass."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    refused = (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
        # The flags above miss some ranges, such as 100.64.0.0/10 (shared by providers).
        or not ip.is_global
    )
    if isinstance(ip, ipaddress.IPv6Address):
        # Old forms that carry another address inside, or that are meant for one site.
        refused = refused or ip.is_site_local or bool(ip.sixtofour) or bool(ip.teredo)
    return not refused


async def _public_addresses(host: str, port: int) -> list[str]:
    """Look the host up once. One bad address refuses the whole host."""
    try:
        found = await asyncio.to_thread(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise FetchError("could not resolve the host name") from None
    addresses = list(dict.fromkeys(str(entry[4][0]) for entry in found))
    if not addresses:
        raise FetchError("could not resolve the host name")
    if not all(is_public(address) for address in addresses):
        raise FetchError(BLOCKED)
    return addresses


def parse_url(text: str) -> httpx.URL:
    try:
        url = httpx.URL(text)
        port = url.port
    except (httpx.InvalidURL, ValueError, UnicodeError):
        raise FetchError("not a valid URL") from None
    if url.scheme not in ("http", "https"):
        raise FetchError("only http and https URLs are fetched")
    if not url.host or (port is not None and not 0 < port < 65536):
        raise FetchError("not a valid URL")
    if url.userinfo:
        raise FetchError("URLs with a user name or password are not fetched")
    return url


async def request_once(
    url: httpx.URL, address: str, max_bytes: int, verify: ssl.SSLContext | bool = True
) -> tuple[httpx.Response, bytes]:
    """One GET to `address`, presented as a request for `url`. Redirects are not followed.

    The body is only read for a successful reply.
    """
    # A new client each time: no cookies carry over, and a connection opened for one host
    # is never reused for another host at the same address. trust_env=False ignores system
    # proxy settings, which would otherwise look the name up again somewhere else.
    async with httpx.AsyncClient(
        trust_env=False, follow_redirects=False, verify=verify, timeout=None
    ) as client:
        request = client.build_request(
            "GET",
            url.copy_with(host=address),
            headers={
                "Host": url.netloc.decode("ascii"),
                "User-Agent": USER_AGENT,
                # Compressed replies are refused: a tiny one can unpack to gigabytes.
                "Accept-Encoding": "identity",
            },
            # The name the certificate must match, instead of the address in the URL.
            extensions={"sni_hostname": url.raw_host.decode("ascii")},
        )
        response = await client.send(request, stream=True)
        try:
            if not response.is_success:
                return response, b""
            encoding = response.headers.get("content-encoding", "").strip().lower()
            if encoding not in ("", "identity"):
                raise FetchError("the server sent a compressed reply")
            too_large = TooLarge(f"larger than the download limit of {max_bytes} bytes")
            declared = response.headers.get("content-length", "")
            if declared.isdecimal() and int(declared) > max_bytes:
                raise too_large
            body = bytearray()
            async for chunk in response.aiter_raw():
                body += chunk
                if len(body) > max_bytes:
                    raise too_large
            return response, bytes(body)
        finally:
            await response.aclose()


async def _request(url: httpx.URL, max_bytes: int) -> tuple[httpx.Response, bytes]:
    port = url.port or (443 if url.scheme == "https" else 80)
    addresses = await _public_addresses(url.raw_host.decode("ascii"), port)
    *others, last = addresses[:_MAX_ADDRESSES]
    for address in others:
        try:
            return await request_once(url, address, max_bytes)
        except httpx.ConnectError:
            continue  # try the next checked address
    return await request_once(url, last, max_bytes)  # its error is the one reported


def _content_type(response: httpx.Response) -> tuple[str, str | None]:
    value = response.headers.get("content-type", "")
    return value.partition(";")[0].strip().lower(), response.charset_encoding


async def _follow(text: str, max_bytes: int) -> Fetched:
    url = parse_url(text)
    for _ in range(MAX_REDIRECTS + 1):
        response, body = await _request(url, max_bytes)
        if response.status_code in _REDIRECT_CODES:
            location = response.headers.get("location")
            if not location:
                raise FetchError(f"HTTP {response.status_code} without a new location")
            try:
                target = str(url.join(location))
            except (httpx.InvalidURL, ValueError, UnicodeError):
                raise FetchError("redirect to an invalid URL") from None
            url = parse_url(target)  # the next round checks the new host like the first
            continue
        if not response.is_success:
            raise FetchError(f"HTTP {response.status_code}")
        content_type, charset = _content_type(response)
        return Fetched(str(url), content_type, charset, body)
    raise FetchError(f"more than {MAX_REDIRECTS} redirects")


async def fetch(url: str, timeout_s: float, max_bytes: int) -> Fetched:
    """Download `url` or raise FetchError. `timeout_s` covers lookups, redirects and body."""
    try:
        async with asyncio.timeout(timeout_s):
            return await _follow(url, max_bytes)
    except TimeoutError:
        raise FetchError(f"fetch timed out (limit {timeout_s:g} s)") from None
    except httpx.HTTPError as error:
        # Only the type: a library message can quote text chosen by the server.
        raise FetchError(f"fetch failed: {type(error).__name__}") from None
