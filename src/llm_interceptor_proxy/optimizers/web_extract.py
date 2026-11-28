"""Turns a downloaded web page into Markdown, a title and a list of picture links.

The HTML comes from a stranger and can be built to make these libraries slow or to use
gigabytes of memory. Call `extract_page` only through the job runner, which runs it in a
separate process with a time and a memory limit.

JS analogy: the code inside a Web Worker that runs Readability over untrusted HTML.
"""

import io
import re
import warnings
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

# trafilatura looks for an optional proxy feature when imported and warns that it is missing.
# The proxy never lets trafilatura download anything.
warnings.filterwarnings("ignore", message="SOCKS support in urllib3")

import trafilatura  # noqa: E402
from bs4 import BeautifulSoup  # noqa: E402
from markitdown import MarkItDown, StreamInfo  # noqa: E402

MIN_EXTRACTED_CHARS = 200  # less than this from trafilatura means it missed the content
MAX_IMAGE_CANDIDATES = 10  # a page cannot make the proxy download hundreds of pictures
_MAX_TITLE = 300
_SKIPPED_IMAGE_WORDS = ("logo", "icon", "sprite", "avatar", "pixel")

# ![alt](address "optional title"). The address is either wrapped in <...>, which is how
# trafilatura writes one that holds brackets, or bare with at most one level of brackets.
_MARKDOWN_IMAGE = re.compile(
    r"!\[(?P<alt>[^\]]*)\]\((?P<src><[^<>\n]*>|(?:[^()\s]|\([^()\s]*\))*)"
    r'(?:\s+"[^"\n]*")?\)'
)


@dataclass
class ExtractedPage:
    markdown: str  # pictures are replaced by "[Image: alt]"
    extractor: str  # "trafilatura" or "markitdown"
    title: str
    # A plain whole-page conversion (links kept, nothing cut), to compare the result against.
    simple_markdown: str | None
    image_urls: list[str]  # worth trying, best first


def decode(body: bytes, charset: str | None) -> tuple[str, str]:
    """The text and the character set used: the server's if Python knows it, else UTF-8."""
    if charset:
        try:
            return body.decode(charset, errors="replace"), charset
        except (LookupError, ValueError):
            pass
    return body.decode("utf-8", errors="replace"), "utf-8"


def _convert_whole_page(body: bytes, charset: str) -> str:
    info = StreamInfo(extension=".html", mimetype="text/html", charset=charset)
    return MarkItDown().convert_stream(io.BytesIO(body), stream_info=info).markdown


def _title(html: str, soup: BeautifulSoup, url: str) -> str:
    try:
        metadata = trafilatura.extract_metadata(html)
    except Exception:
        metadata = None
    candidates = [
        metadata.title if metadata else None,
        soup.title.get_text() if soup.title else None,
    ]
    for candidate in candidates:
        cleaned = " ".join(str(candidate or "").split())
        if cleaned:
            return cleaned[:_MAX_TITLE]
    return url[:_MAX_TITLE]


def _usable_image(source: str, page_url: str) -> str | None:
    """The full address of a picture worth downloading, or None."""
    source = source.strip()
    if source.startswith("<") and source.endswith(">"):
        source = source[1:-1]
    if not source or source.lower().startswith("data:"):
        return None
    try:
        full = urljoin(page_url, source)
        path = urlsplit(full).path.lower()
    except ValueError:
        return None
    if not full.lower().startswith(("http://", "https://")) or path.endswith(".svg"):
        return None
    if any(word in path for word in _SKIPPED_IMAGE_WORDS):
        return None
    return full


def _image_urls(soup: BeautifulSoup, markdown: str, page_url: str) -> list[str]:
    sources = [str(tag.get("content") or "") for tag in soup.find_all("meta", property="og:image")]
    sources += [match["src"] for match in _MARKDOWN_IMAGE.finditer(markdown)]
    found: dict[str, None] = {}  # keeps the order and drops repeats
    for source in sources:
        full = _usable_image(source, page_url)
        if full:
            found[full] = None
        if len(found) == MAX_IMAGE_CANDIDATES:
            break
    return list(found)


def extract_page(body: bytes, charset: str | None, url: str, want_images: bool) -> ExtractedPage:
    html, used_charset = decode(body, charset)
    try:
        whole = _convert_whole_page(body, used_charset)
    except Exception:
        whole = None
    extracted = trafilatura.extract(
        html,
        url=url,
        output_format="markdown",
        include_tables=True,
        include_images=True,
        include_links=False,
        include_comments=False,
    )
    extractor = "trafilatura"
    if extracted is None or len(extracted) < MIN_EXTRACTED_CHARS:
        if whole is None:
            raise ValueError("no extractor could read the page")
        extracted, extractor = whole, "markitdown"

    soup = BeautifulSoup(html, "html.parser")
    images = _image_urls(soup, extracted, url) if want_images else []
    # Picture addresses cost tokens and the model cannot open them, so only the label stays.
    markdown = _MARKDOWN_IMAGE.sub(lambda match: f"[Image: {match['alt']}]", extracted)
    return ExtractedPage(
        markdown=markdown.strip(),
        extractor=extractor,
        title=_title(html, soup, url),
        simple_markdown=whole,
        image_urls=images,
    )
