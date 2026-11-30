"""Finds links in the last user message and prepares what each page adds to the request.

For every page there are two versions: the optimized one that is sent, and the "Before" one
(what a client pasting the raw page would send), which is only counted. Nothing here changes
a request; the pipeline adds both versions together or neither.

Everything downloaded is untrusted. Parsing it happens in the job runner's limited process.

JS analogy: a data-loading service that fetches, parses and normalizes third-party pages.
"""

import asyncio
import re
from dataclasses import dataclass, field

from llm_interceptor_proxy.job_process import Budget, JobError, JobRunner
from llm_interceptor_proxy.optimizers.image import ImageResult, optimize_image
from llm_interceptor_proxy.optimizers.web_extract import ExtractedPage, decode, extract_page
from llm_interceptor_proxy.optimizers.web_fetch import Fetched, FetchError, fetch
from llm_interceptor_proxy.policy import ImageConfig, WebFetchConfig, WebLevelConfig
from llm_interceptor_proxy.tokens import Tier

CHARS_PER_TOKEN = 4  # a rough local estimate, never shown as a real count
# Small pictures on web pages are mostly decoration, and only a few can be sent per page.
SMALL_IMAGE_SIDE = 200  # skipped when both sides are shorter than this
THIN_IMAGE_SIDE = 100  # skipped when either side is shorter than this (dividers, banner ads)
_TOO_SMALL = (
    f"too small (both sides under {SMALL_IMAGE_SIDE} px, or one side under {THIN_IMAGE_SIDE} px)"
)
_MAX_REASON_LENGTH = 300
_URL = re.compile(r"https?://[^\s<>\"'\]]+")
_TRAILING = ".,;:!?"
# The second `\s*` comes only after a slash. With a bare `/?` between two of them, a long run
# of spaces could be split between them in every way, which froze the server for seconds.
_WRAPPER_TAG = re.compile(r"<(?=\s*(?:/\s*)?fetched_page)", re.IGNORECASE)


@dataclass
class WebImage:
    url: str
    result: ImageResult


@dataclass
class WebPage:
    url: str  # as written in the message
    action: str  # "optimized", "passthrough", "skipped" or "error"
    reason: str
    # Set together when there is text to add:
    sent_text: str | None = None
    before_text: str | None = None
    # The same page as plain whole-page Markdown. Only ever counted, never sent as a message.
    simple_text: str | None = None
    # Set instead for a PDF, which the PDF optimizer handles:
    pdf: bytes | None = None
    markdown: str = ""
    body_bytes: int | None = None
    images: list[WebImage] = field(default_factory=list)
    details: dict = field(default_factory=dict)


def find_urls(text: str, limit: int) -> list[str]:
    """The first `limit` different URLs in `text`.

    Round brackets can be part of a URL (Wikipedia uses them), so a closing one is only cut
    from the end when it has no opening partner, as in "(see https://example.com)".
    """
    found: dict[str, None] = {}
    for match in _URL.finditer(text):
        if len(found) >= limit:
            break
        url = match[0]
        opening, closing = url.count("("), url.count(")")
        end = len(url)
        while end:
            last = url[end - 1]
            if last in _TRAILING:
                end -= 1
            elif last == ")" and closing > opening:
                end, closing = end - 1, closing - 1
            else:
                break
        url = url[:end]
        if not url.endswith("://"):
            found[url] = None
    return list(found)


def truncate(markdown: str, max_tokens: int) -> tuple[str, int]:
    """The text cut to about `max_tokens` at a paragraph break, and the characters removed."""
    allowed = max_tokens * CHARS_PER_TOKEN
    if len(markdown) <= allowed:
        return markdown, 0
    cut = markdown.rfind("\n\n", 0, allowed)
    if cut <= 0:
        cut = allowed
    omitted = len(markdown) - cut
    note = f"[... truncated by proxy: {omitted} chars omitted]"
    return f"{markdown[:cut]}\n\n{note}", omitted


def wrapper_attribute(value: str) -> str:
    """A URL made safe to put between a wrapper tag's quotes."""
    cleaned = " ".join(value.split())
    return cleaned.replace('"', "%22").replace("<", "%3C").replace(">", "%3E")


def _title_attribute(value: str) -> str:
    cleaned = " ".join(value.split())
    return cleaned.replace('"', "'").replace("<", "(").replace(">", ")")


def wrap_sent(url: str, title: str, markdown: str) -> str:
    # Page text must not be able to close the wrapper early and pose as the user's own words.
    # This does not stop a page from containing misleading instructions.
    safe = _WRAPPER_TAG.sub("&lt;", markdown)
    return (
        f'<fetched_page url="{wrapper_attribute(url)}" title="{_title_attribute(title)}">\n'
        f"{safe}\n</fetched_page>"
    )


def wrap_before(url: str, raw: str) -> str:
    return f'<fetched_page url="{wrapper_attribute(url)}">\n{raw}\n</fetched_page>'


@dataclass
class _Settings:
    level: WebLevelConfig
    rules: WebFetchConfig
    image_params: ImageConfig
    tier: Tier
    runner: JobRunner


async def _one_image(url: str, budget: Budget, settings: _Settings) -> ImageResult | str:
    """The optimized picture, or why it is not used."""
    try:
        fetched = await fetch(url, settings.rules.fetch_timeout_s, settings.rules.max_fetch_bytes)
        if not fetched.content_type.startswith("image/"):
            return "not served as an image"
        # Decoding a stranger's picture can also take a lot of memory, so it is limited too.
        result = await settings.runner.run(
            budget,
            optimize_image,
            fetched.body,
            fetched.content_type,
            settings.image_params,
            settings.tier,
        )
    except (FetchError, JobError) as error:
        return str(error)
    except Exception as error:
        return f"could not be processed ({type(error).__name__})"
    shorter, longer = sorted((result.before_width, result.before_height))
    if longer < SMALL_IMAGE_SIDE or shorter < THIN_IMAGE_SIDE:
        return _TOO_SMALL
    return result


def _page_budget(settings: _Settings) -> Budget:
    return Budget(
        settings.rules.time_limit_s,
        "web page",
        "page",
        memory_limit_mb=settings.rules.memory_limit_mb,
    )


def _text_page(page: WebPage, title: str, markdown: str, raw: str, settings: _Settings) -> None:
    shortened, omitted = truncate(markdown, settings.level.max_page_tokens)
    page.markdown = shortened
    page.sent_text = wrap_sent(page.url, title, shortened)
    page.before_text = wrap_before(page.url, raw)
    page.details.update(title=title, truncated_chars=omitted)


async def _html_page(page: WebPage, fetched: Fetched, settings: _Settings) -> None:
    budget = _page_budget(settings)
    max_images = settings.level.max_images
    extracted: ExtractedPage = await settings.runner.run(
        budget, extract_page, fetched.body, fetched.charset, fetched.url, max_images > 0
    )
    if not extracted.markdown:
        page.reason = "no text could be extracted"
        return
    raw, _ = decode(fetched.body, fetched.charset)
    _text_page(page, extracted.title, extracted.markdown, raw, settings)
    simple = extracted.simple_markdown
    # Same wrapper as "Before", so only the page content differs between the two counts.
    page.simple_text = None if simple is None else wrap_before(page.url, simple)
    page.action, page.reason = "optimized", f"text extracted with {extracted.extractor}"
    page.details.update(
        extractor=extracted.extractor,
        naive_markdown_est_tokens=None if simple is None else round(len(simple) / CHARS_PER_TOKEN),
    )
    skipped = []
    for url in extracted.image_urls:
        if len(page.images) >= max_images:
            break
        outcome = await _one_image(url, budget, settings)
        if isinstance(outcome, str):
            skipped.append({"url": url, "reason": outcome[:_MAX_REASON_LENGTH]})
        else:
            page.images.append(WebImage(url, outcome))
    page.details["skipped_images"] = skipped


async def _prepare(url: str, settings: _Settings) -> WebPage:
    """Never raises (apart from cancellation): a failed page says why and adds nothing."""
    page = WebPage(url=url, action="error", reason="")
    try:
        fetched = await fetch(url, settings.rules.fetch_timeout_s, settings.rules.max_fetch_bytes)
        page.body_bytes = len(fetched.body)
        page.details.update(final_url=fetched.url, content_type=fetched.content_type)
        kind = fetched.content_type
        if kind == "text/html":
            await _html_page(page, fetched, settings)
        elif kind in ("text/plain", "text/markdown"):
            text, _ = decode(fetched.body, fetched.charset)
            if text.strip():
                _text_page(page, url, text.strip(), text, settings)
                page.simple_text = page.before_text  # plain text is already its simple version
                cut = page.details["truncated_chars"]
                page.action = "optimized" if cut else "passthrough"
                page.reason = "text shortened" if cut else "text used as it is"
                page.details["extractor"] = "none (plain text)"
            else:
                page.reason = "the page is empty"
        elif kind == "application/pdf":
            if fetched.body.startswith(b"%PDF-"):
                page.pdf = fetched.body
                page.action, page.reason = "passthrough", "PDF: handled by the PDF optimizer"
            else:
                page.reason = "served as a PDF but is not one"
        else:
            page.action = "skipped"
            page.reason = f"unsupported content type {kind[:100] or '(none)'}"
    except (FetchError, JobError) as error:
        page.reason = str(error)
    except Exception as error:  # a request never fails because of an optimizer
        page.reason = f"{type(error).__name__}: {error}"
    page.reason = page.reason[:_MAX_REASON_LENGTH]
    if page.action == "error":
        page.sent_text = page.before_text = page.simple_text = page.pdf = None
        page.images = []
    return page


async def prepare_pages(
    urls: list[str],
    level: WebLevelConfig,
    rules: WebFetchConfig,
    image_params: ImageConfig,
    tier: Tier,
    runner: JobRunner,
) -> list[WebPage]:
    """All pages at once, returned in the order of `urls`."""
    settings = _Settings(level, rules, image_params, tier, runner)
    return list(await asyncio.gather(*(_prepare(url, settings) for url in urls)))
