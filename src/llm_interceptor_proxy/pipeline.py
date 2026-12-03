"""Runs one request from start to finish: optimize, count, forward or stop, then record.

JS analogy: the service function a Route Handler calls once its input has been validated.
"""

import asyncio
import base64
import copy
import itertools
import json
import logging
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime

from PIL import UnidentifiedImageError
from starlette.responses import JSONResponse, Response

from llm_interceptor_proxy.cache_advice import PrefixHistory
from llm_interceptor_proxy.cache_lookback import find_cache_warning
from llm_interceptor_proxy.job_process import Budget, JobError, JobRunner
from llm_interceptor_proxy.models import AttachmentDecision, Metrics, RequestRecord
from llm_interceptor_proxy.optimizers.image import ImageResult, optimize_image
from llm_interceptor_proxy.optimizers.pdf import analyze_pdf, build_output, count_new_images
from llm_interceptor_proxy.optimizers.web import (
    CHARS_PER_TOKEN,
    WebPage,
    find_urls,
    prepare_pages,
    wrapper_attribute,
)
from llm_interceptor_proxy.page_memory import PageMemory, SavedPages, memory_key
from llm_interceptor_proxy.policy import AppConfig, EffectivePolicy, ImageConfig
from llm_interceptor_proxy.providers.anthropic import (
    AnthropicAdapter,
    InputUsage,
    UpstreamStream,
    UpstreamUnreachable,
    read_input_usage,
    read_server_tool_use,
    read_stop_reason,
)
from llm_interceptor_proxy.providers.base import (
    AttachmentRef,
    ImagePart,
    Part,
    TextPart,
    attachment_id,
)
from llm_interceptor_proxy.storage import (
    Storage,
    new_request_id,
    optimized_artifact,
    original_artifact,
    page_artifact,
    pdf_image_artifact,
    web_image_artifact,
    web_markdown_artifact,
    web_source_artifact,
)
from llm_interceptor_proxy.tokens import Tier, model_tier

_MAX_REASON_LENGTH = 300
# Reasons from the PDF optimizer for a PDF that the API would not accept either.
_UNUSABLE_PDF_REASONS = ("encrypted PDF", "too many pages", "PDF has no pages")
_PDF_TIMED_OUT = "PDF processing timed out"


@dataclass
class Outputs:
    """What the optimizers made, kept so it can be saved as debug files."""

    images: dict[str, bytes] = field(default_factory=dict)  # by file path in the debug folder
    texts: dict[str, str] = field(default_factory=dict)  # by file path in the debug folder


logger = logging.getLogger("uvicorn.error")  # shows up in the `make dev` terminal

# Fixed by the spec: the debug viewer (Step 3) is only reachable on this computer.
_DEBUG_BASE_URL = "http://127.0.0.1:8000/_debug"


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _header_value(value: float | None) -> str:
    return "unknown" if value is None else str(value)


@dataclass
class _ImageRun:
    """What stays the same for every image in one request."""

    adapter: AnthropicAdapter
    params: ImageConfig
    tier: Tier
    save_files: bool
    outputs: Outputs


def _image_metrics(result: ImageResult, original_length: int) -> tuple[Metrics, Metrics]:
    before = Metrics(
        bytes=original_length,
        width=result.before_width,
        height=result.before_height,
        est_tokens=result.before_est_tokens,
    )
    after = Metrics(
        bytes=result.bytes_len,
        width=result.width,
        height=result.height,
        est_tokens=result.est_tokens,
    )
    return before, after


async def _optimize_one(run: _ImageRun, working: dict, ref: AttachmentRef) -> AttachmentDecision:
    """Optimize one image. Whatever goes wrong, the original stays and the request goes on."""
    name = attachment_id(ref.path)
    source = ref.block["source"]
    original = original_artifact(name, source.get("media_type"))

    def unchanged(action: str, reason: str) -> AttachmentDecision:
        return AttachmentDecision.model_validate(
            {
                "id": name,
                "kind": "image",
                "action": action,
                "reason": reason,
                "before": Metrics(),
                "after": Metrics(),
                "artifacts": [original] if run.save_files else [],
            }
        )

    try:
        keep = run.adapter.keep_original_reason(working, ref)
        if keep:
            return unchanged("skipped", keep)
        data = base64.b64decode(source["data"], validate=True)
        # In a separate thread, so image work does not pause other requests' streams.
        result = await asyncio.to_thread(
            optimize_image, data, source.get("media_type"), run.params, run.tier
        )
        before, after = _image_metrics(result, len(data))
        artifacts = [original]
        if result.action == "optimized":
            part = ImagePart(result.data, result.media_type)
            run.adapter.replace_attachment(working, ref, [part])
            run.outputs.images[optimized_artifact(name, part.media_type)] = part.data
            artifacts.append(optimized_artifact(name, part.media_type))
        return AttachmentDecision(
            id=name,
            kind="image",
            action=result.action,
            reason=result.reason,
            before=before,
            after=after,
            details={"steps": result.steps, "tier": run.tier},
            artifacts=artifacts if run.save_files else [],
        )
    except UnidentifiedImageError:  # its own message only shows a memory address
        return unchanged("error", "not a readable JPEG, PNG, GIF or WebP image")
    except Exception as error:  # a request never fails because of an optimizer
        return unchanged("error", _error_reason(error))


def _error_reason(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"[:_MAX_REASON_LENGTH]


async def _optimize_pdf(
    policy: EffectivePolicy,
    adapter: AnthropicAdapter,
    tier: Tier,
    save_files: bool,
    outputs: Outputs,
    body: dict,
    ref: AttachmentRef,
    runner: JobRunner,
    name: str | None = None,
) -> AttachmentDecision:
    """Replace one PDF with text and pictures. Whatever goes wrong, the PDF stays as sent."""
    assert policy.pdf is not None and policy.image is not None  # only level "off" has none
    name = name or attachment_id(ref.path)  # a downloaded PDF is named after its link
    source = ref.block["source"]
    original = original_artifact(name, source.get("media_type"))
    size: int | None = None

    def decision(
        action: str,
        reason: str,
        pages: int | None = None,
        details: dict | None = None,
        files: list[str] | None = None,
        estimate: int | None = None,
        after: Metrics | None = None,
    ) -> AttachmentDecision:
        return AttachmentDecision.model_validate(
            {
                "id": name,
                "kind": "pdf",
                "action": action,
                "reason": reason,
                "before": Metrics(bytes=size, pages=pages, est_tokens=estimate),
                "after": after or Metrics(),
                "details": details or {},
                "artifacts": [original, *(files or [])] if save_files else [],
            }
        )

    try:
        if policy.pdf.mode == "passthrough":
            return decision("passthrough", "PDF mode is passthrough")
        keep = adapter.keep_original_reason(body, ref)
        if keep:
            return decision("passthrough", keep)
        data = base64.b64decode(source["data"], validate=True)
        size = len(data)
        # In a separate process, which is stopped if this PDF takes too long. Reading and
        # building share one time limit.
        budget = Budget(policy.pdf_rules.time_limit_s)
        analysis = await runner.run(
            budget,
            analyze_pdf,
            data,
            policy.pdf_rules,
            policy.pdf.mode,
            policy.pdf.complex_page_strategy,
        )
        if analysis.skip_reason:
            return decision("passthrough", analysis.skip_reason, analysis.page_count)
        mode, strategy = policy.pdf.mode, policy.pdf.complex_page_strategy
        pages, texts = [], {}
        for page in analysis.pages:
            entry = asdict(page)
            markdown = entry.pop("markdown")  # goes into a file, not into the log
            entry["class"] = entry.pop("page_class")
            entry["artifacts"] = []
            if save_files:
                path = page_artifact(name, page.page)
                texts[path] = markdown
                entry["artifacts"].append(path)
            pages.append(entry)
        details: dict = {
            "mode": mode,
            "pages": pages,
            "ignored_forced_pages": analysis.ignored_forced_pages,
        }
        files = list(texts)

        if analysis.keep_reason:  # the page details and texts are kept, to be looked at
            outputs.texts.update(texts)
            return decision(
                "passthrough", analysis.keep_reason, analysis.page_count, details, files
            )

        # Checked before drawing: there is no point making pictures that cannot be sent.
        limit = adapter.image_limit_reason(body, count_new_images(analysis, mode, strategy))
        if limit:
            outputs.texts.update(texts)
            return decision("passthrough", limit, analysis.page_count, details, files)

        title, context = ref.block.get("title"), ref.block.get("context")
        built = await runner.run(
            budget,
            build_output,
            data,
            analysis,
            policy.pdf_rules,
            mode,
            strategy,
            policy.image,
            tier,
            title if isinstance(title, str) and title else "document.pdf",
            context if isinstance(context, str) else None,
        )
        images = {}
        if save_files:
            for picture in built.pictures:
                path = pdf_image_artifact(name, picture.filename)
                images[path] = picture.image.data
                pages[picture.page - 1]["artifacts"].append(path)
                files.append(path)
        details["estimate"] = {"before": built.estimate_before, "after": built.estimate_after}

        if built.has_gain:
            # The only line that changes the request. Everything above can fail safely.
            adapter.replace_attachment(body, ref, built.parts)
            action = "optimized"
            reason = f"{mode}: {built.pages_kept} of {analysis.page_count} pages kept"
            after = Metrics(
                bytes=built.bytes_after,
                pages=built.pages_kept,
                est_tokens=built.estimate_after,
            )
        else:
            action, reason, after = "passthrough", "no estimated gain", None
        outputs.texts.update(texts)
        outputs.images.update(images)
        return decision(
            action,
            reason,
            analysis.page_count,
            details,
            files,
            estimate=built.estimate_before,
            after=after,
        )
    except JobError as error:  # its message already says what happened
        return decision("error", str(error))
    except Exception as error:  # a request never fails because of an optimizer
        return decision("error", _error_reason(error))


async def _optimize(
    record: RequestRecord,
    policy: EffectivePolicy,
    adapter: AnthropicAdapter,
    config: AppConfig,
    working: dict,
    runner: JobRunner,
) -> Outputs:
    """Change `working` in place and record a decision for each attachment looked at."""
    outputs = Outputs()
    if policy.image is None:  # level "off"
        return outputs
    for item in adapter.find_skipped(working):
        record.decisions.append(
            AttachmentDecision(
                id=attachment_id(item.path),
                kind=item.kind,
                action="skipped",
                reason=item.reason,
                before=Metrics(),
                after=Metrics(),
            )
        )
    run = _ImageRun(
        adapter, policy.image, model_tier(record.model), config.general.debug_artifacts, outputs
    )
    refs = adapter.find_attachments(working)
    done: dict[tuple[int, ...], AttachmentDecision] = {}
    # Images first: each is swapped for exactly one image, so nothing moves. It also means the
    # image limits below are checked against the images as they will be sent.
    for ref in refs:
        if ref.kind == "image":
            done[ref.path] = await _optimize_one(run, working, ref)
    # Then PDFs, last one first: a PDF turns into several blocks, which moves everything after
    # it. Going backwards, whatever moves has already been handled.
    for ref in reversed(refs):
        if ref.kind == "pdf":
            done[ref.path] = await _optimize_pdf(
                policy, adapter, run.tier, run.save_files, outputs, working, ref, runner
            )
    record.decisions.extend(done[ref.path] for ref in refs)  # in the order they were sent
    return outputs


@dataclass
class _SimpleVersion:
    """A third copy of the request, holding each web page as plain whole-page Markdown.

    It is only ever counted. If any linked page is missing from it, it is not counted at all:
    a number for part of the pages would make the comparison look better or worse than it is.
    """

    body: dict
    pages: int = 0
    problems: list[str] = field(default_factory=list)

    def unusable_because(self) -> str | None:
        if self.problems:
            return "; ".join(self.problems)[:_MAX_REASON_LENGTH]
        return None if self.pages else "no web page was added to this request"


def _web_decision(
    web_id: str, page: WebPage, after: Metrics, artifacts: list[str]
) -> AttachmentDecision:
    before = Metrics(bytes=page.body_bytes)
    if page.before_text is not None:
        before.est_tokens = round(len(page.before_text) / CHARS_PER_TOKEN)
    return AttachmentDecision.model_validate(
        {
            "id": web_id,
            "kind": "web",
            "action": page.action,
            "reason": page.reason,
            "before": before,
            "after": after,
            "details": {"url": page.url, **page.details},
            "artifacts": artifacts,
        }
    )


def _add_text_page(
    adapter: AnthropicAdapter,
    web_id: str,
    page: WebPage,
    save_files: bool,
    outputs: Outputs,
    baseline: dict,
    working: dict,
    simple: _SimpleVersion | None,
    index: int | None = None,
) -> AttachmentDecision:
    assert page.sent_text is not None and page.before_text is not None
    images = page.images
    # Checked against everything already in the request. The text still goes without them.
    limit = adapter.image_limit_reason(working, len(images))
    if limit:
        images = []
        page.details["images_left_out"] = limit
    parts: list[Part] = [TextPart(page.sent_text)]
    parts += [ImagePart(image.result.data, image.result.media_type) for image in images]

    artifacts: list[str] = []
    if save_files:
        source, markdown = web_source_artifact(web_id), web_markdown_artifact(web_id)
        outputs.texts[source] = page.before_text
        outputs.texts[markdown] = page.markdown
        artifacts = [source, markdown]
    listed = []
    for number, image in enumerate(images, start=1):
        result = image.result
        entry = {
            "url": image.url,
            "width": result.width,
            "height": result.height,
            "est_tokens": result.est_tokens,
        }
        if save_files:
            path = web_image_artifact(web_id, number, result.media_type)
            outputs.images[path] = result.data
            artifacts.append(path)
            entry["file"] = path
        listed.append(entry)
    page.details["images"] = listed

    after = Metrics(
        bytes=len(page.sent_text.encode("utf-8", errors="replace"))
        + sum(image.result.bytes_len for image in images),
        est_tokens=round(len(page.sent_text) / CHARS_PER_TOKEN)
        + sum(image.result.est_tokens for image in images),
    )
    # Both or neither: a page only in "Before" would look like a saving.
    adapter.append_to_user_message(baseline, index, [TextPart(page.before_text)])
    adapter.append_to_user_message(working, index, parts)
    if simple is not None:
        if page.simple_text is None:
            simple.problems.append(f"{web_id}: the whole page could not be converted")
        else:
            adapter.append_to_user_message(simple.body, index, [TextPart(page.simple_text)])
            simple.pages += 1
    return _web_decision(web_id, page, after, artifacts)


async def _add_pdf_page(
    policy: EffectivePolicy,
    adapter: AnthropicAdapter,
    tier: Tier,
    web_id: str,
    page: WebPage,
    save_files: bool,
    outputs: Outputs,
    baseline: dict,
    working: dict,
    runner: JobRunner,
    index: int | None = None,
) -> list[AttachmentDecision]:
    """A downloaded PDF goes in as a document block, then through the PDF optimizer."""
    assert page.pdf is not None
    title = wrapper_attribute(page.url)  # the PDF optimizer puts the title between quotes
    # Tried on a copy first, so that nothing is added if the PDF turns out to be unusable.
    trial = {"messages": copy.deepcopy(working["messages"])}
    ref = adapter.append_pdf(trial, page.pdf, title, index)
    decision = await _optimize_pdf(
        policy, adapter, tier, save_files, outputs, trial, ref, runner, name=web_id
    )
    # The API is expected to reject a broken, encrypted or too long PDF, and with it the
    # user's whole request. A PDF that only ran out of time is sent as it is.
    rejected = decision.action == "passthrough" and decision.reason in _UNUSABLE_PDF_REASONS
    failed = decision.action == "error" and not decision.reason.startswith(_PDF_TIMED_OUT)
    if rejected or failed:
        page.action, page.reason = "error", f"PDF left out: {decision.reason}"
        return [_web_decision(web_id, page, Metrics(), [])]
    if save_files:
        outputs.images[original_artifact(web_id, "application/pdf")] = page.pdf
    adapter.append_pdf(baseline, page.pdf, title, index)  # both or neither
    working["messages"] = trial["messages"]
    return [_web_decision(web_id, page, Metrics(), []), decision]


def _blocks_after(before: object, after: object) -> list[dict]:
    """The blocks a step put at the end of a message's content. A text-only message becomes a
    list holding that text first, exactly as `append_*` does it."""
    if not isinstance(after, list):
        return []
    if isinstance(before, str):
        kept = 1 if before else 0
    else:
        kept = len(before) if isinstance(before, list) else 0
    return copy.deepcopy(after[kept:])


def _content(body: dict, index: int) -> object:
    return body["messages"][index].get("content")


class _Added:
    """Remembers a message's content in each copy of the request before pages are added."""

    def __init__(self, index: int, baseline: dict, working: dict, simple: _SimpleVersion | None):
        self.index = index
        self._bodies = {"working": working, "baseline": baseline}
        if simple is not None:
            self._bodies["simple"] = simple.body
        self._before = {name: copy.deepcopy(_content(b, index)) for name, b in self._bodies.items()}

    def saved(self, urls: list[str]) -> SavedPages | None:
        added = {
            name: _blocks_after(self._before[name], _content(body, self.index))
            for name, body in self._bodies.items()
        }
        if not added["working"]:
            return None
        return SavedPages(urls, added["working"], added["baseline"], added.get("simple"))


def _memory_settings(policy: EffectivePolicy, config: AppConfig, tier: Tier) -> dict:
    """Everything that shapes an added page. A change to any of it means a new entry."""
    assert policy.web is not None and policy.image is not None
    fetch = config.web.model_dump(mode="json", exclude={"page_memory_s"})
    return {
        "web": policy.web.model_dump(mode="json", exclude={"max_earlier_pages"}),
        "image": policy.image.model_dump(mode="json"),
        "fetch": fetch,
        "tier": tier,
    }


def _skipped(web_id: str, url: str, reason: str, index: int) -> AttachmentDecision:
    return AttachmentDecision.model_validate(
        {
            "id": web_id,
            "kind": "web",
            "action": "skipped",
            "reason": reason,
            "before": Metrics(),
            "after": Metrics(),
            "details": {"url": url, "message_index": index},
            "artifacts": [],
        }
    )


async def _add_pages(
    record: RequestRecord,
    policy: EffectivePolicy,
    adapter: AnthropicAdapter,
    config: AppConfig,
    tier: Tier,
    urls: list[str],
    index: int | None,
    ids: Iterator[str],
    baseline: dict,
    working: dict,
    outputs: Outputs,
    runner: JobRunner,
    simple: _SimpleVersion | None,
) -> list[str]:
    """Fetch `urls` and add each page to one user message. Returns the links really added."""
    assert policy.web is not None and policy.image is not None
    try:
        pages = await prepare_pages(urls, policy.web, config.web, policy.image, tier, runner)
    except Exception as error:  # a request never fails because of an optimizer
        record.errors.append(f"web: {_error_reason(error)}")
        if simple is not None:
            simple.problems.append("the web step failed")
        return []
    save_files = config.general.debug_artifacts
    added: list[str] = []
    for url, page in zip(urls, pages, strict=True):
        web_id = next(ids)
        if index is not None:
            page.details["message_index"] = index
        try:
            if page.pdf is not None:
                if simple is not None:
                    simple.problems.append(f"{web_id}: a linked PDF has no simple Markdown version")
                decisions = await _add_pdf_page(
                    policy,
                    adapter,
                    tier,
                    web_id,
                    page,
                    save_files,
                    outputs,
                    baseline,
                    working,
                    runner,
                    index,
                )
                record.decisions.extend(decisions)
            elif page.sent_text is not None:
                record.decisions.append(
                    _add_text_page(
                        adapter, web_id, page, save_files, outputs, baseline, working, simple, index
                    )
                )
            else:
                if simple is not None:
                    simple.problems.append(f"{web_id}: the page added nothing")
                record.decisions.append(_web_decision(web_id, page, Metrics(), []))
            if page.action in ("optimized", "passthrough"):
                added.append(url)
        except Exception as error:
            record.errors.append(f"{web_id}: {_error_reason(error)}")
            if simple is not None:
                simple.problems.append(f"{web_id}: adding the page failed")
    return added


def _image_count(blocks: list[dict]) -> int:
    return sum(1 for block in blocks if block.get("type") == "image")


async def _add_earlier_pages(
    record: RequestRecord,
    policy: EffectivePolicy,
    adapter: AnthropicAdapter,
    config: AppConfig,
    tier: Tier,
    original: dict,
    baseline: dict,
    working: dict,
    outputs: Outputs,
    runner: JobRunner,
    simple: _SimpleVersion | None,
    memory: PageMemory | None,
    earlier: list[int],
) -> set[str]:
    """Add again the pages linked in earlier user messages, newest first, up to the limit.
    Returns the links now in the request."""
    assert policy.web is not None
    limit = policy.web.max_earlier_pages
    if limit == 0:
        return set()
    settings = _memory_settings(policy, config, tier)
    ids = (f"earlier{n}" for n in itertools.count(1))
    present: set[str] = set()
    used, full = 0, False
    for index in reversed(earlier):
        urls = find_urls(adapter.user_text(original, index), policy.web.max_urls)
        if not urls:
            continue
        if full or used + len(urls) > limit:
            full = True  # older messages are left out too, so the rule stays simple
            reason = f"over the limit of {limit} earlier pages"
            record.decisions.extend(_skipped(next(ids), url, reason, index) for url in urls)
            continue
        used += len(urls)
        key = memory_key(_content(original, index), settings)
        saved = memory.get(key) if memory is not None else None
        if saved is not None and adapter.image_limit_reason(working, _image_count(saved.working)):
            saved = None  # fetched again below, where the image limit is handled
        if saved is not None:
            adapter.append_blocks(working, index, copy.deepcopy(saved.working))
            adapter.append_blocks(baseline, index, copy.deepcopy(saved.baseline))
            if simple is not None:
                if saved.simple is None:
                    simple.problems.append("an earlier page has no simple Markdown version")
                else:
                    adapter.append_blocks(simple.body, index, copy.deepcopy(saved.simple))
                    simple.pages += len(saved.urls)
            record.decisions.append(
                AttachmentDecision.model_validate(
                    {
                        "id": next(ids),
                        "kind": "web",
                        "action": "reused",
                        "reason": "added again from the page memory",
                        "before": Metrics(),
                        "after": Metrics(),
                        "details": {"urls": saved.urls, "message_index": index},
                        "artifacts": [],
                    }
                )
            )
            present.update(saved.urls)
            continue
        watch = _Added(index, baseline, working, simple)
        added = await _add_pages(
            record,
            policy,
            adapter,
            config,
            tier,
            urls,
            index,
            ids,
            baseline,
            working,
            outputs,
            runner,
            simple,
        )
        present.update(added)
        pages = watch.saved(added)
        if memory is not None and pages is not None:
            _remember(record, memory, key, pages)
    return present


def _remember(record: RequestRecord, memory: PageMemory, key: str, pages: SavedPages) -> None:
    try:
        memory.put(key, pages)
    except Exception as error:  # the memory only saves work later: it never fails a request
        record.errors.append(f"page memory: {_error_reason(error)}")


async def _add_web(
    record: RequestRecord,
    policy: EffectivePolicy,
    adapter: AnthropicAdapter,
    config: AppConfig,
    original: dict,
    baseline: dict,
    working: dict,
    outputs: Outputs,
    runner: JobRunner,
    simple: _SimpleVersion | None,
    memory: PageMemory | None = None,
) -> None:
    """Add the pages linked in the user's messages: the latest message's links are fetched,
    and earlier messages get their pages back (see `page_memory.py`)."""
    if not policy.web_enabled or policy.web is None or policy.image is None:
        return
    tier = model_tier(record.model)
    users = adapter.user_message_indexes(working)
    if not users:
        return
    last, earlier = users[-1], users[:-1]
    try:
        present = await _add_earlier_pages(
            record,
            policy,
            adapter,
            config,
            tier,
            original,
            baseline,
            working,
            outputs,
            runner,
            simple,
            memory,
            earlier,
        )
        urls = find_urls(adapter.user_text(original, last), policy.web.max_urls)
    except Exception as error:  # a request never fails because of an optimizer
        record.errors.append(f"web: {_error_reason(error)}")
        if simple is not None:
            simple.problems.append("the web step failed")
        return
    ids = (f"web{n}" for n in itertools.count(1))
    repeated = [url for url in urls if url in present]
    for url in repeated:
        reason = "already added with an earlier message"
        record.decisions.append(_skipped(next(ids), url, reason, last))
    urls = [url for url in urls if url not in present]
    if not urls:
        return
    watch = _Added(last, baseline, working, simple)
    added = await _add_pages(
        record,
        policy,
        adapter,
        config,
        tier,
        urls,
        None,
        ids,
        baseline,
        working,
        outputs,
        runner,
        simple,
    )
    pages = watch.saved(added)
    if memory is not None and pages is not None:
        settings = _memory_settings(policy, config, tier)
        _remember(record, memory, memory_key(_content(original, last), settings), pages)


async def _count(
    record: RequestRecord,
    policy: EffectivePolicy,
    adapter: AnthropicAdapter,
    baseline: dict,
    working: dict,
    headers: dict,
) -> None:
    """Fill in the Before and After counts, and the saving when both are real."""
    if policy.level == "off":  # nothing gets optimized, so one count serves for both
        before = after = await adapter.count_tokens(baseline, headers)
    else:
        before, after = await asyncio.gather(  # both at once, like Promise.all
            adapter.count_tokens(baseline, headers), adapter.count_tokens(working, headers)
        )
    record.tokens_before, record.tokens_after = before.tokens, after.tokens
    for label, result in (("before", before), ("after", after)):
        if result.tokens is None:
            record.errors.append(f"count {label}: {result.error}")

    if before.tokens is None:
        # A rough stand-in. It counts attached files as text, so it can be hugely too high.
        record.tokens_before = round(len(json.dumps(baseline)) / 4)
        record.tokens_before_estimated = True
    elif after.tokens is not None:
        # Only two real counts are compared: an estimate would invent a saving.
        record.saved_tokens = before.tokens - after.tokens
        record.saved_pct = (
            round(record.saved_tokens / before.tokens * 100, 1) if before.tokens else 0.0
        )


async def _count_simple(
    record: RequestRecord,
    adapter: AnthropicAdapter,
    simple: _SimpleVersion,
    headers: dict,
) -> None:
    """The extra count. It gives a real number or a reason, never an estimate."""
    problem = simple.unusable_because()
    if problem:
        record.tokens_simple_note = problem
        return
    result = await adapter.count_tokens(simple.body, headers)
    record.tokens_simple = result.tokens
    if result.tokens is None:
        record.tokens_simple_note = f"count failed: {result.error}"


def _proxy_headers(record: RequestRecord) -> dict[str, str]:
    before = None if record.tokens_before_estimated else record.tokens_before
    return {
        "X-Proxy-Request-Id": record.request_id,
        "X-Proxy-Tokens-Before": _header_value(before),
        "X-Proxy-Tokens-After": _header_value(record.tokens_after),
        "X-Proxy-Saved-Pct": _header_value(record.saved_pct),
        "X-Proxy-Debug-Url": f"{_DEBUG_BASE_URL}/{record.request_id}",
    }


def _record_usage(record: RequestRecord, usage: InputUsage) -> None:
    record.actual_input_tokens = usage.total
    record.cache_creation_input_tokens = usage.cache_creation
    record.cache_read_input_tokens = usage.cache_read
    record.cache_creation_5m_input_tokens = usage.cache_creation_5m
    record.cache_creation_1h_input_tokens = usage.cache_creation_1h


def _save(
    record: RequestRecord,
    storage: Storage,
    config: AppConfig,
    original: dict,
    working: dict,
    outputs: Outputs,
) -> None:
    """Write the log line and debug files. A disk problem must not lose a paid answer."""
    try:
        storage.append_record(record)
    except Exception as error:
        logger.warning("%s: could not write the log: %r", record.request_id, error)
    if not config.general.debug_artifacts:
        return
    try:
        decisions = [decision.model_dump() for decision in record.decisions]
        storage.write_artifacts(
            record.request_id, original, working, decisions, outputs.images, outputs.texts
        )
    except Exception as error:
        logger.warning("%s: could not write debug files: %r", record.request_id, error)


def _advise(record: RequestRecord, history: PrefixHistory | None, sent: dict) -> None:
    """Add caching advice to a request that was answered. Advice only: a bug in it must never
    fail the request, and requests that never reached Anthropic cached nothing."""
    if history is None or record.count_only or record.upstream_status != 200:
        return
    try:
        record.cache_advice = history.advise(sent, record)
    except Exception as error:
        record.errors.append(f"cache advice: {_error_reason(error)}")


async def handle_messages(
    body: dict,
    headers: dict,
    policy: EffectivePolicy,
    adapter: AnthropicAdapter,
    config: AppConfig,
    storage: Storage,
    runner: JobRunner,
    history: PrefixHistory | None = None,
    memory: PageMemory | None = None,
) -> Response:
    """`headers` must have lower-case names. `policy` and `body` are already validated."""
    original = copy.deepcopy(body)  # exactly what the client sent
    baseline = copy.deepcopy(body)  # what "Before" is measured on
    working = body  # what optimizers will change, and what gets forwarded
    # Copied now, before any optimizer changes `working`. Count-only requests alone can ask.
    simple = _SimpleVersion(copy.deepcopy(body)) if policy.count_simple else None

    record = RequestRecord(
        request_id=new_request_id(),
        timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
        tag=policy.tag,
        model=adapter.model_of(body),
        stream=body.get("stream") is True,
        count_only=policy.count_only,
        policy=policy.model_dump(mode="json"),
        tokens_before=None,
        tokens_after=None,
        tokens_before_estimated=False,
        saved_tokens=None,
        saved_pct=None,
        actual_input_tokens=None,
        upstream_status=None,
        timings_ms={"optimize_ms": None, "count_ms": None, "upstream_ms": None},
        decisions=[],
        errors=[],
    )

    started = time.perf_counter()
    outputs = await _optimize(record, policy, adapter, config, working, runner)
    # After the client's own attachments, so that downloaded content can never change what
    # happens to them (it counts against the request's image limits, for example).
    await _add_web(
        record,
        policy,
        adapter,
        config,
        original,
        baseline,
        working,
        outputs,
        runner,
        simple,
        memory,
    )
    record.timings_ms["optimize_ms"] = _elapsed_ms(started)
    try:  # a warning is only advice: a bug in it must never fail the request
        record.cache_warning = find_cache_warning(original, working)
    except Exception as error:
        record.errors.append(f"cache warning: {_error_reason(error)}")

    if config.general.count_tokens:
        started = time.perf_counter()
        await _count(record, policy, adapter, baseline, working, headers)
        if simple is not None:
            await _count_simple(record, adapter, simple, headers)
        record.timings_ms["count_ms"] = _elapsed_ms(started)
    elif simple is not None:
        record.tokens_simple_note = "token counting is switched off"

    # The money guard: count-only returns here, before any code that can call /v1/messages.
    if policy.count_only:
        _save(record, storage, config, original, working, outputs)
        reply = {
            "proxy_count_only": True,
            "request_id": record.request_id,
            "tokens_before": record.tokens_before,
            "tokens_after": record.tokens_after,
            "tokens_before_estimated": record.tokens_before_estimated,
            "saved_tokens": record.saved_tokens,
            "saved_pct": record.saved_pct,
            "debug_url": f"{_DEBUG_BASE_URL}/{record.request_id}",
        }
        if simple is not None:  # without the header the reply is as it always was
            reply["tokens_simple"] = record.tokens_simple
            reply["tokens_simple_note"] = record.tokens_simple_note
        return JSONResponse(reply, headers=_proxy_headers(record))

    started = time.perf_counter()
    response = await adapter.forward(working, headers, stream=record.stream)
    response.headers.update(_proxy_headers(record))

    def finish() -> None:
        record.timings_ms["upstream_ms"] = _elapsed_ms(started)
        _advise(record, history, working)  # after the usage is known
        _save(record, storage, config, original, working, outputs)

    if isinstance(response, UpstreamStream):
        record.upstream_status = response.status_code
        stream = response

        def finish_stream() -> None:
            _record_usage(record, stream.input_usage)
            record.stop_reason = stream.stop_reason
            record.server_tool_use = stream.server_tool_use
            if stream.error:
                record.errors.append(stream.error)
            finish()

        stream.on_close = finish_stream  # the record is written when the stream ends
    elif isinstance(response, UpstreamUnreachable):
        record.errors.append(response.reason)
        finish()
    else:
        record.upstream_status = response.status_code
        try:
            payload = json.loads(bytes(response.body))
        except ValueError:
            payload = None
        _record_usage(record, read_input_usage(payload))
        record.stop_reason = read_stop_reason(payload)
        record.server_tool_use = read_server_tool_use(payload)
        finish()
    return response
