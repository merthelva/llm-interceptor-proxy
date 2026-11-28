"""Runs one request from start to finish: optimize, count, forward or stop, then record.

JS analogy: the service function a Route Handler calls once its input has been validated.
"""

import asyncio
import base64
import copy
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime

from PIL import UnidentifiedImageError
from starlette.responses import JSONResponse, Response

from llm_interceptor_proxy.models import AttachmentDecision, Metrics, RequestRecord
from llm_interceptor_proxy.optimizers.image import ImageResult, optimize_image
from llm_interceptor_proxy.optimizers.pdf import analyze_pdf, build_output, count_new_images
from llm_interceptor_proxy.pdf_process import PdfJobError, PdfRunner, TimeBudget
from llm_interceptor_proxy.policy import AppConfig, EffectivePolicy, ImageConfig
from llm_interceptor_proxy.providers.anthropic import (
    AnthropicAdapter,
    UpstreamStream,
    UpstreamUnreachable,
    read_input_tokens,
)
from llm_interceptor_proxy.providers.base import AttachmentRef, ImagePart, attachment_id
from llm_interceptor_proxy.storage import (
    Storage,
    new_request_id,
    optimized_artifact,
    original_artifact,
    page_artifact,
    pdf_image_artifact,
)
from llm_interceptor_proxy.tokens import Tier, model_tier

_MAX_REASON_LENGTH = 300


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
    runner: PdfRunner,
) -> AttachmentDecision:
    """Replace one PDF with text and pictures. Whatever goes wrong, the PDF stays as sent."""
    assert policy.pdf is not None and policy.image is not None  # only level "off" has none
    name = attachment_id(ref.path)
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
        budget = TimeBudget(policy.pdf_rules.time_limit_s)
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
    except PdfJobError as error:  # its message already says what happened
        return decision("error", str(error))
    except Exception as error:  # a request never fails because of an optimizer
        return decision("error", _error_reason(error))


async def _optimize(
    record: RequestRecord,
    policy: EffectivePolicy,
    adapter: AnthropicAdapter,
    config: AppConfig,
    working: dict,
    runner: PdfRunner,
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


def _proxy_headers(record: RequestRecord) -> dict[str, str]:
    before = None if record.tokens_before_estimated else record.tokens_before
    return {
        "X-Proxy-Request-Id": record.request_id,
        "X-Proxy-Tokens-Before": _header_value(before),
        "X-Proxy-Tokens-After": _header_value(record.tokens_after),
        "X-Proxy-Saved-Pct": _header_value(record.saved_pct),
        "X-Proxy-Debug-Url": f"{_DEBUG_BASE_URL}/{record.request_id}",
    }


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


async def handle_messages(
    body: dict,
    headers: dict,
    policy: EffectivePolicy,
    adapter: AnthropicAdapter,
    config: AppConfig,
    storage: Storage,
    runner: PdfRunner,
) -> Response:
    """`headers` must have lower-case names. `policy` and `body` are already validated."""
    original = copy.deepcopy(body)  # exactly what the client sent
    baseline = copy.deepcopy(body)  # what "Before" is measured on
    working = body  # what optimizers will change, and what gets forwarded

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
    record.timings_ms["optimize_ms"] = _elapsed_ms(started)

    if config.general.count_tokens:
        started = time.perf_counter()
        await _count(record, policy, adapter, baseline, working, headers)
        record.timings_ms["count_ms"] = _elapsed_ms(started)

    # The money guard: count-only returns here, before any code that can call /v1/messages.
    if policy.count_only:
        _save(record, storage, config, original, working, outputs)
        url = f"{_DEBUG_BASE_URL}/{record.request_id}"
        return JSONResponse(
            {
                "proxy_count_only": True,
                "request_id": record.request_id,
                "tokens_before": record.tokens_before,
                "tokens_after": record.tokens_after,
                "tokens_before_estimated": record.tokens_before_estimated,
                "saved_tokens": record.saved_tokens,
                "saved_pct": record.saved_pct,
                "debug_url": url,
            },
            headers=_proxy_headers(record),
        )

    started = time.perf_counter()
    response = await adapter.forward(working, headers, stream=record.stream)
    response.headers.update(_proxy_headers(record))

    def finish() -> None:
        record.timings_ms["upstream_ms"] = _elapsed_ms(started)
        _save(record, storage, config, original, working, outputs)

    if isinstance(response, UpstreamStream):
        record.upstream_status = response.status_code
        stream = response

        def finish_stream() -> None:
            record.actual_input_tokens = stream.input_tokens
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
        record.actual_input_tokens = read_input_tokens(payload)
        finish()
    return response
