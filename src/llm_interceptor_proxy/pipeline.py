"""Runs one request from start to finish: count, then forward or stop, then record.

JS analogy: the service function a Route Handler calls once its input has been validated.
"""

import asyncio
import copy
import json
import logging
import time
from datetime import datetime

from starlette.responses import JSONResponse, Response

from llm_interceptor_proxy.models import RequestRecord
from llm_interceptor_proxy.policy import AppConfig, EffectivePolicy
from llm_interceptor_proxy.providers.anthropic import (
    AnthropicAdapter,
    UpstreamStream,
    UpstreamUnreachable,
    read_input_tokens,
)
from llm_interceptor_proxy.storage import Storage, new_request_id

logger = logging.getLogger("uvicorn.error")  # shows up in the `make dev` terminal

# Fixed by the spec: the debug viewer (Step 3) is only reachable on this computer.
_DEBUG_BASE_URL = "http://127.0.0.1:8000/_debug"


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _header_value(value: float | None) -> str:
    return "unknown" if value is None else str(value)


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
    record: RequestRecord, storage: Storage, config: AppConfig, original: dict, working: dict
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
        storage.write_artifacts(record.request_id, original, working, decisions)
    except Exception as error:
        logger.warning("%s: could not write debug files: %r", record.request_id, error)


async def handle_messages(
    body: dict,
    headers: dict,
    policy: EffectivePolicy,
    adapter: AnthropicAdapter,
    config: AppConfig,
    storage: Storage,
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
        # No optimizers exist yet, so optimizing takes no time.
        timings_ms={"optimize_ms": 0.0, "count_ms": None, "upstream_ms": None},
        decisions=[],
        errors=[],
    )

    if config.general.count_tokens:
        started = time.perf_counter()
        await _count(record, policy, adapter, baseline, working, headers)
        record.timings_ms["count_ms"] = _elapsed_ms(started)

    # The money guard: count-only returns here, before any code that can call /v1/messages.
    if policy.count_only:
        _save(record, storage, config, original, working)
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
        _save(record, storage, config, original, working)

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
