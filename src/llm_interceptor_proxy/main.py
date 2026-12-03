"""The FastAPI app: startup and shutdown, routes and the 404 handler.

JS analogy: an Express `server.ts`, or the Route Handlers of a Next.js app.
"""

import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from llm_interceptor_proxy.cache_advice import PrefixHistory
from llm_interceptor_proxy.debug.routes import router as debug_router
from llm_interceptor_proxy.job_process import JobRunner
from llm_interceptor_proxy.page_memory import PageMemory
from llm_interceptor_proxy.pipeline import handle_messages
from llm_interceptor_proxy.policy import HeaderError, build_policy, load_config
from llm_interceptor_proxy.providers.anthropic import AnthropicAdapter, error_response
from llm_interceptor_proxy.settings import load_settings
from llm_interceptor_proxy.storage import Storage

VERSION = version("llm-interceptor-proxy")

# This computer's own names, each with an optional port.
_LOCAL_HOST = re.compile(r"(127\.0\.0\.1|localhost|\[::1\])(:[0-9]{1,5})?", re.IGNORECASE)


class LocalHostOnly:
    """Rejects any request addressed to a host name other than this computer's.

    A website can point its own domain at 127.0.0.1 (DNS rebinding), but the browser still
    sends that domain in the Host header. This is plain ASGI middleware, which only looks at
    the request and leaves streaming and disconnect handling untouched.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            host = Headers(scope=scope).get("host", "")
            if not _LOCAL_HOST.fullmatch(host):
                rejection = error_response(
                    400, "invalid_request_error", "Host: only local host names are allowed"
                )
                await rejection(scope, receive, send)
                return
        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Code before `yield` runs once at startup; leaving the `async with` runs at shutdown.
    settings = load_settings()
    config = load_config()
    timeout = httpx.Timeout(connect=10, read=600, write=60, pool=10)
    async with httpx.AsyncClient(timeout=timeout) as client:
        app.state.config = config
        app.state.storage = Storage()  # logs/ and debug/ in the folder the server runs from
        app.state.job_runner = JobRunner()  # shared, so the process limit covers all requests
        app.state.prefix_history = PrefixHistory()  # hashes and times only, lost on restart
        # Pages added to messages, for later turns. JSON files, kept across restarts.
        app.state.page_memory = PageMemory(Path("cache") / "web", config.web.page_memory_s)
        app.state.adapter = AnthropicAdapter(
            client,
            api_key=settings.proxy_anthropic_key.get_secret_value(),
            base_url=config.general.upstream_base_url,
            default_version=config.general.default_anthropic_version,
        )
        yield


# Switch off FastAPI's built-in pages and redirects: unlisted routes must be 404.
app = FastAPI(
    lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False
)
app.add_middleware(LocalHostOnly)  # covers every route, including ones added later
app.include_router(debug_router)


@app.exception_handler(StarletteHTTPException)
async def handle_http_error(request: Request, error: StarletteHTTPException) -> Response:
    # 405 means "known path, wrong method". The proxy reports that as 404 too.
    if error.status_code in (404, 405):
        return error_response(404, "not_found_error", "Route not supported by proxy")
    return await http_exception_handler(request, error)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": VERSION}


def _reject_constant(name: str) -> None:
    # Python accepts NaN and Infinity, but they are not valid JSON.
    raise ValueError(name)


def _parse_body(raw: bytes) -> dict | None:
    try:
        body = json.loads(raw, parse_constant=_reject_constant)
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


@app.post("/v1/messages")
async def messages(request: Request) -> Response:
    # A header sent twice means the same as one comma-separated header.
    headers = {name: ",".join(request.headers.getlist(name)) for name in request.headers.keys()}
    try:
        policy = build_policy(headers, request.app.state.config)
    except HeaderError as error:
        return error_response(400, "invalid_request_error", str(error))

    # A web page can send other content types to this proxy without any browser check. For
    # JSON, the browser first asks permission (a CORS preflight), which the proxy never gives.
    media_type = headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type != "application/json":
        return error_response(
            400, "invalid_request_error", "Content-Type: must be application/json"
        )

    body = _parse_body(await request.body())
    if body is None:
        return error_response(400, "invalid_request_error", "Request body is not valid JSON")

    state = request.app.state
    return await handle_messages(
        body,
        headers,
        policy,
        state.adapter,
        state.config,
        state.storage,
        state.job_runner,
        state.prefix_history,
        state.page_memory,
    )
