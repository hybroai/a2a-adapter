"""Wrap the SDK's routes: keep wire payloads out of diagnostics, follow JSON-RPC where it does not.

The payloads are kept out before adapter dispatch too. The JSON-RPC rules are that
a notification gets no reply, and that 0.3 method names do not exist in A2A 1.x.
"""

import json
import logging
from collections.abc import AsyncIterator, Callable
from contextvars import ContextVar
from typing import Any

from a2a.compat.v0_3.jsonrpc_adapter import JSONRPC03Adapter
from a2a.server.routes.jsonrpc_dispatcher import JsonRpcDispatcher
from google.protobuf.json_format import ParseError
from packaging.version import InvalidVersion, Version
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import BaseRoute, Route, request_response
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

# These loggers include request bodies, validation errors and their tracebacks.
DISPATCHER_LOGGERS = {
    "a2a.compat.v0_3.jsonrpc_adapter",
    "a2a.compat.v0_3.rest_adapter",
    "a2a.server.routes.jsonrpc_dispatcher",
    "a2a.server.routes.jsonrpc_routes",
    "a2a.server.routes.rest_dispatcher",
    "a2a.server.routes.rest_routes",
    "a2a.utils.error_handlers",
    "a2a.server.request_handlers.request_handler",
}
# SDK workers also log protobuf tasks (including history), queued events and
# encoded SSE chunks. A filter on a parent logger would not see these records.
_PAYLOAD_LOGGERS = {
    "a2a.server.agent_execution.active_task",
    "a2a.server.events.event_queue_v2",
    "a2a.server.events.event_consumer",
    "a2a.server.request_handlers.default_request_handler",
    "a2a.server.request_handlers.default_request_handler_v2",
    "sse_starlette.sse",
}
_in_app = ContextVar("a2a_adapter_sdk_request", default=False)


def _safe_record(record: logging.LogRecord) -> bool:
    if not _in_app.get():
        return True
    if record.exc_info or record.exc_text:
        return False
    if record.name in DISPATCHER_LOGGERS:
        return not record.args
    # Keep scalar diagnostics (stage, task id, state), never format payload
    # objects just to decide whether they are safe to log.
    return not record.args or (
        isinstance(record.args, tuple)
        and all(isinstance(arg, (str, int, float, type(None))) for arg in record.args)
    )


class SDKLogScope:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        for name in DISPATCHER_LOGGERS | _PAYLOAD_LOGGERS:
            # addFilter deduplicates by identity, including across apps.
            logging.getLogger(name).addFilter(_safe_record)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        token = _in_app.set(True)
        try:
            await self.app(scope, receive, send)
        finally:
            _in_app.reset(token)


_FILE_FIELDS = {
    "raw",
    "file",
    "filename",
    "bytes",
    "fileWithBytes",
    "file_with_bytes",
    "fileWithUri",
    "file_with_uri",
}


def has_attachment(value: Any, *, part: bool = False) -> bool:
    """Recognize current and legacy wire fields even in malformed parts or history."""
    if isinstance(value, dict):
        if not _FILE_FIELDS.isdisjoint(value) or (part and "url" in value):
            return True
        for key, child in value.items():
            if has_attachment(child, part=key == "parts"):
                return True
    elif isinstance(value, list):
        for child in value:
            if has_attachment(child, part=part):
                return True
    return False


_RPC_ERRORS = {
    -32700: "Parse error",
    -32600: "Invalid Request",
    -32602: "Invalid params",
    -32603: "Internal error",
}


def _own_message(error: dict) -> bool:
    """Whether a handler wrote the text; a parse error lists the bad fields as metadata."""
    details = error.get("data")
    if details is None:
        return True
    return (
        error["code"] in (-32600, -32602)
        and isinstance(details, list)
        and not any(detail.get("metadata") for detail in details)
    )


def _rpc_error(data: dict, *, attachment: bool) -> bool:
    error = data.get("error")
    if not isinstance(error, dict) or error.get("code") not in _RPC_ERRORS:
        return False
    # Parsing errors include str(exception) as data; the 0.3 converter can
    # instead put it in the message. Do not rewrite unrelated handler errors.
    if not attachment and _own_message(error):
        return False
    code = error["code"]
    data["error"] = {"code": code, "message": _RPC_ERRORS[code]}
    return True


async def _legacy_events(events: AsyncIterator, *, rpc: bool) -> AsyncIterator:
    # The 0.3 SDK defers conversion until *after* sending the SSE headers.
    # It emits JSON-RPC errors as ordinary data events, but raises REST errors
    # that come after them out of the iterator (into the ASGI server's traceback).
    try:
        async for event in events:
            if rpc and isinstance(event, dict) and isinstance(text := event.get("data"), str):
                if '"error":' in text and '"result":' not in text:
                    data = json.loads(text)
                    if isinstance(data, dict) and _rpc_error(data, attachment=True):
                        event = {**event, "data": json.dumps(data)}
            yield event
    except (ParseError, ValueError):
        yield {
            "event": "error",
            "data": json.dumps({"error": {"code": 400, "message": "Invalid request"}}),
        }


def _rpc_failure(response: Response) -> dict | None:
    """The JSON-RPC envelope of a response that is an error."""
    if not isinstance(response, JSONResponse):
        return None
    # Success envelopes start with a result key. Do not reparse
    # artifacts or task history, even if they contain error keys.
    raw = response.body
    result = raw.find(b'"result":')
    if raw.find(b'"error":', 0, result if result >= 0 else len(raw)) < 0:
        return None
    return json.loads(raw)


def _is_1x(request: Request) -> bool:
    """Whether the client speaks A2A 1.x, by the SDK's own reading of the header."""
    try:
        return Version(request.headers.get("A2A-Version", "")).major == 1
    except InvalidVersion:
        return False


def _private_endpoint(route: Route) -> Callable:
    rpc = route.path == "/"

    async def dispatch(request: Request) -> Response:
        body = None
        notification = False
        if rpc:
            # Starlette caches this object for the dispatcher. Intercept bad
            # JSON here: SDK 1.x prints a traceback directly to stderr.
            try:
                body = await request.json()
            except (ValueError, RecursionError):
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    }
                )
            method = body.get("method") if isinstance(body, dict) else None
            if isinstance(method, str):
                v03_name = method in JSONRPC03Adapter.METHOD_TO_MODEL
                if v03_name and _is_1x(request):
                    # The SDK tries 0.3 names first, whatever the version, and then
                    # answers "Invalid params" or "Internal error". It answers a
                    # name that does not exist with "Method not found".
                    body["method"] = "UnknownMethod"
                    v03_name = False
                # The SDK cannot run a 0.3 request without an id: its error is the answer.
                notification = not v03_name and "id" not in body and body.get("jsonrpc") == "2.0"
        response = await route.endpoint(request)
        if notification:
            if failure := _rpc_failure(response):
                # Nobody else hears of it. The client wrote the method's name.
                known = method in JsonRpcDispatcher.METHOD_TO_MODEL
                logger.warning(
                    "A JSON-RPC notification failed: %s, code %s",
                    method if known else "unknown method",
                    failure["error"]["code"],
                )
            # A run goes on without a reader, so a stream is dropped unread.
            return Response(status_code=204)
        if isinstance(response, JSONResponse):
            if rpc:
                failure = _rpc_failure(response)
                if failure and _rpc_error(failure, attachment=has_attachment(body)):
                    return JSONResponse(failure, status_code=response.status_code)
            elif response.status_code == 400:
                data = json.loads(response.body)
                error = data.get("error", {})
                details = error.get("details", [])
                if not details or details[0].get("reason") == "INVALID_REQUEST":
                    error["message"] = "Invalid request"
                    error.pop("details", None)
                    return JSONResponse(
                        data, status_code=response.status_code, media_type=response.media_type
                    )
        elif route.path == "/v1/message:stream" or (
            rpc
            and isinstance(body, dict)
            and body.get("method") == "message/stream"
            and has_attachment(body)
        ):
            response.body_iterator = _legacy_events(response.body_iterator, rpc=rpc)
        return response

    return dispatch


def protect_sdk_routes(routes: list[BaseRoute]) -> None:
    """Wrap the SDK's Starlette endpoints before responses reach ASGI or the rail."""
    for route in routes:
        if isinstance(route, Route) and route.methods and "POST" in route.methods:
            # Tenant mounts reuse the same Route objects as the base REST paths.
            route.app = request_response(_private_endpoint(route))
