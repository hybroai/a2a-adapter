"""
Server layer: to_a2a(), serve_agent(), build_agent_card().

This module provides user-facing entry points for converting any
BaseA2AAdapter into a fully compliant A2A Protocol server.

Design rationale:
    This layer wires together the adapter, bridge (AdapterAgentExecutor),
    the SDK request handler, and a Starlette ASGI app built from the
    a2a-sdk 1.x route helpers.

Replaces: client.py (deprecated in v0.2, removed in v0.3)
"""

import asyncio
import contextlib
import hmac
import ipaddress
import logging
import os
import signal
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import asynccontextmanager
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpcore
import httpx
import uvicorn
from a2a.server.context import ServerCallContext
from a2a.server.owner_resolver import resolve_user_scope
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_jsonrpc_routes, create_rest_routes
from a2a.server.request_handlers.response_helpers import agent_card_to_dict
from a2a.server.tasks import (
    BasePushNotificationSender,
    InMemoryPushNotificationConfigStore,
    InMemoryTaskStore,
)
from a2a.server.tasks.task_store import TaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentCardSignature,
    AgentExtension,
    AgentInterface,
    AgentProvider,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
    Task,
    TaskState,
)
from a2a.utils.errors import (
    ContentTypeNotSupportedError,
    InvalidParamsError,
    PushNotificationNotSupportedError,
    UnsupportedOperationError,
)
from a2a.utils.constants import (
    AGENT_CARD_WELL_KNOWN_PATH,
    PROTOCOL_VERSION_CURRENT,
    TransportProtocol,
)
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from ._net import is_public_ip
from ._sdk_privacy import SDKLogScope, protect_sdk_routes
from .base_adapter import BaseA2AAdapter
from .executor import AdapterAgentExecutor

if TYPE_CHECKING:
    from .terminal import ActivityLog, TerminalDisplay

logger = logging.getLogger(__name__)
_STARTUP_FAILURE = 3  # uvicorn's exit code when startup fails
LEGACY_AGENT_CARD_PATH = "/.well-known/agent.json"
# Signals that stop running CLI agents at once (SIGTERM drains first).
_INTERRUPT_SIGNALS = frozenset(
    sig for sig in (signal.SIGINT, getattr(signal, "SIGHUP", None)) if sig is not None
)

# After SIGTERM: how long the server stays once only idle subscriptions are open.
_IDLE_STREAM_GRACE = 2.0

_RESOLVE_TIMEOUT = 5.0
_PUSH_URL_REJECTED = "Rejected push notification URL: only public http(s) URLs are allowed"
_MAX_FINISHED_TASKS = 1000
_MAX_FINISHED_FILE_BYTES = 256 * 1024 * 1024
_TERMINAL_STATES = frozenset(
    {
        TaskState.TASK_STATE_COMPLETED,
        TaskState.TASK_STATE_CANCELED,
        TaskState.TASK_STATE_FAILED,
        TaskState.TASK_STATE_REJECTED,
    }
)
_TASK_RUNNING = (
    "This task is still running and takes no further message. Wait for it to end, "
    "or send the message with the contextId and without a taskId."
)
_BUSY_POLL = 0.02  # seconds between two looks at whether the SDK is done with a run
_PAUSED_STATES = frozenset(
    {TaskState.TASK_STATE_INPUT_REQUIRED, TaskState.TASK_STATE_AUTH_REQUIRED}
)


async def _resolve(host: str, port: int) -> list[str]:
    """Return every address ``host`` resolves to (5 s limit)."""
    loop = asyncio.get_running_loop()
    infos = await asyncio.wait_for(loop.getaddrinfo(host, port), _RESOLVE_TIMEOUT)
    return [info[4][0] for info in infos]


async def _validate_push_url(url: str, allow_private: bool) -> None:
    """Raise ValueError unless the server may POST push notifications to ``url``.

    Without ``allow_private`` the host must not be localhost and every
    address it resolves to must be public. This is the early check when a
    config is stored; the push client checks again for each connection and
    connects only to an address it checked (:class:`_PinnedPushBackend`).
    """
    parts = urlsplit(url)
    await _validate_push_target(parts.scheme, parts.hostname, parts.port, allow_private)


async def _validate_push_target(
    scheme: str, host: str | None, port: int | None, allow_private: bool
) -> None:
    """The checks behind :func:`_validate_push_url`, on an already-parsed URL."""
    if scheme not in ("http", "https"):
        raise ValueError("push URL must use http or https")
    if not host:
        raise ValueError("push URL has no host")
    if allow_private:
        return
    await _push_addresses(host, port or (443 if scheme == "https" else 80))


async def _push_addresses(host: str, port: int) -> list[str]:
    """Public addresses for ``host`` (resolved once), or ValueError.

    Rejects localhost names, and the whole host if any address it resolves
    to is not public. Returns the addresses in resolver order, deduplicated.
    """
    host = host.lower()
    name = host[:-1] if host.endswith(".") else host
    if name == "localhost" or name.endswith(".localhost"):
        raise ValueError(f"push URL host {host!r} is not public")
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        try:
            resolved = await _resolve(host, port)
        except (OSError, asyncio.TimeoutError, ValueError, UnicodeError) as exc:
            raise ValueError(f"push URL host {host!r} does not resolve") from exc
        addresses = list(dict.fromkeys(resolved))
        if not addresses:
            raise ValueError(f"push URL host {host!r} does not resolve")
    else:
        addresses = [host]
    for address in addresses:
        if not is_public_ip(address):
            raise ValueError(f"push URL host {host!r} is not public ({address})")
    return addresses


class _PinnedPushBackend(httpcore.AsyncNetworkBackend):
    """Resolve once, require every address be public, connect to the IP.

    The URL, ``Host`` header, pool key and TLS ``server_hostname`` all keep
    the hostname; only the socket is opened to a checked address, so DNS
    cannot change between the check and the connection.
    """

    def __init__(self, delegate: httpcore.AsyncNetworkBackend) -> None:
        self._delegate = delegate

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        try:
            addresses = await _push_addresses(host, port)
        except ValueError as exc:
            logger.info("Blocked push connection: %s", exc)
            raise httpcore.ConnectError(str(exc)) from exc
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        last: Exception | None = None
        for ip in addresses:
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None and remaining <= 0:
                break
            try:
                return await self._delegate.connect_tcp(
                    ip, port, remaining, local_address, socket_options
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last = exc
        raise last or httpcore.ConnectTimeout("push connect timed out")

    async def connect_unix_socket(self, *args: Any, **kwargs: Any) -> httpcore.AsyncNetworkStream:
        raise httpcore.ConnectError("push client does not use unix sockets")

    async def sleep(self, seconds: float) -> None:
        await self._delegate.sleep(seconds)


def _push_network_backend() -> httpcore.AsyncNetworkBackend:
    """Delegate for the pinned backend (a seam: tests return a fake)."""
    return httpcore.AnyIOBackend()


def _make_pinned_push_transport() -> httpx.AsyncHTTPTransport:
    """An httpx transport whose new connections go through _PinnedPushBackend."""
    transport = httpx.AsyncHTTPTransport()
    pool = getattr(transport, "_pool", None)
    # `type() is`, not isinstance: the proxy pools subclass
    # AsyncConnectionPool, and pinning through a proxy would be wrong.
    if type(pool) is not httpcore.AsyncConnectionPool or not hasattr(pool, "_network_backend"):
        raise RuntimeError("unsupported httpx/httpcore: cannot pin push connections")
    pool._network_backend = _PinnedPushBackend(_push_network_backend())
    return transport


def _make_push_client(**kwargs: Any) -> httpx.AsyncClient:
    """The push sender's HTTP client (a seam: tests add a mock transport)."""
    return httpx.AsyncClient(**kwargs)


class _SafeInMemoryPushNotificationConfigStore(InMemoryPushNotificationConfigStore):
    """Push-config store that only keeps URLs the server may send to.

    Ignores the malformed empty-URL configs v0.3 compatibility clients emit,
    and rejects other URLs that fail :func:`_validate_push_url`.
    """

    def __init__(self, *args: Any, allow_private_urls: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._allow_private_urls = allow_private_urls

    async def set_info(self, task_id, notification_config, context) -> None:
        url = getattr(notification_config, "url", "")
        if not url:
            return
        try:
            await _validate_push_url(url, self._allow_private_urls)
        except ValueError as exc:
            # The reason stays in the log: echoing it (or the resolved address)
            # would let clients map internal DNS through the server.
            logger.info("Rejected push notification URL for task %s: %s", task_id, exc)
            raise InvalidParamsError(message=_PUSH_URL_REJECTED) from exc
        await super().set_info(task_id, notification_config, context)


def _file_bytes(task: Task) -> int:
    """Size of the inline files that ``task`` keeps in memory."""
    return (
        sum(len(part.raw) for artifact in task.artifacts for part in artifact.parts)
        + sum(len(part.raw) for message in task.history for part in message.parts)
        + sum(len(part.raw) for part in task.status.message.parts)
    )


class _BoundedInMemoryTaskStore(InMemoryTaskStore):
    """In-memory task store that keeps the newest finished tasks only.

    The SDK's store keeps every task, with its history and artifacts, until
    restart. Here both the number of finished tasks and the bytes of their
    files are limited; the newest one always stays, whatever its size.
    Tasks still in flight are never counted or evicted. Evicting a
    task also removes its push configs, which the SDK deletes only on an
    explicit client request.
    """

    def __init__(self, push_config_store: InMemoryPushNotificationConfigStore | None = None):
        super().__init__()
        self._push_config_store = push_config_store
        # Owner and file bytes; insertion order is finish order. The owner holds
        # only the user, to avoid keeping each request's headers alive.
        self._finished: OrderedDict[tuple[str, str], tuple[ServerCallContext, int]] = OrderedDict()
        self._file_bytes = 0

    async def save(self, task: Task, context: ServerCallContext) -> None:
        await super().save(task, context)
        if task.status.state not in _TERMINAL_STATES:
            return
        key = (resolve_user_scope(context), task.id)
        self._untrack(key)
        size = _file_bytes(task)
        self._finished[key] = (ServerCallContext(user=context.user), size)
        self._file_bytes += size
        while len(self._finished) > _MAX_FINISHED_TASKS or (
            self._file_bytes > _MAX_FINISHED_FILE_BYTES and len(self._finished) > 1
        ):
            (_, task_id), (owner, size) = self._finished.popitem(last=False)
            self._file_bytes -= size
            await super().delete(task_id, owner)
            await self._forget_push_configs(task_id, owner)

    async def delete(self, task_id: str, context: ServerCallContext) -> None:
        self._untrack((resolve_user_scope(context), task_id))
        await super().delete(task_id, context)

    def _untrack(self, key: tuple[str, str]) -> None:
        _, size = self._finished.pop(key, (None, 0))
        self._file_bytes -= size

    async def _forget_push_configs(self, task_id: str, owner: ServerCallContext) -> None:
        store = self._push_config_store
        # delete_info warns about a task with no configs, which would be one
        # log row per finished task.
        if store is not None and await store.get_info(task_id, owner):
            await store.delete_info(task_id, owner)


_PUBLIC_CARD_PATHS = frozenset({AGENT_CARD_WELL_KNOWN_PATH, LEGACY_AGENT_CARD_PATH})


class _BearerAuthMiddleware:
    """Require ``Authorization: Bearer <token>`` on every HTTP request.

    Only GET/HEAD on the two agent-card paths stay public, so routes the SDK
    adds later are protected by default. Card paths are matched exactly:
    behind a proxy prefix or uvicorn ``root_path`` they need the token too.
    Pure ASGI; checks a single shared secret and does not set ``scope["user"]``
    because ``a2a-adapter`` is a single-tenant wrapper (multi-user auth belongs
    in an upstream service).
    """

    def __init__(self, app: Any, token: str, on_reject=None) -> None:
        self.app = app
        self._token = token.encode("utf-8")
        self._on_reject = on_reject

    async def __call__(self, scope: dict, receive, send) -> None:
        if scope["type"] == "websocket":
            if self._authorized(scope):
                await self.app(scope, receive, send)
            else:
                await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":  # lifespan
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "")
        path = scope.get("path", "")
        public = method in ("GET", "HEAD") and path in _PUBLIC_CARD_PATHS
        if public or self._authorized(scope):
            await self.app(scope, receive, send)
            return
        if self._on_reject is not None:
            try:
                self._on_reject(method, path)
            except Exception:
                logger.debug("Recording a rejected request failed", exc_info=True)
        response = JSONResponse(
            {"error": "unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer"}
        )
        await response(scope, receive, send)

    def _authorized(self, scope: dict) -> bool:
        for name, value in scope.get("headers", []):
            if name.lower() == b"authorization":
                scheme, _, credentials = value.strip().partition(b" ")
                return scheme.lower() == b"bearer" and hmac.compare_digest(
                    credentials.strip(), self._token
                )
        return False


def _check_card_images(adapter: BaseA2AAdapter, card: AgentCard) -> None:
    allowed = getattr(getattr(adapter, "_image_policy", None), "mime_types", None)
    if type(allowed) is not tuple:
        return

    def check(modes) -> None:
        for mode in modes:
            mime = mode.strip().lower()
            major = mime.partition(";")[0].partition("/")[0].strip()
            if fnmatchcase("image", major) and mime not in allowed:
                raise ValueError(f"Agent card input mode {mode!r} exceeds the image input policy")

    check(card.default_input_modes)
    for skill in card.skills:
        check(skill.input_modes)


def _check_card_push(agent_card: AgentCard, push_notifications: bool | None) -> None:
    card_push = bool(agent_card.capabilities.push_notifications)
    if push_notifications is not None and push_notifications != card_push:
        raise ValueError(
            f"push_notifications={push_notifications} disagrees with the given agent card "
            f"(capabilities.push_notifications={card_push}); set it on the card instead"
        )


def _is_loopback_host(host: str) -> bool:
    """Whether binding ``host`` only accepts connections from this machine."""
    host = host.strip("[]")
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check_auth_token(auth_token: str | None) -> None:
    if auth_token is None:
        return
    if not auth_token.strip():
        raise ValueError("auth_token must not be empty; pass None to disable auth")
    if auth_token != auth_token.strip():
        # Clients send the token without it, so every request would get 401.
        raise ValueError("auth_token must not start or end with whitespace")
    if not all(" " <= char <= "~" for char in auth_token):
        # HTTP clients send header values as ASCII; anything else never matches.
        raise ValueError("auth_token must be printable ASCII")


def _legacy_card_url(agent_card: AgentCard) -> str | None:
    if agent_card.supported_interfaces:
        primary = agent_card.supported_interfaces[0]
        return primary.url or None
    return None


_SIGNATURE_KEYS = frozenset({"protected", "signature", "header"})


def _build_card_signature(sig: Any) -> AgentCardSignature:
    if isinstance(sig, AgentCardSignature):
        if not sig.protected or not sig.signature:
            raise ValueError(
                "AgentCard signature requires non-empty 'protected' and 'signature' strings"
            )
        return sig
    if not isinstance(sig, Mapping):
        raise ValueError("Each AgentCard signature must be a dict or AgentCardSignature")
    unknown = set(sig) - _SIGNATURE_KEYS
    if unknown:
        raise ValueError(f"Unknown AgentCard signature keys: {', '.join(sorted(unknown))}")
    protected = sig.get("protected")
    signature = sig.get("signature")
    if not isinstance(protected, str) or not protected:
        raise ValueError("AgentCard signature requires a non-empty string 'protected'")
    if not isinstance(signature, str) or not signature:
        raise ValueError("AgentCard signature requires a non-empty string 'signature'")
    header = sig.get("header")
    if header is not None and not isinstance(header, Mapping):
        raise ValueError("AgentCard signature 'header' must be a dict")
    return AgentCardSignature(
        protected=protected,
        signature=signature,
        header=dict(header) if header is not None else None,
    )


def _build_card_signatures(signatures_data: Any) -> list[AgentCardSignature]:
    if signatures_data is None:
        return []
    if isinstance(signatures_data, (str, bytes, Mapping)):
        raise ValueError(
            "signatures must be a sequence of signature dicts or AgentCardSignature objects"
        )
    try:
        items = list(signatures_data)
    except TypeError as exc:
        raise ValueError(
            "signatures must be a sequence of signature dicts or AgentCardSignature objects"
        ) from exc
    return [_build_card_signature(item) for item in items]


def _agent_card_json(agent_card: AgentCard) -> dict[str, Any]:
    """Return a superset JSON card: A2A 1.0 + legacy top-level url."""
    data = agent_card_to_dict(agent_card)
    # Legacy consumers in Hybro backend still require `skills` to exist even
    # when the A2A 1.0 proto omits empty repeated fields from JSON output.
    data.setdefault("skills", [])
    legacy_url = _legacy_card_url(agent_card)
    if legacy_url:
        data.setdefault("url", legacy_url)
        data.setdefault("preferredTransport", TransportProtocol.JSONRPC)
        data.setdefault("protocolVersion", PROTOCOL_VERSION_CURRENT)
    return data


def _create_compat_agent_card_routes(agent_card: AgentCard) -> list[Route]:
    async def _get_agent_card(_request) -> JSONResponse:
        return JSONResponse(_agent_card_json(agent_card))

    paths = [AGENT_CARD_WELL_KNOWN_PATH]
    if LEGACY_AGENT_CARD_PATH != AGENT_CARD_WELL_KNOWN_PATH:
        paths.append(LEGACY_AGENT_CARD_PATH)
    return [Route(path=path, endpoint=_get_agent_card, methods=["GET"]) for path in paths]


class _RequestHandler(DefaultRequestHandler):
    """Refuses messages it cannot serve, and counts the streams that may wait forever.

    Those are the SubscribeToTask streams that wait for an event. Every other
    request ends by itself. So does a subscription to a task that ran in this
    process, though its events can lag behind the run (a slow push receiver or
    task store). Not so while the task waits for input, or if an earlier process
    left it unfinished.
    """

    idle_subscriptions = 0

    def _check_send(self, params) -> None:
        """Refuse what this server cannot do, before a task exists or is reserved."""
        if not self._agent_card.capabilities.push_notifications and params.configuration.HasField(
            "task_push_notification_config"
        ):
            raise PushNotificationNotSupportedError(
                message="Push notifications are not supported by the agent"
            )
        if self.agent_executor.rejects_attachments:
            for number, part in enumerate(params.message.parts, 1):
                if part.WhichOneof("content") in ("raw", "url"):
                    # No type, name or URL: the client wrote them.
                    raise ContentTypeNotSupportedError(
                        message=f"Attachment input is not enabled (part {number})."
                    )

    @asynccontextmanager
    async def _claim(self, params, context):
        """Let a message through to its task only if the task is not running.

        The SDK would queue the message, answer it with the result of the run
        before it, and then run it without a reader.
        """
        task_id, executor = params.message.task_id, self.agent_executor
        # Read as this caller, so another caller's task stays "not found". The
        # stored state says nothing: it stays "working" if a run ended badly.
        if not task_id or await self.task_store.get(task_id, context) is None:
            yield
            return
        claim = executor.claim(task_id)
        if claim is None:
            raise UnsupportedOperationError(message=_TASK_RUNNING)
        try:
            # The SDK has no public way to ask for what follows. The last run may
            # be over while the SDK still stores its result, sends it to a slow push
            # receiver, or has it queued for the clients; a message sent on now would
            # be answered with that result.
            active = await self._active_task_registry.get(task_id)
            while (
                active
                and not active.is_finished
                and (
                    active._request_lock.locked()
                    or not active._event_queue_subscribers._incoming_queue.empty()
                )
            ):
                await asyncio.sleep(_BUSY_POLL)
            # A cancel holds _lock while it runs and then interrupts the producer,
            # which runs nothing any more.
            if active:
                async with active._lock:
                    producer = active._producer_task  # None if its start failed
                    if producer and producer.cancelling():
                        raise UnsupportedOperationError(message="This task was canceled.")
            yield
        finally:
            executor.unclaim(task_id, claim)

    async def on_message_send(self, params, context):
        self._check_send(params)
        async with self._claim(params, context):
            return await super().on_message_send(params, context)

    async def on_message_send_stream(self, params, context):
        if self._agent_card.capabilities.streaming:  # else the SDK refuses the method itself
            self._check_send(params)
        async with self._claim(params, context):
            stream = super().on_message_send_stream(params, context)
            async with contextlib.aclosing(stream):
                async for event in stream:
                    yield event

    async def on_subscribe_to_task(self, params, context):
        idle = not self.agent_executor.has_run(params.id)
        first = True  # the stored task, not an event of a run
        self.idle_subscriptions += idle
        try:
            async for event in super().on_subscribe_to_task(params, context):
                self.idle_subscriptions -= idle
                status = getattr(event, "status", None)
                paused = status is not None and status.state in _PAUSED_STATES
                idle, first = paused or (idle and first), False
                try:
                    yield event
                finally:
                    self.idle_subscriptions += idle
        finally:
            self.idle_subscriptions -= idle


def to_a2a(
    adapter: BaseA2AAdapter,
    agent_card: AgentCard | None = None,
    task_store: TaskStore | None = None,
    *,
    activity: "ActivityLog | None" = None,
    auth_token: str | None = None,
    push_notifications: bool | None = None,
    allow_private_push_urls: bool = False,
    expose_error_details: bool = False,
    **card_overrides: Any,
) -> Any:
    """Convert any adapter into an A2A Protocol ASGI application.

    This is the "magic function" that wires everything together.
    Give it an adapter, get back a standards-compliant A2A server.

    Aligned with Google ADK's ``to_a2a(root_agent)`` pattern.

    Args:
        adapter: Any BaseA2AAdapter implementation.
        agent_card: Optional pre-built AgentCard. If None, one is
            auto-generated from adapter.get_metadata().
        task_store: Optional TaskStore for task persistence. The default
            is in memory and keeps the 1000 newest finished tasks (active
            tasks are never dropped); ``tasks/get`` for an older one returns
            task not found. To keep everything, pass ``InMemoryTaskStore()``
            or a database store.
        activity: Optional ActivityLog that prints one row per A2A
            operation and task state change (used by the CLI).
        auth_token: Optional single shared bearer token. When set, every
            request except GET/HEAD of the agent card needs
            ``Authorization: Bearer <token>`` (401 otherwise), and an
            auto-generated card declares the bearer scheme. A card passed in
            is served as given. None (default) leaves the server open. This is
            a single-tenant gate, not multi-user auth: all holders share one
            task and ``contextId`` session namespace; handle multi-user auth
            in an upstream service.
        push_notifications: Accept push-notification configs and POST task
            updates to them. Off by default; a card passed in decides
            instead (passing a value that disagrees with it raises
            ValueError). Without ``auth_token`` anyone who reaches the server
            can make it send requests.
        allow_private_push_urls: Also accept push URLs on localhost, private
            networks and other non-public addresses (default False: those
            are rejected with invalid params, -32602; each push connection
            is checked again and pinned to a checked address, and
            ``HTTP(S)_PROXY`` env vars are not used for pushes).
        expose_error_details: Send exception text to clients, for local
            debugging. Off by default: a failed task reports a generic
            message with its task id, the exception stays in the server log,
            and only ``UserFacingError`` messages reach the client. Exception
            text can hold URLs, paths and tokens.
        **card_overrides: Override individual AgentCard fields
            (name, description, url, version, streaming, signatures).
            ``streaming=False`` turns off streaming on the card even if the
            adapter can stream, so the server rejects ``message/stream`` and
            ``SendStreamingMessage``. ``message/send`` keeps working and the
            executor still uses the adapter's ``stream()``.

    Returns:
        A Starlette ASGI application ready to be served.

    Example:
        >>> from a2a_adapter import N8nAdapter, to_a2a
        >>> adapter = N8nAdapter(webhook_url="http://localhost:5678/webhook/agent")
        >>> app = to_a2a(adapter)
        >>> # Deploy with any ASGI server: uvicorn, hypercorn, daphne, etc.
    """
    _check_auth_token(auth_token)
    if agent_card is None:
        card_overrides.setdefault("bearer_auth", auth_token is not None)
        if push_notifications is not None:
            card_overrides["push_notifications"] = push_notifications
        agent_card = build_agent_card(adapter, **card_overrides)
    else:
        _check_card_push(agent_card, push_notifications)
        _check_card_images(adapter, agent_card)
        if auth_token is not None and not agent_card.security_schemes:
            logger.debug("auth_token is set but the given agent card declares no security scheme")

    push_config_store = push_sender = push_httpx_client = None
    # The SDK stores inline push configs whenever a store exists, so "off"
    # means no store and no sender, not only a card capability.
    if agent_card.capabilities.push_notifications:
        push_config_store = _SafeInMemoryPushNotificationConfigStore(
            allow_private_urls=allow_private_push_urls
        )
        push_kwargs: dict[str, Any] = {}
        if not allow_private_push_urls:
            # Each new connection re-checks the host and is pinned to a
            # checked address. httpx ignores env proxies with a transport.
            push_kwargs["transport"] = _make_pinned_push_transport()
        push_httpx_client = _make_push_client(follow_redirects=False, **push_kwargs)
        push_sender = BasePushNotificationSender(push_httpx_client, push_config_store)
    task_store = task_store or _BoundedInMemoryTaskStore(push_config_store)

    executor = AdapterAgentExecutor(
        adapter, observer=activity, expose_error_details=expose_error_details
    )
    handler = _RequestHandler(
        agent_executor=executor,
        task_store=task_store,
        agent_card=agent_card,
        push_config_store=push_config_store,
        push_sender=push_sender,
    )

    @asynccontextmanager
    async def _lifespan(app):
        yield
        logger.info("Shutting down: closing adapter and HTTP clients")
        try:
            await adapter.close()
        finally:
            if push_httpx_client is not None:
                await push_httpx_client.aclose()

    routes = []
    routes.extend(_create_compat_agent_card_routes(agent_card))
    routes.extend(create_jsonrpc_routes(handler, rpc_url="/", enable_v0_3_compat=True))
    routes.extend(create_rest_routes(handler, enable_v0_3_compat=True))
    protect_sdk_routes(routes)

    middleware = []
    if auth_token is not None:
        # Outermost: the activity middleware inspects and (at --debug) logs
        # request bodies, so it must never see an unauthenticated payload.
        on_reject = activity.request_rejected if activity is not None else None
        middleware.append(Middleware(_BearerAuthMiddleware, token=auth_token, on_reject=on_reject))
    if activity is not None:
        from .terminal import ActivityMiddleware

        middleware.append(Middleware(ActivityMiddleware, log=activity))
    middleware.append(Middleware(SDKLogScope))

    app = Starlette(routes=routes, lifespan=_lifespan, middleware=middleware)
    # For serve_agent's shutdown: how many open requests nobody will end.
    app.state.idle_streams = lambda: handler.idle_subscriptions
    return app


class _ReadyServer(uvicorn.Server):
    """Uvicorn server with two hooks and a SIGTERM that lets streams finish.

    ``on_ready`` runs once the socket is listening. ``on_interrupt`` (optional,
    synchronous) runs inside the signal handler on Ctrl+C (SIGINT), on SIGHUP
    or on a second signal of any kind, at most once. CLI agents run in their own
    process group, so the terminal's Ctrl+C no longer reaches them; this hook
    stops them so in-flight requests end and uvicorn can finish. A single
    SIGTERM keeps uvicorn's graceful drain; the lifespan's ``adapter.close()``
    stops the children afterwards.

    Streams need help to drain: sse-starlette (the SDK's SSE responses) cuts
    them all, without a final state, once it learns that the server is exiting.
    It learns that from ``uvicorn.Server.handle_exit``, which it replaces, and
    from ``should_exit`` of the server whose method handles SIGTERM. So a first
    SIGTERM only sets ``should_exit``; uvicorn's ``handle_exit`` gets it later:
    on a second signal, at the end, or when only ``idle_streams`` are left.

    ``on_interrupt`` must be synchronous: uvicorn re-raises captured signals
    after ``serve()`` returns, so after SIGTERM (or a forced exit) nothing
    scheduled on the event loop is guaranteed to run.
    """

    def __init__(
        self, config: uvicorn.Config, on_ready, on_interrupt=None, idle_streams=lambda: 0
    ) -> None:
        super().__init__(config)
        self._on_ready = on_ready
        self._on_interrupt = on_interrupt
        self._idle_streams = idle_streams
        self._signal_count = 0
        self._sigterm_held = False
        self._interrupt_done = False

    async def startup(self, sockets=None) -> None:
        await super().startup(sockets=sockets)
        if self.started and not self.should_exit:
            self._on_ready()

    async def shutdown(self, sockets=None) -> None:
        ending = asyncio.create_task(self._end_idle_streams())
        try:
            await super().shutdown(sockets=sockets)
        finally:
            ending.cancel()

    async def _end_idle_streams(self) -> None:
        idle_since = time.monotonic()
        while not self._sigterm_held or time.monotonic() - idle_since < _IDLE_STREAM_GRACE:
            await asyncio.sleep(0.1)
            if len(self.server_state.tasks) > self._idle_streams():
                idle_since = time.monotonic()
        self._pass_on_sigterm()

    def _pass_on_sigterm(self) -> None:
        """Give a held SIGTERM to sse-starlette and to uvicorn, which re-raises it."""
        if self._sigterm_held:
            self._sigterm_held = False
            super().handle_exit(signal.SIGTERM, None)

    @contextlib.contextmanager
    def capture_signals(self):
        """Also treat SIGHUP (terminal closed, SSH dropped) like Ctrl+C.

        The CLI agents run in their own session, so the hangup no longer
        reaches them; without this the server would die by SIGHUP and leave
        them running. uvicorn re-raises captured signals once the original
        handlers are back, so the process still exits by SIGHUP afterwards.
        """
        with super().capture_signals():
            if threading.current_thread() is not threading.main_thread():
                yield
                return
            # Not the bound method: sse-starlette would find this server in it.
            signal.signal(signal.SIGTERM, lambda sig, frame: self.handle_exit(sig, frame))
            sighup = getattr(signal, "SIGHUP", None)
            if sighup is not None and signal.getsignal(sighup) is signal.SIG_IGN:
                sighup = None  # e.g. under nohup: keep it
            original = signal.signal(sighup, self.handle_exit) if sighup is not None else None
            try:
                yield
            finally:
                if sighup is not None:
                    signal.signal(sighup, original)
                self._pass_on_sigterm()

    def handle_exit(self, sig: int, frame) -> None:
        # Our own counter: uvicorn sets force_exit only on a second SIGINT.
        self._signal_count += 1
        if sig == signal.SIGTERM and self._signal_count == 1:
            self._sigterm_held = True
            self.should_exit = True
            return
        self._pass_on_sigterm()
        super().handle_exit(sig, frame)
        if self._on_interrupt is None or self._interrupt_done:
            return
        if sig in _INTERRUPT_SIGNALS or self._signal_count >= 2:
            self._interrupt_done = True
            try:
                self._on_interrupt()
            except Exception:
                logger.exception("Stopping running agents on interrupt failed")


def _served_url(host: str, port: int, uvicorn_kwargs: dict[str, Any]) -> str:
    """The URL clients reach ``serve_agent``'s server at, for the agent card."""
    # Uvicorn serves TLS when either file is given (one PEM may hold both).
    tls = uvicorn_kwargs.get("ssl_certfile") or uvicorn_kwargs.get("ssl_keyfile")
    scheme = "https" if tls else "http"
    if host in ("0.0.0.0", "::"):
        host = "localhost"
    elif ":" in host and not host.startswith("["):
        # An IPv6 literal goes in brackets, its zone's "%" encoded (RFC 6874).
        host = f"[{host.replace('%', '%25')}]"
    return f"{scheme}://{host}:{port}/"


def serve_agent(
    adapter: BaseA2AAdapter,
    agent_card: AgentCard | None = None,
    host: str = "127.0.0.1",
    port: int = 9000,
    log_level: str = "info",
    *,
    display: "TerminalDisplay | None" = None,
    auth_token: str | None = None,
    push_notifications: bool | None = None,
    allow_private_push_urls: bool = False,
    expose_error_details: bool = False,
    task_store: TaskStore | None = None,
    **kwargs: Any,
) -> None:
    """One-line A2A server startup.

    Combines to_a2a() with an in-process uvicorn server.
    This is the recommended way to start an A2A server for development
    and simple deployments.

    Args:
        adapter: Any BaseA2AAdapter implementation.
        agent_card: Optional pre-built AgentCard.
        host: Host address to bind to (default: "127.0.0.1", this machine
            only). Use "0.0.0.0" to accept remote connections, with
            ``auth_token``.
        port: Port to listen on (default: 9000).
        log_level: Logging level (default: "info").
        auth_token: Optional single shared bearer token required on every
            request except the agent card (see :func:`to_a2a`). Serving a
            non-loopback host without one logs a warning. All holders share
            one task and session namespace; multi-user auth belongs in an
            upstream service.
        push_notifications: Enable push notifications (default off; see
            :func:`to_a2a`). Enabling them without ``auth_token`` logs a
            warning.
        allow_private_push_urls: Accept push URLs on private and loopback
            addresses (see :func:`to_a2a`); logs a warning. Without it,
            pushes do not use ``HTTP(S)_PROXY`` env vars.
        expose_error_details: Send exception text to clients, for local
            debugging (see :func:`to_a2a`); logs a warning.
        task_store: Optional TaskStore. The default keeps the 1000 newest
            finished tasks (see :func:`to_a2a`).
        display: Optional TerminalDisplay. When given, Uvicorn's own
            startup and access lines are replaced by the display's card
            (shown once the socket is listening) and activity rail.
        **kwargs: Additional arguments passed to ``uvicorn.Config``
            (e.g., ssl_keyfile, uds; ``app_dir`` as in uvicorn.run()).
            ``workers`` and ``reload`` raise ValueError: they need an
            import string, not an app object.

    Ctrl+C or a terminal hangup stops running CLI agents (and everything they started)
    immediately (OpenClaw within 5 seconds); SIGTERM lets in-flight requests and
    streams finish within uvicorn's ``timeout_graceful_shutdown`` (default: no limit),
    then stops them.

    Example:
        >>> from a2a_adapter import N8nAdapter, serve_agent
        >>> adapter = N8nAdapter(webhook_url="http://localhost:5678/webhook/agent")
        >>> serve_agent(adapter, port=9000)
    """
    _check_auth_token(auth_token)
    if agent_card is None:
        agent_card = build_agent_card(
            adapter,
            url=_served_url(host, port, kwargs),
            bearer_auth=auth_token is not None,
            push_notifications=bool(push_notifications),
        )
    else:
        _check_card_push(agent_card, push_notifications)
    options = {
        "allow_private_push_urls": allow_private_push_urls,
        "expose_error_details": expose_error_details,
        "task_store": task_store,
    }

    if kwargs.get("workers", 1) not in (None, 1) or kwargs.get("reload"):
        raise ValueError("serve_agent runs one in-process server; drop workers/reload")
    on_interrupt = getattr(adapter, "kill_children_now", None)

    if display is None:
        app = to_a2a(adapter, agent_card, auth_token=auth_token, **options)
        _warn_if_exposed(host, auth_token, kwargs)
        _warn_about_push(agent_card, auth_token, allow_private_push_urls)
        _warn_about_error_details(expose_error_details)
        # What uvicorn.run() does around Server.run(): app_dir on sys.path,
        # Ctrl+C swallowed, the uds socket removed, exit 3 on failed startup.
        app_dir = kwargs.pop("app_dir", None)
        if app_dir is not None:
            sys.path.insert(0, app_dir)
        config = uvicorn.Config(app, host=host, port=port, log_level=log_level, **kwargs)
        server = _ReadyServer(
            config,
            on_ready=lambda: None,
            on_interrupt=on_interrupt,
            idle_streams=app.state.idle_streams,
        )
        try:
            server.run()
        except KeyboardInterrupt:
            pass
        finally:
            if config.uds and os.path.exists(config.uds):
                os.remove(config.uds)
        if not server.started:
            sys.exit(_STARTUP_FAILURE)
        return

    owned = sorted({"access_log", "log_config"} & kwargs.keys())
    if owned:
        raise ValueError(
            f"serve_agent(display=...) sets Uvicorn logging itself; drop {', '.join(owned)}"
        )
    app = to_a2a(adapter, agent_card, activity=display.activity, auth_token=auth_token, **options)
    display.install_logging(log_level)
    try:
        _warn_if_exposed(host, auth_token, kwargs)
        _warn_about_push(agent_card, auth_token, allow_private_push_urls)
        _warn_about_error_details(expose_error_details)
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level=log_level,
            log_config=None,
            access_log=False,
            **kwargs,
        )
        server = _ReadyServer(
            config,
            on_ready=lambda: display.ready(agent_card),
            on_interrupt=on_interrupt,
            idle_streams=app.state.idle_streams,
        )
        try:
            server.run()
        except KeyboardInterrupt:
            pass  # Ctrl+C after a graceful shutdown, as in uvicorn.run()
        finally:
            display.close()
    finally:
        display.uninstall_logging()
    if not server.started:
        # Startup failed (e.g. the lifespan raised); exit as uvicorn.run() does.
        sys.exit(_STARTUP_FAILURE)


def _warn_if_exposed(host: str, auth_token: str | None, kwargs: dict) -> None:
    if auth_token is None and not _is_loopback_host(host) and not {"uds", "fd"} & kwargs.keys():
        logger.warning(
            "Serving on %s without auth: anyone who can reach this port can run the agent. "
            "Set auth_token / --auth-token or bind 127.0.0.1.",
            host,
        )


def _warn_about_push(agent_card: AgentCard, auth_token: str | None, allow_private: bool) -> None:
    if not agent_card.capabilities.push_notifications:
        return
    if auth_token is None:
        logger.warning(
            "Push notifications are on without auth: any client can make this server "
            "send requests to public URLs. Set auth_token / --auth-token."
        )
    if allow_private:
        logger.warning(
            "Push notifications may target private and loopback addresses "
            "(allow_private_push_urls): clients can make this server call internal services."
        )


def _warn_about_error_details(expose_error_details: bool) -> None:
    if expose_error_details:
        logger.warning(
            "expose_error_details is on: clients see raw exception text, "
            "which can hold URLs, paths and tokens. Use it for local debugging only."
        )


def build_agent_card(
    adapter: BaseA2AAdapter,
    **overrides: Any,
) -> AgentCard:
    """Auto-generate an AgentCard from adapter metadata.

    Most developers don't want to manually construct AgentCard objects
    with 10+ fields. This function reads the adapter's get_metadata()
    and produces a reasonable default card.

    The generated card is served at both the SDK 1.x well-known path and
    the legacy ``/.well-known/agent.json`` alias for compatibility.

    Args:
        adapter: The adapter to generate a card for.
        **overrides: Override any auto-generated field.
            Supported keys: name, description, version, streaming, url,
            provider, documentation_url, icon_url, signatures (a sequence of
            RFC 7515 detached JWS dicts or ``AgentCardSignature`` instances),
            ``bearer_auth`` (bool, default False) to declare a bearer-token
            security scheme, and ``push_notifications`` (bool, default False).
            ``streaming=False`` turns off streaming on the card even if the
            adapter can stream, so the server rejects ``message/stream`` and
            ``SendStreamingMessage``; ``None`` or leaving it out auto-detects.
            ``message/send`` keeps working and the executor still uses the
            adapter's ``stream()``.

    Returns:
        A fully populated AgentCard.

    Example:
        >>> from a2a_adapter import N8nAdapter, build_agent_card
        >>> adapter = N8nAdapter(webhook_url="...")
        >>> card = build_agent_card(adapter, name="Math Agent", url="http://myserver:9000")
    """
    meta = adapter.get_metadata()

    # Auto-detect streaming unless an override sets it either way
    streaming = overrides.get("streaming")
    if streaming is None:
        streaming = meta.streaming or adapter.supports_streaming()

    # Build provider from metadata or override
    provider_data = overrides.get("provider", meta.provider)
    provider = None
    if provider_data:
        if isinstance(provider_data, dict):
            provider = AgentProvider(**provider_data)
        else:
            provider = provider_data

    security: dict[str, Any] = {}
    if overrides.get("bearer_auth", False):
        security = {
            "security_schemes": {
                "bearer": SecurityScheme(
                    http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="bearer")
                )
            },
            "security_requirements": [SecurityRequirement(schemes={"bearer": StringList()})],
        }

    raw_signatures = overrides["signatures"] if "signatures" in overrides else meta.signatures
    card_signatures = _build_card_signatures(raw_signatures)
    extra_fields: dict[str, Any] = {}
    if card_signatures:
        extra_fields["signatures"] = card_signatures

    card = AgentCard(
        **security,
        **extra_fields,
        name=overrides.get("name", meta.name or type(adapter).__name__),
        description=overrides.get("description", meta.description or ""),
        version=overrides.get("version", meta.version),
        capabilities=AgentCapabilities(
            streaming=streaming,
            push_notifications=overrides.get("push_notifications", False),
            extensions=[
                AgentExtension(
                    uri=e["uri"],
                    description=e.get("description", ""),
                    required=e.get("required", False),
                    params=e.get("params"),
                )
                for e in meta.extensions
            ],
        ),
        supported_interfaces=[
            AgentInterface(
                url=overrides.get("url", "http://localhost:9000/"),
                protocol_binding=TransportProtocol.JSONRPC,
                protocol_version=PROTOCOL_VERSION_CURRENT,
            )
        ],
        skills=(
            [
                AgentSkill(
                    id=s.get("id", f"skill-{i}"),
                    name=s.get("name", ""),
                    description=s.get("description", ""),
                    tags=s.get("tags", []),
                    examples=s.get("examples"),
                    input_modes=s.get("input_modes"),
                    output_modes=s.get("output_modes"),
                )
                for i, s in enumerate(meta.skills)
            ]
            if meta.skills
            else []
        ),
        default_input_modes=meta.input_modes,
        default_output_modes=meta.output_modes,
        provider=provider,
        documentation_url=overrides.get("documentation_url", meta.documentation_url),
        icon_url=overrides.get("icon_url", meta.icon_url),
    )
    _check_card_images(adapter, card)
    return card
