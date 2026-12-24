"""
n8n adapter for A2A Protocol.

This adapter enables n8n workflows to be exposed as A2A-compliant agents
by forwarding A2A messages to n8n webhooks.

Contains:
    - N8nAdapter (v0.2): New simplified interface based on BaseA2AAdapter
    - N8nAgentAdapter (v0.1): Legacy interface, deprecated

Supports flexible input handling:
- input_mapper: Custom function for full control over input transformation
- parse_json_input: Automatic JSON parsing for structured inputs
- message_field: Simple text mapping to a single key (default fallback)
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict

import httpx
from httpx import (
    ConnectError,
    ConnectTimeout,
    HTTPStatusError,
    PoolTimeout,
    ReadTimeout,
    TransportError,
)

from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.types import (
    Artifact,
    Message,
    Part,
    Role,
    Task,
    TaskState,
    TaskStatus,
)

try:
    from a2a.types import TextPart
except ImportError:
    TextPart = None  # type: ignore

try:
    from a2a.types import FilePart, FileWithBytes, FileWithUri
except ImportError:
    FilePart = None  # type: ignore
    FileWithBytes = None  # type: ignore
    FileWithUri = None  # type: ignore

try:
    from a2a.types import SendMessageRequest as MessageSendParams
except ImportError:
    MessageSendParams = None  # type: ignore

from ..adapter import BaseAgentAdapter
from ..base_adapter import AdapterMetadata, BaseA2AAdapter
from ._framework import apply_input_mapper

# Lazy import for TaskStore to avoid hard dependency
try:
    from a2a.server.tasks import InMemoryTaskStore, TaskStore

    _HAS_TASK_STORE = True
except ImportError:
    _HAS_TASK_STORE = False
    TaskStore = None  # type: ignore
    InMemoryTaskStore = None  # type: ignore

logger = logging.getLogger(__name__)


def _encodable(text: str) -> str:
    """Replace lone surrogates, which JSON can carry but a Part cannot encode."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _value_text(value: Any) -> str:
    """Render a JSON value as answer text: null is empty, objects stay JSON."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, ensure_ascii=False)


def _workflow_error_text(item: Any) -> str | None:
    """Return the error text if ``item`` is only a workflow error report.

    A truthy ``error`` next to any other non-empty field (except ``stack``) is
    a result, not a failure: real rows can carry a field named ``error``.
    ``false`` and ``0`` count as content, so ``{"error": "x", "success": false}``
    completes.
    """
    if not isinstance(item, dict) or not item.get("error"):
        return None
    if any(v not in (None, "", [], {}) for k, v in item.items() if k not in ("error", "stack")):
        return None
    error = item["error"]
    if isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"]:
        return error["message"]
    return _value_text(error)


def _raise_if_workflow_error(output: Any) -> None:
    """Raise if every item of the body is only a workflow error report."""
    items = output if isinstance(output, list) else [output]
    errors = [_workflow_error_text(item) for item in items]
    if errors and all(e is not None for e in errors):
        detail = _encodable("; ".join(dict.fromkeys(errors)))
        raise RuntimeError(f"n8n workflow reported an error: {detail}")


# ═══════════════════════════════════════════════════════════════
# v0.2 Adapter (new, recommended)
# ═══════════════════════════════════════════════════════════════


class N8nAdapter(BaseA2AAdapter):
    """Adapter for n8n webhook-triggered workflows.

    Forwards user messages to an n8n webhook URL and extracts the response.
    Supports flexible payload construction and retry with exponential backoff.

    Retries: by default only failures where the request cannot have reached
    n8n are retried (connection failed, connect timeout, connection pool
    timeout), so one message never runs the workflow twice. A 5xx, a read
    timeout or a dropped or reset connection may mean the workflow already ran (or is
    still running) and is not retried unless ``retry_on_server_error=True``,
    which is only safe when the webhook is idempotent. 4xx responses are
    never retried.

    Payload precedence (later wins): ``default_inputs`` < client fields
    (parsed JSON message or ``input_mapper`` output) < ``payload_template`` <
    the context fields the adapter sets (``metadata.context_id``, or
    ``context_id`` when a template is used). ``default_inputs`` are defaults a
    client may override; ``payload_template`` keys are fixed by the operator.
    For plain-text messages the text goes in ``message_field``. Context fields
    are added for JSON and plain-text messages, not to ``input_mapper``
    output, which the operator's mapper controls.

    File URLs (multimodal_mode): a client-supplied file URL is passed to the
    webhook as ``uri`` and not fetched. With ``fetch_file_urls=True`` the
    adapter downloads it and embeds the bytes; only ``http``/``https`` URLs
    are allowed, redirects are not followed, bodies over ``max_file_bytes``
    are rejected, and any fetch failure fails the request. Private or
    internal addresses are NOT blocked, so enabling this lets clients make
    the server request any host it can reach; enable it only for trusted
    clients or behind an egress proxy.

    Responses: an empty body is an empty answer and a non-JSON body is
    returned as text, but a body declared JSON that does not parse, or one
    that cannot be decoded, fails the task. So does a body whose every item
    has a truthy ``error`` and no other non-empty field except ``stack``.
    Multi-item lists join the text of every item with newlines.

    An ``input_mapper`` that raises or returns a non-mapping fails the
    request; nothing is sent to the webhook.

    Example::

        from a2a_adapter import N8nAdapter, serve_agent

        adapter = N8nAdapter(webhook_url="http://localhost:5678/webhook/my-agent")
        serve_agent(adapter, port=9000)

    Example with custom payload::

        adapter = N8nAdapter(
            webhook_url="http://localhost:5678/webhook/workflow",
            payload_template={"name": "A2A Agent"},
            message_field="event",
            timeout=60,
        )
    """

    @property
    def _rejects_attachments(self) -> bool:
        return not self.multimodal_mode

    def __init__(
        self,
        webhook_url: str,
        timeout: int = 30,
        headers: Dict[str, str] | None = None,
        max_retries: int = 2,
        backoff: float = 0.25,
        retry_on_server_error: bool = False,
        payload_template: Dict[str, Any] | None = None,
        message_field: str = "message",
        parse_json_input: bool = True,
        input_mapper: Callable[[str, str | None], Dict[str, Any]] | None = None,
        default_inputs: Dict[str, Any] | None = None,
        multimodal_mode: bool = False,
        file_field: str = "files",
        image_field: str = "images",
        encode_files_base64: bool = True,
        fetch_file_urls: bool = False,
        max_file_bytes: int = 10 * 1024 * 1024,
        supported_input_types: list[str] | None = None,
        supported_output_types: list[str] | None = None,
        name: str = "",
        description: str = "",
        skills: list[dict] | None = None,
        provider: dict | None = None,
        documentation_url: str | None = None,
        icon_url: str | None = None,
    ) -> None:
        """Initialize the n8n adapter.

        Args:
            webhook_url: The n8n webhook URL to send requests to.
            timeout: HTTP request timeout in seconds (default: 30).
            headers: Optional additional HTTP headers.
            max_retries: Retry attempts for transient failures (default: 2).
            backoff: Base backoff seconds between retries (default: 0.25).
            retry_on_server_error: Also retry 5xx responses, read timeouts and
                dropped connections, which can re-run a workflow that already
                started. Enable only for idempotent webhooks (default: False).
            payload_template: Optional base payload dict to merge with message.
                Its keys always win over client-supplied JSON.
            message_field: Field name for user message in payload (default: "message").
            parse_json_input: Auto-parse JSON input (default: True).
            input_mapper: Custom function for input transformation.
                Signature: (raw_input: str, context_id: str | None) -> dict.
                If it raises or returns a non-mapping, the request fails.
            default_inputs: Default values to merge into payload. Client JSON
                may override them.
            multimodal_mode: Enable multimodal support for files/images (default: False).
            file_field: JSON field name for file attachments (default: "files").
            image_field: JSON field name for image attachments (default: "images").
            encode_files_base64: Encode files as base64 in JSON (default: True).
                JSON cannot carry raw bytes, so with False only URL parts can
                be sent; a raw part or fetch_file_urls raises ValueError.
            fetch_file_urls: Download client-supplied file URLs and embed the
                content instead of passing the URL through (default: False).
                Each download must finish within ``timeout`` seconds.
                See the class docstring for the limits and the SSRF caveat.
            max_file_bytes: Maximum size of one fetched file when
                fetch_file_urls is enabled (default: 10 MiB).
            supported_input_types: MIME types the workflow accepts (default: common types).
            supported_output_types: MIME types the workflow produces (default: common types).
            name: Optional agent name for AgentCard generation.
            description: Optional agent description for AgentCard generation.
            skills: Optional list of skill dicts for AgentCard generation.
            provider: Optional dict with 'organization' and 'url' keys.
            documentation_url: Optional URL to the agent's documentation.
            icon_url: Optional URL to an icon for the agent.
        """
        self.webhook_url = webhook_url
        self.timeout = timeout
        self.headers = dict(headers) if headers else {}
        self.max_retries = max(0, int(max_retries))
        self.backoff = float(backoff)
        self.retry_on_server_error = retry_on_server_error
        self.payload_template = dict(payload_template) if payload_template else {}
        self.message_field = message_field
        self.parse_json_input = parse_json_input
        self.input_mapper = input_mapper
        self.default_inputs = default_inputs or {}
        self.multimodal_mode = multimodal_mode
        self.file_field = file_field
        self.image_field = image_field
        self.encode_files_base64 = encode_files_base64
        self.fetch_file_urls = fetch_file_urls
        self.max_file_bytes = int(max_file_bytes)
        self._supported_input_types = supported_input_types
        self._supported_output_types = supported_output_types
        self._name = name
        self._description = description
        self._skills = skills or []
        self._provider = provider
        self._documentation_url = documentation_url
        self._icon_url = icon_url
        self._client: httpx.AsyncClient | None = None

    async def invoke(
        self, user_input: str, context_id: str | None = None, **kwargs
    ) -> str | list[Part]:
        """Send message to n8n webhook and return the response.

        Returns:
            str: Text-only response (when multimodal_mode=False).
            list[Part]: Multimodal response with text/files (when multimodal_mode=True).
        """
        context = kwargs.get("context")

        # Build payload with optional multimodal support
        if self.multimodal_mode and context:
            payload = await self._build_multimodal_payload(user_input, context_id, context)
        else:
            payload = self._build_payload(user_input, context_id)

        # Send to n8n webhook
        response = await self._post_with_retry(payload)
        _raise_if_workflow_error(response)

        # Extract response (text or multimodal)
        if self.multimodal_mode:
            return self._extract_response(response)
        else:
            return self._extract_response_text(response)

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    _DEFAULT_INPUT_TYPES = [
        "image/jpeg",
        "image/png",
        "image/gif",
        "image/webp",
        "application/pdf",
        "application/json",
        "application/octet-stream",
    ]
    _DEFAULT_OUTPUT_TYPES = [
        "image/jpeg",
        "image/png",
        "application/pdf",
        "application/json",
    ]

    def get_metadata(self) -> AdapterMetadata:
        """Return adapter metadata for AgentCard generation."""
        input_modes = ["text"]
        output_modes = ["text"]

        # Advertise multimodal capabilities when enabled
        if self.multimodal_mode:
            input_modes.extend(self._supported_input_types or self._DEFAULT_INPUT_TYPES)
            output_modes.extend(self._supported_output_types or self._DEFAULT_OUTPUT_TYPES)

        return AdapterMetadata(
            name=self._name or "N8nAdapter",
            description=self._description,
            skills=self._skills,
            input_modes=input_modes,
            output_modes=output_modes,
            provider=self._provider,
            documentation_url=self._documentation_url,
            icon_url=self._icon_url,
        )

    # ──── Internal: Payload Building ────

    def _build_payload(self, user_input: str, context_id: str | None) -> Dict[str, Any]:
        """Build the webhook payload from user input.

        Priority:
            1. input_mapper (custom function) — highest priority
            2. parse_json_input (auto JSON parsing)
            3. message_field (fallback for plain text)

        In every branch payload_template keys override client-derived fields;
        the JSON and plain-text branches then set the context fields. See the
        class docstring for the full precedence.
        """
        # Priority 1: Custom input_mapper
        if self.input_mapper is not None:
            mapped = apply_input_mapper(self.input_mapper, user_input, context_id)
            return {**self.default_inputs, **mapped, **self.payload_template}

        # Priority 2: Auto JSON parsing
        if self.parse_json_input and user_input.strip().startswith("{"):
            try:
                parsed = json.loads(user_input)
                if isinstance(parsed, dict):
                    payload = {
                        **self.default_inputs,
                        **parsed,
                        **self.payload_template,
                    }
                    self._set_context(payload, context_id)
                    return payload
            except json.JSONDecodeError:
                pass

        # Priority 3: Fallback to message_field
        payload = {
            **self.default_inputs,
            **self.payload_template,
            self.message_field: user_input,
        }
        self._set_context(payload, context_id)
        return payload

    def _set_context(self, payload: Dict[str, Any], context_id: str | None) -> None:
        """Set the context fields so client input cannot replace them.

        Without a payload_template the id goes in ``metadata.context_id``
        (other client metadata keys are kept; a non-dict client ``metadata``
        is replaced). With one it goes in ``context_id`` unless the template
        sets that key itself, and a client ``metadata.context_id`` is
        overwritten unless the template sets ``metadata``.
        """
        metadata = payload.get("metadata")
        if not self.payload_template:
            if metadata is not None and not isinstance(metadata, dict):
                logger.warning(
                    "Replacing non-object client 'metadata' (%s) with context metadata",
                    type(metadata).__name__,
                )
            if not isinstance(metadata, dict):
                metadata = {}
            payload["metadata"] = {**metadata, "context_id": context_id}
            return

        if "context_id" not in self.payload_template:
            payload["context_id"] = context_id
        if (
            "metadata" not in self.payload_template
            and isinstance(metadata, dict)
            and "context_id" in metadata
        ):
            payload["metadata"] = {**metadata, "context_id": context_id}

    async def _build_multimodal_payload(
        self,
        user_input: str,
        context_id: str | None,
        context: RequestContext,
    ) -> Dict[str, Any]:
        """Build webhook payload with files/images from context.message.parts.

        URL parts are passed through as ``uri`` unless fetch_file_urls is set;
        a failed fetch raises instead of dropping the file.
        """
        payload = self._build_payload(user_input, context_id)

        files = []
        images = []

        for part in context.message.parts:
            if not (part.HasField("url") or part.HasField("raw")):
                continue

            file_entry: Dict[str, Any] = {
                "name": part.filename or "file",
                "mime_type": part.media_type,
            }

            if part.HasField("raw") or self.fetch_file_urls:
                if not self.encode_files_base64:
                    raise ValueError(
                        "encode_files_base64=False cannot send file bytes in a JSON "
                        "payload: set it to True, or send only URL parts without "
                        "fetch_file_urls"
                    )
                file_data = await self._fetch_file_content(part)
                file_entry["data"] = base64.b64encode(file_data).decode("utf-8")

            if part.HasField("url"):
                file_entry["uri"] = part.url

            if part.media_type and part.media_type.startswith("image/"):
                images.append(file_entry)
            else:
                files.append(file_entry)

        if files:
            payload[self.file_field] = files
        if images:
            payload[self.image_field] = images

        return payload

    async def _fetch_file_content(self, part: Part) -> bytes:
        """Fetch file content from URL or return embedded raw data.

        Args:
            part: A2A Part with url or raw field set.

        Returns:
            File content as bytes.

        Raises:
            ValueError: The URL is not http/https, the body exceeds
                max_file_bytes, the fetch took longer than ``timeout`` in
                total, or it failed (including any redirect).
        """
        if part.HasField("url"):
            return await self._fetch_url(part.url)
        elif part.HasField("raw"):
            return part.raw
        else:
            raise ValueError(f"Part has no url or raw data: {part}")

    async def _fetch_url(self, url: str) -> bytes:
        """Download a client-supplied URL, capped at max_file_bytes and timeout."""
        task = asyncio.current_task()
        assert task is not None
        try:
            # Not wait_for(): on Python 3.11 it swallows a cancel that lands just
            # as the download ends, and the workflow would still be posted.
            async with asyncio.timeout(self.timeout):
                cancels = task.cancelling()
                try:
                    return await self._download(url)
                finally:
                    # anyio can absorb a cancel, the deadline's or the caller's,
                    # that lands just as the connection opens.
                    if task.cancelling() > cancels:
                        raise asyncio.CancelledError
        except asyncio.TimeoutError as e:
            raise ValueError(f"Fetching file {url} timed out after {self.timeout}s") from e

    async def _download(self, url: str) -> bytes:
        try:
            scheme = httpx.URL(url).scheme
        except httpx.InvalidURL as e:
            raise ValueError(f"Invalid file URL {url!r}: {e}") from e
        if scheme not in ("http", "https"):
            raise ValueError(f"File URL scheme {scheme!r} not allowed: {url}")

        client = await self._get_client()
        limit = self.max_file_bytes
        try:
            async with client.stream("GET", url, follow_redirects=False) as resp:
                resp.raise_for_status()
                declared = resp.headers.get("Content-Length")
                if declared and declared.isdigit() and int(declared) > limit:
                    raise ValueError(f"File at {url} exceeds max_file_bytes ({declared} > {limit})")
                chunks: list[bytes] = []
                size = 0
                async for chunk in resp.aiter_bytes():
                    size += len(chunk)
                    if size > limit:
                        raise ValueError(f"File at {url} exceeds max_file_bytes ({limit})")
                    chunks.append(chunk)
                return b"".join(chunks)
        except httpx.HTTPError as e:
            raise ValueError(f"Failed to fetch file {url}: {e}") from e

    # ──── Internal: HTTP POST with Retry ────

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client (lazy init)."""
        if self._client is None or self._client.is_closed:
            # Expire idle sockets before n8n's (Node's default 5s) keep-alive
            # timeout closes them; a request on a socket the server just
            # closed fails as RemoteProtocolError, which is not retried.
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                limits=httpx.Limits(
                    max_connections=100,
                    max_keepalive_connections=20,
                    keepalive_expiry=2.0,
                ),
            )
        return self._client

    async def _post_with_retry(self, payload: Dict[str, Any]) -> Any:
        """POST to webhook with retry and exponential backoff.

        Error policy:
            - 4xx: no retry, raise ValueError
            - connect failures (request never sent): retry, then raise RuntimeError
            - 5xx / read timeout / other transport errors (reset or dropped
              connection): the workflow may have run, so raise RuntimeError
              at once unless retry_on_server_error
        """
        client = await self._get_client()
        req_id = str(uuid.uuid4())
        headers = {
            "Content-Type": "application/json",
            "X-Request-Id": req_id,
            **self.headers,
        }
        task = asyncio.current_task()
        assert task is not None
        cancels = task.cancelling()

        async def abort_before_send(event_name: str, _info: dict[str, Any]) -> None:
            # anyio can absorb a cancel that lands just as the connection opens.
            # Checking after post() returns is too late: the workflow would
            # already have started.
            if event_name.endswith("send_request_headers.started"):
                self._raise_if_cancel_grew(task, cancels)

        for attempt in range(self.max_retries + 1):
            start = time.monotonic()
            try:
                try:
                    resp = await client.post(
                        self.webhook_url,
                        json=payload,
                        headers=headers,
                        extensions={"trace": abort_before_send},
                    )
                finally:
                    # A cancel absorbed on an attempt that never reached header
                    # send must not be retried as a connect failure.
                    self._raise_if_cancel_grew(task, cancels)
                dur_ms = int((time.monotonic() - start) * 1000)

                if 400 <= resp.status_code < 500:
                    text = (await resp.aread()).decode(errors="ignore")
                    raise ValueError(
                        f"n8n webhook returned {resp.status_code} "
                        f"(req_id={req_id}, {dur_ms}ms): {text[:512]}"
                    )

                resp.raise_for_status()
                return self._decode_body(resp, req_id)

            except HTTPStatusError as e:
                if self.retry_on_server_error and attempt < self.max_retries:
                    await asyncio.sleep(self.backoff * (2**attempt))
                    continue
                raise RuntimeError(
                    f"n8n upstream {e.response.status_code} "
                    f"(req_id={req_id}, attempts={attempt + 1}): {e}"
                ) from e

            except (ConnectError, ConnectTimeout, PoolTimeout) as e:
                # The request was never sent, so retrying cannot re-run the workflow.
                if attempt < self.max_retries:
                    await asyncio.sleep(self.backoff * (2**attempt))
                    continue
                raise RuntimeError(
                    f"n8n upstream unavailable/timeout after retries (req_id={req_id}): {e}"
                ) from e

            except TransportError as e:
                # ReadTimeout, reset or dropped connection, ...: n8n may have
                # received the request and started the workflow.
                if self.retry_on_server_error and attempt < self.max_retries:
                    await asyncio.sleep(self.backoff * (2**attempt))
                    continue
                raise RuntimeError(
                    f"n8n upstream timeout or connection error "
                    f"(req_id={req_id}, attempts={attempt + 1}): {e!r}"
                ) from e

        raise RuntimeError("Unexpected error in retry loop.")

    @staticmethod
    def _raise_if_cancel_grew(task: asyncio.Task[Any], cancels: int) -> None:
        if task.cancelling() > cancels:
            raise asyncio.CancelledError

    # ──── Internal: Response Extraction ────

    @staticmethod
    def _decode_body(resp: httpx.Response, req_id: str) -> Any:
        """Read a 2xx body: parsed JSON, text as written, or None when empty.

        The workflow has already run, so only a body that cannot be trusted
        raises: one declared JSON that does not parse, or undecodable bytes.
        """
        body = resp.content
        if not body.strip():
            return None

        content_type = resp.headers.get("Content-Type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type.endswith(("/json", "+json")):
            try:
                return resp.json()
            except ValueError as e:
                raise RuntimeError(f"n8n returned invalid JSON (req_id={req_id}): {e}") from e

        try:
            text = body.decode(resp.encoding or "utf-8")
        except (UnicodeError, LookupError) as e:
            raise RuntimeError(
                f"n8n returned an undecodable {content_type or 'untyped'} body "
                f"(req_id={req_id}): {e}"
            ) from e

        # Objects and lists mislabelled as text; scalars stay as written.
        candidate = text.removeprefix("\ufeff").lstrip()
        if candidate.startswith(("{", "[")):
            try:
                return json.loads(candidate)
            except ValueError:
                pass
        return text

    def _extract_response_text(self, output: Any) -> str:
        """Extract text from n8n webhook response, joining list items."""
        items = output if isinstance(output, list) else [output]
        texts = [self._extract_text_from_item(item) for item in items]
        return _encodable("\n".join(t for t in texts if t))

    def _extract_text_from_item(self, item: Any) -> str:
        """Extract text from a single n8n output item.

        Excludes file_field/image_field keys from the JSON fallback to avoid
        serializing file metadata as text content.
        """
        if not isinstance(item, dict):
            return _value_text(item)
        for key in ("output", "result", "message", "text", "response", "content"):
            if item.get(key) is not None:
                return _value_text(item[key])
        filtered = {k: v for k, v in item.items() if k not in (self.file_field, self.image_field)}
        if all(v is None for v in filtered.values()):
            return ""
        return json.dumps(filtered, indent=2, ensure_ascii=False)

    def _extract_response(self, output: Any) -> list[Part]:
        """Extract text, then file and image refs from every item."""
        parts: list[Part] = []

        text = self._extract_response_text(output)
        if text:
            parts.append(Part(text=text))

        for item in output if isinstance(output, list) else [output]:
            if isinstance(item, dict):
                parts.extend(self._file_ref_parts(item.get(self.file_field), None))
                parts.extend(self._file_ref_parts(item.get(self.image_field), "image/png"))

        return parts or [Part(text="[Empty response]")]

    def _file_ref_parts(self, refs: Any, default_media_type: str | None) -> list[Part]:
        """Convert response file refs to Parts, skipping unusable ones.

        A ref becomes a url Part when it has ``url``/``uri``, or a raw Part
        when it has base64 ``data``. Refs with neither, invalid base64, or a
        field that is not a list (e.g. ``null``) yield nothing, so no empty
        Part reaches the wire.
        """
        if not isinstance(refs, list):
            return []

        parts: list[Part] = []
        for ref in refs:
            if not isinstance(ref, dict):
                continue
            meta = {
                "filename": self._str_field(ref, "name"),
                "media_type": self._str_field(ref, "mime_type", "mimeType") or default_media_type,
            }
            location = self._str_field(ref, "url", "uri")
            data = ref.get("data")
            if location:
                parts.append(Part(url=location, **meta))
            elif isinstance(data, str) and data:
                try:
                    raw = base64.b64decode(data, validate=True)
                except (binascii.Error, ValueError):
                    logger.warning(
                        "Skipping n8n file ref %r with invalid base64 data",
                        ref.get("name"),
                    )
                    continue
                parts.append(Part(raw=raw, **meta))
            else:
                logger.warning(
                    "Skipping n8n file ref %r with no url, uri or data",
                    ref.get("name"),
                )
        return parts

    @staticmethod
    def _str_field(ref: Dict[str, Any], *keys: str) -> str | None:
        """Return the first non-empty string value among ``keys``."""
        for key in keys:
            value = ref.get(key)
            if isinstance(value, str) and value:
                return _encodable(value)
        return None


# ═══════════════════════════════════════════════════════════════
# v0.1 Adapter (legacy, deprecated — will be removed in v0.3)
# ═══════════════════════════════════════════════════════════════


class N8nAgentAdapter(BaseAgentAdapter):
    """
    Adapter for integrating n8n workflows as A2A agents.

    This adapter forwards A2A message requests to an n8n webhook URL and
    translates the response back to A2A format.

    Supports two execution modes:

    1. **Synchronous Mode** (default):
       - Blocks until the n8n workflow completes
       - Returns a Message with the workflow result
       - Best for quick workflows (< 30 seconds)

    2. **Async Task Mode** (async_mode=True):
       - Returns a Task with state="working" immediately
       - Processes the workflow in the background
       - Clients can poll get_task() for status updates
       - Best for long-running workflows
       - Tasks time out after async_timeout seconds (default: 300)

    **Memory Considerations (Async Mode)**:

    When using InMemoryTaskStore (the default), completed tasks remain in memory
    indefinitely. For production use, either:

    1. Call delete_task() after retrieving completed tasks to free memory
    2. Use DatabaseTaskStore for persistent storage with external cleanup
    3. Implement a periodic cleanup routine for old completed tasks

    Example cleanup pattern::

        task = await adapter.get_task(task_id)
        if task and task.status.state in ("completed", "failed", "canceled"):
            # Process the result...
            await adapter.delete_task(task_id)  # Free memory
    """

    def __init__(
        self,
        webhook_url: str,
        timeout: int = 30,
        headers: Dict[str, str] | None = None,
        max_retries: int = 2,
        backoff: float = 0.25,
        payload_template: Dict[str, Any] | None = None,
        message_field: str = "message",
        async_mode: bool = False,
        task_store: "TaskStore | None" = None,
        async_timeout: int = 300,
        # Flexible input handling parameters
        parse_json_input: bool = True,
        input_mapper: Callable[[str, str | None], Dict[str, Any]] | None = None,
        default_inputs: Dict[str, Any] | None = None,
    ):
        """
        Initialize the n8n adapter.

        Args:
            webhook_url: The n8n webhook URL to send requests to.
            timeout: HTTP request timeout in seconds (default: 30).
            headers: Optional additional HTTP headers to include in requests.
            max_retries: Number of retry attempts for transient failures (default: 2).
            backoff: Base backoff seconds; multiplied by 2**attempt between retries.
            payload_template: Optional base payload dict to merge with message.
                              Use this to add static fields your n8n workflow expects.
            message_field: Field name for the user message (default: "message").
                           Used as fallback when JSON parsing fails or is disabled.
            async_mode: If True, return Task immediately and process in background.
                        If False (default), block until workflow completes.
            task_store: Optional TaskStore for persisting task state. If not provided
                        and async_mode is True, uses InMemoryTaskStore.
            async_timeout: Timeout for async task execution in seconds (default: 300).
            parse_json_input: If True (default), attempt to parse input as JSON and use
                              the parsed dict directly as webhook payload.
            input_mapper: Optional custom function to transform raw input to webhook payload.
                          Signature: (raw_input: str, context_id: str | None) -> dict.
                          When provided, this takes highest priority over other methods.
            default_inputs: Optional dict of default values to merge with parsed inputs.
        """
        self.webhook_url = webhook_url
        self.timeout = timeout
        self.headers = dict(headers) if headers else {}
        self.max_retries = max(0, int(max_retries))
        self.backoff = float(backoff)
        self.payload_template = dict(payload_template) if payload_template else {}
        self.message_field = message_field
        self._client: httpx.AsyncClient | None = None

        # Flexible input handling configuration
        self.parse_json_input = parse_json_input
        self.input_mapper = input_mapper
        self.default_inputs = default_inputs or {}

        # Async task mode configuration
        self.async_mode = async_mode
        self.async_timeout = async_timeout
        self._background_tasks: Dict[str, "asyncio.Task[None]"] = {}
        self._cancelled_tasks: set[str] = set()  # Track cancelled task IDs

        # Initialize task store for async mode
        if async_mode:
            if not _HAS_TASK_STORE:
                raise ImportError(
                    "Async task mode requires the A2A SDK with task support. "
                    "Install with: pip install a2a-sdk"
                )
            self.task_store: "TaskStore" = task_store or InMemoryTaskStore()
        else:
            self.task_store = task_store  # type: ignore

    def _create_minimal_context(self) -> ServerCallContext:
        """Create a minimal ServerCallContext for task store operations."""
        return ServerCallContext()

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None or self._client.is_closed:
            # Use async_timeout for async mode since workflows may take longer
            timeout = self.async_timeout if self.async_mode else self.timeout
            self._client = httpx.AsyncClient(timeout=timeout)
        return self._client

    async def handle(self, params: MessageSendParams) -> Message | Task:
        """
        Handle a non-streaming A2A message request.

        In sync mode (default): Blocks until workflow completes, returns Message.
        In async mode: Returns Task immediately, processes in background.
        """
        if self.async_mode:
            return await self._handle_async(params)
        else:
            return await self._handle_sync(params)

    async def _handle_sync(self, params: MessageSendParams) -> Message:
        """Handle request synchronously - blocks until workflow completes."""
        framework_input = await self.to_framework(params)
        framework_output = await self.call_framework(framework_input, params)
        result = await self.from_framework(framework_output, params)
        # In sync mode, always return Message
        if isinstance(result, Task):
            # Extract message from completed task if needed
            if result.status and result.status.message:
                return result.status.message
            # Fallback: create a message from task
            return Message(
                role=Role.ROLE_AGENT,
                message_id=str(uuid.uuid4()),
                context_id=result.context_id,
                parts=[Part(text="Task completed")],
            )
        return result

    async def _handle_async(self, params: MessageSendParams) -> Task:
        """
        Handle request asynchronously - returns Task immediately, processes in background.

        1. Creates a Task with state="working"
        2. Saves the task to the TaskStore
        3. Starts a background coroutine to execute the workflow
        4. Returns the Task immediately
        """
        # Generate IDs
        task_id = str(uuid.uuid4())
        context_id = self.extract_context_id(params) or str(uuid.uuid4())

        # Extract the initial message for history
        initial_message = None
        if hasattr(params, "message") and params.message:
            initial_message = params.message

        # Create initial task with "working" state
        now = datetime.now(timezone.utc)
        task = Task(
            id=task_id,
            context_id=context_id,
            status=TaskStatus(
                state=TaskState.TASK_STATE_WORKING,
                timestamp=now,
            ),
            history=[initial_message] if initial_message else None,
        )

        # Save initial task state
        await self.task_store.save(task, self._create_minimal_context())
        logger.debug("Created async task %s with state=working", task_id)

        # Start background processing with timeout
        bg_task = asyncio.create_task(
            self._execute_workflow_with_timeout(task_id, context_id, params)
        )
        self._background_tasks[task_id] = bg_task

        # Clean up background task reference when done and handle exceptions
        def _on_task_done(t: "asyncio.Task[None]") -> None:
            self._background_tasks.pop(task_id, None)
            self._cancelled_tasks.discard(task_id)
            # Check for unhandled exceptions (shouldn't happen, but log if they do)
            if not t.cancelled():
                exc = t.exception()
                if exc:
                    logger.error(
                        "Unhandled exception in background task %s: %s",
                        task_id,
                        exc,
                    )

        bg_task.add_done_callback(_on_task_done)

        return task

    async def _execute_workflow_with_timeout(
        self,
        task_id: str,
        context_id: str,
        params: MessageSendParams,
    ) -> None:
        """
        Execute the workflow with a timeout wrapper.

        This ensures that long-running workflows don't hang indefinitely.
        """
        try:
            await asyncio.wait_for(
                self._execute_workflow_background(task_id, context_id, params),
                timeout=self.async_timeout,
            )
        except asyncio.TimeoutError:
            # Check if task was cancelled (don't overwrite canceled state)
            if task_id in self._cancelled_tasks:
                logger.debug("Task %s was cancelled, not marking as failed", task_id)
                return

            logger.error("Task %s timed out after %s seconds", task_id, self.async_timeout)
            now = datetime.now(timezone.utc)
            error_message = Message(
                role=Role.ROLE_AGENT,
                message_id=str(uuid.uuid4()),
                context_id=context_id,
                parts=[Part(text=f"Workflow timed out after {self.async_timeout} seconds")],
            )

            timeout_task = Task(
                id=task_id,
                context_id=context_id,
                status=TaskStatus(
                    state=TaskState.TASK_STATE_FAILED,
                    message=error_message,
                    timestamp=now,
                ),
            )
            await self.task_store.save(timeout_task, self._create_minimal_context())

    async def _execute_workflow_background(
        self,
        task_id: str,
        context_id: str,
        params: MessageSendParams,
    ) -> None:
        """
        Execute the n8n workflow in the background and update task state.

        This runs as a background coroutine after the initial Task is returned.
        """
        try:
            logger.debug("Starting background execution for task %s", task_id)

            # Execute the workflow (this may take a while)
            framework_input = await self.to_framework(params)
            framework_output = await self.call_framework(framework_input, params)

            # Check if task was cancelled during execution
            if task_id in self._cancelled_tasks:
                logger.debug("Task %s was cancelled during execution, not updating state", task_id)
                return

            # Convert to message
            response_text = self._extract_response_text(framework_output)
            response_message = Message(
                role=Role.ROLE_AGENT,
                message_id=str(uuid.uuid4()),
                context_id=context_id,
                parts=[Part(text=response_text)],
            )

            # Build history
            history = []
            if hasattr(params, "message") and params.message:
                history.append(params.message)
            history.append(response_message)

            # Update task to completed state with artifacts (A2A compliant)
            now = datetime.now(timezone.utc)
            completed_task = Task(
                id=task_id,
                context_id=context_id,
                status=TaskStatus(
                    state=TaskState.TASK_STATE_COMPLETED,
                    message=response_message,
                    timestamp=now,
                ),
                history=history,
                artifacts=[
                    Artifact(
                        artifact_id=str(uuid.uuid4()),
                        name="response",
                        parts=[Part(text=response_text)],
                    )
                ],
            )

            await self.task_store.save(completed_task, self._create_minimal_context())
            logger.debug("Task %s completed successfully", task_id)

        except asyncio.CancelledError:
            # Task was cancelled - don't update state, cancel_task() handles it
            logger.debug("Task %s was cancelled", task_id)
            raise  # Re-raise to properly cancel the task

        except Exception as e:
            # Check if task was cancelled (don't overwrite canceled state)
            if task_id in self._cancelled_tasks:
                logger.debug("Task %s was cancelled, not marking as failed", task_id)
                return

            # Update task to failed state
            logger.error("Task %s failed: %s", task_id, e)
            now = datetime.now(timezone.utc)
            error_message = Message(
                role=Role.ROLE_AGENT,
                message_id=str(uuid.uuid4()),
                context_id=context_id,
                parts=[Part(text=f"Workflow failed: {str(e)}")],
            )

            failed_task = Task(
                id=task_id,
                context_id=context_id,
                status=TaskStatus(
                    state=TaskState.TASK_STATE_FAILED,
                    message=error_message,
                    timestamp=now,
                ),
            )

            await self.task_store.save(failed_task, self._create_minimal_context())

    def _extract_response_text(self, framework_output: Dict[str, Any] | list) -> str:
        """Extract response text from n8n webhook output."""
        if isinstance(framework_output, list):
            if len(framework_output) == 0:
                return ""
            elif len(framework_output) == 1:
                return self._extract_text_from_item(framework_output[0])
            else:
                texts = []
                for item in framework_output:
                    if isinstance(item, dict):
                        text = self._extract_text_from_item(item)
                        if text:
                            texts.append(text)
                return "\n".join(texts) if texts else json.dumps(framework_output, indent=2)
        elif isinstance(framework_output, dict):
            return self._extract_text_from_item(framework_output)
        else:
            return str(framework_output)

    # ---------- Input mapping ----------

    async def to_framework(self, params: MessageSendParams) -> Dict[str, Any]:
        """
        Build the n8n webhook payload from A2A params.

        Processing priority:
        1. input_mapper (custom function) - highest priority
        2. parse_json_input (auto JSON parsing)
        3. message_field (fallback for plain text)

        Args:
            params: A2A message parameters.

        Returns:
            dict with the user message and any configured template fields.
        """
        # Use base class utility for raw input extraction
        raw_input = self.extract_raw_input(params)
        context_id = self.extract_context_id(params)

        # Priority 1: Custom input_mapper function (highest priority)
        if self.input_mapper is not None:
            try:
                mapped_inputs = self.input_mapper(raw_input, context_id)
                logger.debug("Used input_mapper to transform input")
                # Merge: payload_template < default_inputs < mapped_inputs
                return {
                    **self.payload_template,
                    **self.default_inputs,
                    **mapped_inputs,
                }
            except Exception as e:
                logger.warning("input_mapper failed: %s, falling back", e)

        # Priority 2: Auto JSON parsing
        if self.parse_json_input:
            parsed = self.try_parse_json(raw_input)
            if parsed is not None:
                logger.debug("Parsed JSON input")
                # Merge: payload_template < default_inputs < parsed
                return {
                    **self.payload_template,
                    **self.default_inputs,
                    **parsed,
                }

        # Priority 3: Fallback to simple text mapping with message_field
        logger.debug("Using message_field '%s' fallback for plain text input", self.message_field)
        return self._build_default_payload(raw_input, context_id)

    def _build_default_payload(self, user_message: str, context_id: str | None) -> Dict[str, Any]:
        """Build default payload with message_field."""
        # Build payload with custom template support
        payload: Dict[str, Any] = {
            **self.payload_template,  # Start with template (e.g., {"name": "A2A Agent"})
            **self.default_inputs,  # Add default inputs
            self.message_field: user_message,  # Add message with custom field name
        }

        # Add metadata only if not using custom template
        if not self.payload_template:
            payload["metadata"] = {
                "context_id": context_id,
            }
        else:
            # With custom template, add context_id at root if not already present
            if "context_id" not in payload:
                payload["context_id"] = context_id

        return payload

    # ---------- Framework call ----------

    async def call_framework(
        self, framework_input: Dict[str, Any], params: MessageSendParams
    ) -> Dict[str, Any] | list:
        """
        Execute the n8n workflow by POSTing to the webhook URL with retries/backoff.

        Error policy:
          - 4xx: no retry, raise ValueError with a concise message (likely bad request/user/config).
          - 5xx / network timeouts / connect errors: retry with exponential backoff, then raise RuntimeError.
        """
        client = await self._get_client()
        req_id = str(uuid.uuid4())
        headers = {
            "Content-Type": "application/json",
            "X-Request-Id": req_id,
            **self.headers,
        }

        for attempt in range(self.max_retries + 1):
            start = time.monotonic()
            try:
                resp = await client.post(
                    self.webhook_url,
                    json=framework_input,
                    headers=headers,
                )
                dur_ms = int((time.monotonic() - start) * 1000)

                # Explicitly surface 4xx without retry.
                if 400 <= resp.status_code < 500:
                    text = (await resp.aread()).decode(errors="ignore")
                    raise ValueError(
                        f"n8n webhook returned {resp.status_code} "
                        f"(req_id={req_id}, {dur_ms}ms): {text[:512]}"
                    )

                # For 5xx, httpx will raise in raise_for_status().
                resp.raise_for_status()
                return resp.json()

            except HTTPStatusError as e:
                # Only 5xx should reach here (4xx is handled above).
                if attempt < self.max_retries:
                    await asyncio.sleep(self.backoff * (2**attempt))
                    continue
                raise RuntimeError(f"n8n upstream 5xx after retries (req_id={req_id}): {e}") from e

            except (ConnectError, ReadTimeout) as e:
                if attempt < self.max_retries:
                    await asyncio.sleep(self.backoff * (2**attempt))
                    continue
                raise RuntimeError(
                    f"n8n upstream unavailable/timeout after retries (req_id={req_id}): {e}"
                ) from e

        # Should never reach here, but keeps type-checkers happy.
        raise RuntimeError("Unexpected error in call_framework retry loop.")

    # ---------- Output mapping ----------

    async def from_framework(
        self, framework_output: Dict[str, Any] | list, params: MessageSendParams
    ) -> Message | Task:
        """
        Convert n8n webhook response to A2A Message.

        Handles both n8n response formats:
        - Single object: {"output": "..."} (first entry only)
        - Array of objects: [{"output": "..."}, ...] (all entries)

        Args:
            framework_output: JSON response from n8n (dict or list).
            params: Original A2A parameters.

        Returns:
            A2A Message with the n8n response text.
        """
        # Handle array format (all entries from last node)
        if isinstance(framework_output, list):
            if len(framework_output) == 0:
                response_text = ""
            elif len(framework_output) == 1:
                # Single item in array - extract it
                response_text = self._extract_text_from_item(framework_output[0])
            else:
                # Multiple items - combine all outputs
                texts = []
                for item in framework_output:
                    if isinstance(item, dict):
                        text = self._extract_text_from_item(item)
                        if text:
                            texts.append(text)
                response_text = (
                    "\n".join(texts) if texts else json.dumps(framework_output, indent=2)
                )
        elif isinstance(framework_output, dict):
            # Handle single object format (first entry only)
            response_text = self._extract_text_from_item(framework_output)
        else:
            # Fallback for unexpected types
            response_text = str(framework_output)

        # Use base class utility for context_id extraction
        context_id = self.extract_context_id(params)

        return Message(
            role=Role.ROLE_AGENT,
            message_id=str(uuid.uuid4()),
            context_id=context_id,
            parts=[Part(text=response_text)],
        )

    def _extract_text_from_item(self, item: Dict[str, Any]) -> str:
        """
        Extract text content from a single n8n output item.

        Checks common field names in order of priority.

        Args:
            item: A dictionary from n8n workflow output.

        Returns:
            Extracted text string.
        """
        if not isinstance(item, dict):
            return str(item)
        if "output" in item:
            return str(item["output"])
        elif "result" in item:
            return str(item["result"])
        elif "message" in item:
            return str(item["message"])
        elif "text" in item:
            return str(item["text"])
        elif "response" in item:
            return str(item["response"])
        elif "content" in item:
            return str(item["content"])
        else:
            # Fallback: serialize entire item as JSON
            return json.dumps(item, indent=2)

    # ---------- Async Task Support ----------

    def supports_async_tasks(self) -> bool:
        """Check if this adapter supports async task execution."""
        return self.async_mode

    async def get_task(self, task_id: str) -> Task | None:
        """
        Get the current status of a task by ID.

        This method is used for polling task status in async task execution mode.

        Args:
            task_id: The ID of the task to retrieve

        Returns:
            The Task object with current status, or None if not found

        Raises:
            RuntimeError: If async mode is not enabled
        """
        if not self.async_mode:
            raise RuntimeError(
                "get_task() is only available in async mode. "
                "Initialize adapter with async_mode=True"
            )

        task = await self.task_store.get(task_id, self._create_minimal_context())
        if task:
            logger.debug("Retrieved task %s with state=%s", task_id, task.status.state)
        else:
            logger.debug("Task %s not found", task_id)
        return task

    async def delete_task(self, task_id: str) -> bool:
        """
        Delete a task from the task store.

        This can be used to clean up completed/failed tasks to prevent memory leaks
        when using InMemoryTaskStore. Only tasks in terminal states (completed,
        failed, canceled) should be deleted.

        Args:
            task_id: The ID of the task to delete

        Returns:
            True if the task was deleted, False if not found or still running

        Raises:
            RuntimeError: If async mode is not enabled
            ValueError: If the task is still running (not in a terminal state)
        """
        if not self.async_mode:
            raise RuntimeError(
                "delete_task() is only available in async mode. "
                "Initialize adapter with async_mode=True"
            )

        task = await self.task_store.get(task_id, self._create_minimal_context())
        if not task:
            return False

        # Only allow deletion of tasks in terminal states
        terminal_states = {
            TaskState.TASK_STATE_COMPLETED,
            TaskState.TASK_STATE_FAILED,
            TaskState.TASK_STATE_CANCELED,
        }
        if task.status.state not in terminal_states:
            raise ValueError(
                f"Cannot delete task {task_id} with state={task.status.state}. "
                f"Only tasks in terminal states (completed, failed, canceled) can be deleted."
            )

        await self.task_store.delete(task_id, self._create_minimal_context())
        logger.debug("Deleted task %s", task_id)
        return True

    async def cancel_task(self, task_id: str) -> Task | None:
        """
        Attempt to cancel a running task.

        Note: This only cancels the background asyncio task. If the HTTP request
        to n8n is already in flight, it cannot be cancelled on the n8n side.

        Args:
            task_id: The ID of the task to cancel

        Returns:
            The updated Task object with state="canceled", or None if not found
        """
        if not self.async_mode:
            raise RuntimeError(
                "cancel_task() is only available in async mode. "
                "Initialize adapter with async_mode=True"
            )

        # Mark task as cancelled to prevent race conditions
        self._cancelled_tasks.add(task_id)

        # Cancel the background task if still running and wait for it
        bg_task = self._background_tasks.get(task_id)
        if bg_task and not bg_task.done():
            bg_task.cancel()
            logger.debug("Cancelling background task for %s", task_id)
            # Wait for the task to actually finish
            try:
                await bg_task
            except asyncio.CancelledError:
                pass  # Expected when task is cancelled
            except Exception:
                pass  # Task may have failed, we're cancelling anyway

        # Update task state to canceled
        task = await self.task_store.get(task_id, self._create_minimal_context())
        if task:
            now = datetime.now(timezone.utc)
            canceled_task = Task(
                id=task_id,
                context_id=task.context_id,
                status=TaskStatus(
                    state=TaskState.TASK_STATE_CANCELED,
                    timestamp=now,
                ),
                history=task.history,
            )
            await self.task_store.save(canceled_task, self._create_minimal_context())
            logger.debug("Task %s marked as canceled", task_id)
            return canceled_task

        return None

    # ---------- Lifecycle ----------

    async def close(self) -> None:
        """Close the HTTP client and cancel pending background tasks."""
        # Mark all tasks as cancelled to prevent state updates
        for task_id in self._background_tasks:
            self._cancelled_tasks.add(task_id)

        # Cancel all pending background tasks
        tasks_to_cancel = []
        for task_id, bg_task in list(self._background_tasks.items()):
            if not bg_task.done():
                bg_task.cancel()
                tasks_to_cancel.append(bg_task)
                logger.debug("Cancelling background task %s during close", task_id)

        # Wait for all cancelled tasks to complete
        if tasks_to_cancel:
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)

        self._background_tasks.clear()
        self._cancelled_tasks.clear()

        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()

    def supports_streaming(self) -> bool:
        """This adapter does not support streaming responses."""
        return False
