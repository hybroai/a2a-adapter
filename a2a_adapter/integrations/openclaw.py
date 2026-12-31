"""
OpenClaw adapter for A2A Protocol.

This adapter enables OpenClaw agents to be exposed as A2A-compliant agents
by wrapping the OpenClaw CLI as a subprocess.

Contains:
    - OpenClawAdapter (v0.2): New simplified interface based on BaseA2AAdapter
    - OpenClawAgentAdapter (v0.1): Legacy interface, deprecated
"""

from __future__ import annotations

import asyncio
from asyncio.subprocess import PIPE, Process as AsyncProcess
import hashlib
import json
import logging
import math
import os
import re
import time
import uuid
from collections import Counter
from contextlib import aclosing
from datetime import datetime, timezone
from collections.abc import AsyncGenerator, Sequence
from typing import Any, Dict
from urllib.parse import urlsplit

import httpx
from google.protobuf.json_format import MessageToDict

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
    from a2a.types import FilePart, FileWithUri
except ImportError:
    FilePart = None  # type: ignore
    FileWithUri = None  # type: ignore

try:
    from a2a.types import TaskPushNotificationConfig as PushNotificationConfig
except ImportError:
    try:
        from a2a.types import PushNotificationConfig
    except ImportError:
        PushNotificationConfig = None  # type: ignore

try:
    from a2a.types import SendMessageRequest as MessageSendParams
except ImportError:
    MessageSendParams = None  # type: ignore

from .._file_input import (
    FILE_SUFFIXES,
    _in_worker,
    prompt_with_files,
    read_files,
    staged_files,
)
from .._image_input import (
    ImageInputPolicy,
    allowed_types,
    has_attachments,
    message_text_for_images,
)
from .._net import is_public_ip
from ..adapter import BaseAgentAdapter
from ..base_adapter import (
    AdapterMetadata,
    BaseA2AAdapter,
    CommandResult,
    ParseResult,
)
from ..exceptions import CancelledByAdapterError, UserFacingError

# Lazy import for TaskStore to avoid hard dependency
try:
    from a2a.server.tasks import InMemoryTaskStore, TaskStore
    from a2a.server.context import ServerCallContext

    _HAS_TASK_STORE = True
except ImportError:
    _HAS_TASK_STORE = False
    TaskStore = None  # type: ignore
    InMemoryTaskStore = None  # type: ignore
    ServerCallContext = None  # type: ignore

logger = logging.getLogger(__name__)

# Valid thinking levels for OpenClaw
VALID_THINKING_LEVELS = {"off", "minimal", "low", "medium", "high", "xhigh"}

# Longest JSON rendering of a structured error value kept in a failure message.
_ERROR_JSON_MAX_LEN = 500

# Media types for the file extensions OpenClawAdapter labels; any other
# extension is sent as application/octet-stream. SVG is left out: a client
# that renders it inline could run the script it carries.
_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
}
_DEFAULT_MEDIA_TYPE = "application/octet-stream"
_MEDIA_OUTPUT_MODES = ["text", *sorted(set(_MEDIA_TYPES.values())), _DEFAULT_MEDIA_TYPE]
# Domains a client would reach on its own machine or network, never a public
# attachment URL. Single-label names (localhost, metadata, ...) are rejected
# separately.
_PRIVATE_MEDIA_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".localdomain", ".home.arpa")
# A host whose last label is a number is parsed as IPv4 by URL clients
# (WHATWG "ends in a number"), e.g. 2130706433, 0x7f000001 or 127.1.
_IPV4_NUMBER_LABEL_RE = re.compile(r"[0-9]+|0x[0-9a-f]*")
_MEDIA_UNAVAILABLE = "OpenClaw returned media that A2A clients cannot access."
_GATEWAY_UNREACHABLE = (
    "Could not reach OpenClaw's Gateway. Start it, or start this server with --local."
)
_LOCAL_REFUSED = (
    "OpenClaw refused a --local run, usually because its Gateway or another OpenClaw "
    "command is running. Stop it, or start this server without --local."
)
# How OpenClaw begins its message about a turn that it did not start.
_NOT_STARTED = {
    "Gateway not reachable at ": _GATEWAY_UNREACHABLE,
    "Cannot admit agent --local": _LOCAL_REFUSED,
    "Another local OpenClaw command": _LOCAL_REFUSED,
}
# Seconds the CLI gets to stop its turn in the Gateway. It normally takes a
# fraction of one; it tries for longer when the Gateway does not answer.
_GATEWAY_STOP_GRACE = 5.0


def _media_refs(payload: Dict[str, Any]) -> list[str] | None:
    """A payload's media references: ``mediaUrls`` in order, then ``mediaUrl``.

    References are trimmed and blank ones dropped. Returns None if either
    field has the wrong type.
    """
    urls = payload.get("mediaUrls")
    url = payload.get("mediaUrl")
    if urls is None:
        urls = []
    if not isinstance(urls, list) or not all(isinstance(u, str) for u in urls):
        return None
    if url is not None and not isinstance(url, str):
        return None
    refs = (ref.strip() for ref in (*urls, url or ""))
    return [ref for ref in refs if ref]


def _media_skip_reason(ref: str) -> str | None:
    """Why ``ref`` cannot be sent to A2A clients as a URL, or None if it can.

    Only a public ``https`` URL qualifies. Nothing is fetched or resolved,
    so the checks are on the text alone and fail closed: local paths,
    other schemes, credentials, and hosts a client would resolve to its own
    machine or network are all skipped.
    """
    if any(ch <= " " or "\x7f" <= ch <= "\x9f" or ch == "\\" or ch.isspace() for ch in ref):
        return "invalid"
    try:
        url = urlsplit(ref)
    except ValueError:
        return "invalid"
    if url.scheme != "https" or not url.hostname:
        return "scheme"
    if url.username is not None or url.password is not None:
        return "credentials"
    try:
        url.port  # raises ValueError for a malformed or out-of-range port
    except ValueError:
        return "invalid"
    # Normalise the host before checking it (the URL itself is sent unchanged).
    # httpx applies strict IDNA 2008: Unicode dots such as U+3002 become ".",
    # and characters URL clients would map or drop (fullwidth forms, U+2064)
    # are rejected, so the host checked is the host a client would reach.
    try:
        host = httpx.URL(ref).raw_host.decode("ascii").removesuffix(".")
    except (httpx.InvalidURL, UnicodeDecodeError):
        return "host"
    if not host or not all(host.split(".")):  # an empty label: not a public name
        return "host"
    if "%" in host:  # clients percent-decode hosts: %6c%6fcalhost is localhost
        return "host"
    if host.endswith(_PRIVATE_MEDIA_HOST_SUFFIXES):
        return "host"
    try:
        return None if is_public_ip(host) else "host"
    except ValueError:
        pass
    if _IPV4_NUMBER_LABEL_RE.fullmatch(host.rpartition(".")[2]):
        return "host"
    if "." not in host:  # resolves only through /etc/hosts or a DNS search domain
        return "host"
    return None


def _extract_openclaw_status_hint(framework_output: Dict[str, Any]) -> str | None:
    """Extract a human-readable completion hint from OpenClaw metadata."""
    meta = framework_output.get("meta")
    if not isinstance(meta, dict):
        return None

    stop_reason = meta.get("stopReason")
    if isinstance(stop_reason, str) and stop_reason.strip():
        return f"OpenClaw completed without visible output (stop reason: {stop_reason.strip()})"

    warning = meta.get("warning")
    if isinstance(warning, str) and warning.strip():
        return warning.strip()

    return None


def _openclaw_error_text(value: Any) -> str | None:
    """Describe an error field's value, or return None if it reports no error."""
    if isinstance(value, str):
        return value.strip() or None
    if not value:
        return None
    if isinstance(value, dict):
        for key in ("message", "kind"):
            text = value.get(key)
            if isinstance(text, str) and text.strip():
                return text.strip()
    return json.dumps(value, ensure_ascii=False)[:_ERROR_JSON_MAX_LEN]


def _has_visible_payload(framework_output: Dict[str, Any]) -> bool:
    """Whether any payload carries text or media the user would see."""
    payloads = framework_output.get("payloads")
    if not isinstance(payloads, list):
        return False
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        text = payload.get("text")
        if (isinstance(text, str) and text.strip()) or payload.get("mediaUrl"):
            return True
        if payload.get("mediaUrls"):
            return True
    return False


def _all_payloads_failed(framework_output: Dict[str, Any]) -> str | None:
    """Describe a run whose every payload is explicitly marked as an error."""
    payloads = framework_output.get("payloads")
    if not isinstance(payloads, list) or not payloads:
        return None
    if not all(isinstance(p, dict) and p.get("isError") is True for p in payloads):
        return None
    texts = [p["text"].strip() for p in payloads if isinstance(p.get("text"), str)]
    return "\n\n".join(t for t in texts if t) or "Every OpenClaw payload was marked as an error"


def _extract_openclaw_failure_message(
    framework_output: Dict[str, Any], *, exit_failed: bool = False
) -> str | None:
    """Best-effort extraction of an explicit failure from OpenClaw JSON.

    Only structured fields count; payload text is never inspected, so an
    answer that talks about an error is not a failure. A top-level
    ``message`` is too generic to outrank a visible answer, so it only counts
    when there is none or when the run already failed (``exit_failed``).
    """
    for key in ("error", "error_message"):
        text = _openclaw_error_text(framework_output.get(key))
        if text:
            return text

    if exit_failed or not _has_visible_payload(framework_output):
        message = framework_output.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()

    meta = framework_output.get("meta")
    if isinstance(meta, dict):
        for key in ("error", "error_message"):
            text = _openclaw_error_text(meta.get(key))
            if text:
                return text
    return _all_payloads_failed(framework_output)


def _openclaw_reply(output: Dict[str, Any]) -> Dict[str, Any]:
    """The turn's reply in the CLI's JSON, in the form ``--local`` prints it.

    The Gateway's reply holds it under ``result``, next to the ``status`` of
    the run; one that did not succeed becomes an ``error``. An agent that
    waited for its subagents answers a second time, in ``followUpPayloads``.
    """
    reply = dict(output)
    result = output.get("result")
    if isinstance(result, dict):
        reply = dict(result)
        if _openclaw_error_text(output.get("error")):
            reply["error"] = output["error"]
    status = output.get("status")
    if isinstance(status, str) and status not in ("ok", "completed"):
        # Last the summary: often it is only "failed".
        summary = _openclaw_error_text(output.get("summary"))
        reply["error"] = _extract_openclaw_failure_message(reply) or (
            f"{status}: {summary}" if summary else f"the run ended with status {status}"
        )
    follow_up = output.get("followUpPayloads")
    payloads = reply.get("payloads", [])
    if isinstance(follow_up, list) and isinstance(payloads, list):
        reply["payloads"] = payloads + follow_up
    return reply


def _extract_json_from_output(stdout_text: str) -> dict:
    """Extract JSON object from stdout that may contain prefix text.

    OpenClaw CLI may output warning/info messages to stdout before the JSON
    (e.g., "web_search: no provider configured..."). This function finds the
    first '{' and parses from there.

    Args:
        stdout_text: Raw stdout text from OpenClaw CLI

    Returns:
        Parsed JSON dict

    Raises:
        RuntimeError: If no valid JSON object is found
    """
    if not stdout_text:
        raise RuntimeError("OpenClaw command returned empty output")

    # Try parsing as-is first (fast path)
    try:
        return json.loads(stdout_text)
    except json.JSONDecodeError:
        pass

    # Find the first '{' and use raw_decode to extract exactly one JSON object
    json_start = stdout_text.find("{")
    if json_start == -1:
        raise RuntimeError(f"OpenClaw output does not contain JSON object: {stdout_text[:200]}")

    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(stdout_text, json_start)
        return obj
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Failed to parse OpenClaw JSON output: {e}") from e


# Regex for sanitizing session IDs (matches OpenClaw's VALID_ID_RE pattern)
# OpenClaw session IDs must be alphanumeric with underscores/hyphens, max 64 chars
_INVALID_SESSION_CHARS_RE = re.compile(r"[^a-z0-9_-]+")
_SESSION_ID_MAX_LEN = 64
_SESSION_HASH_HEX = 24
# Context IDs the session ID can carry unchanged. Anything else is hashed.
_VERBATIM_CONTEXT_RE = re.compile(r"[a-z0-9_](?:[a-z0-9_-]*[a-z0-9_])?")
# A verbatim ID shaped like this could equal a hashed one, so it is hashed too.
_HASHED_FORM_RE = re.compile(rf".*-h-[0-9a-f]{{{_SESSION_HASH_HEX}}}")


def _context_session_id(prefix: str, context_id: str | None) -> str:
    """Map an A2A context ID to its own OpenClaw session ID.

    OpenClaw session IDs must match ``^[a-z0-9][a-z0-9_-]{0,63}$``. A context
    ID that fits as it is gives ``<prefix>-<context_id>``. Any other gets a
    readable head (for people reading session files) and a digest of the
    prefix and the context ID, so two contexts never share a session or its
    per-conversation lock. A missing context ID gives the default session.
    """
    if not context_id:
        return prefix
    verbatim = f"{prefix}-{context_id}"
    if (
        len(verbatim) <= _SESSION_ID_MAX_LEN
        and _VERBATIM_CONTEXT_RE.fullmatch(context_id)
        and not _HASHED_FORM_RE.fullmatch(verbatim)
    ):
        return verbatim
    # The digest covers the prefix because the head may truncate it.
    digest = hashlib.sha256(f"{prefix}\0{context_id}".encode("utf-8")).hexdigest()
    tail = f"-h-{digest[:_SESSION_HASH_HEX]}"
    readable = _INVALID_SESSION_CHARS_RE.sub("-", verbatim.lower()).strip("-_")
    head = readable[: _SESSION_ID_MAX_LEN - len(tail)].rstrip("-_") or "a2a"
    return f"{head}{tail}"


# ═══════════════════════════════════════════════════════════════
# v0.2 Adapter (new, recommended)
# ═══════════════════════════════════════════════════════════════


class OpenClawAdapter(BaseA2AAdapter):
    """Adapter for OpenClaw agents via the CLI.

    Wraps the ``openclaw agent --json`` command as a subprocess on
    BaseA2AAdapter's subprocess runtime, parses the JSON output, and returns
    the response text. The runtime tracks one process per task, so
    ``cancel()`` stops only that task's child and the task ends as canceled.

    OpenClaw's Gateway must be running: it runs the turns, with its own
    environment and workspace. On cancel, timeout and shutdown the CLI gets a
    SIGTERM and a few seconds to stop its turn there; a SIGKILL alone would
    leave the turn running.

    ``local=True`` runs each turn inside the CLI instead (``--local``), for an
    OpenClaw without a Gateway. OpenClaw allows only one such run at a time and
    none next to a Gateway, so turns of all conversations wait for each other.

    The prompt is written to the child's stdin (``--message-file -``) rather
    than passed in argv, so prompts larger than the OS argument limit work.
    This needs an OpenClaw release that supports ``--message-file``; OpenClaw
    rejects prompts over 4 MiB.

    A run that reports an error in its JSON output ends the task as failed,
    even when the process exits with code 0.

    With ``media_output=True`` the media OpenClaw attaches to its reply
    (``mediaUrls`` / ``mediaUrl``) is returned as URL parts alongside the
    text, in payload order. Only public ``https`` URLs are sent; local paths
    and other references are skipped and logged as counts. A reply whose
    only content is media that could not be sent fails.

    The CLI takes only text, so with ``image_input=True`` or ``file_input=True``
    the files of a message go through a private, git-ignored folder in
    ``working_directory``, named in the prompt and removed when the command has
    ended. The agent opens them itself: OpenClaw must run on this machine as
    the same user, without a sandbox, and ``working_directory`` should be the
    agent's workspace. The adapter cannot check that. This follows the source
    of OpenClaw 2026.12.25 and is tested with a fake CLI only, not with the
    real one.

    Each context ID gets its own OpenClaw session: ``<session_id>-<context_id>``
    when the context ID is valid as it is and the result fits in 64 characters,
    otherwise a readable head plus a digest. A verbatim ID keeps ``session_id``
    exactly as given, so it must follow OpenClaw's rule itself.

    Example::

        from a2a_adapter import OpenClawAdapter, serve_agent

        adapter = OpenClawAdapter(
            session_id="my-session",
            agent_id="main",
            thinking="low",
        )
        serve_agent(adapter, port=9005)
    """

    _rejects_attachments = True

    # The CLI may run itself again in a session of its own, and so do its tools.
    _kill_detached_descendants = True

    def __init__(
        self,
        session_id: str | None = None,
        agent_id: str | None = None,
        thinking: str = "low",
        timeout: int = 600,
        openclaw_path: str = "openclaw",
        cli_args: Sequence[str] | None = None,
        working_directory: str | None = None,
        env_vars: Dict[str, str] | None = None,
        name: str = "",
        description: str = "",
        skills: list[dict] | None = None,
        provider: dict | None = None,
        documentation_url: str | None = None,
        icon_url: str | None = None,
        media_output: bool = False,
        local: bool = False,
        *,
        image_input: bool = False,
        image_mime_types: Sequence[str] | None = None,
        file_input: bool = False,
        file_mime_types: Sequence[str] | None = None,
    ) -> None:
        """Initialize the OpenClaw adapter.

        Args:
            session_id: Session ID for conversation continuity.
                Auto-generates a unique ID if not provided.
            agent_id: OpenClaw agent ID. Uses default agent if not provided.
            thinking: Thinking level (off/minimal/low/medium/high/xhigh).
            timeout: Command timeout in seconds (default: 600).
            openclaw_path: Path to the openclaw binary (default: "openclaw").
            cli_args: Extra arguments inserted after ``openclaw agent``.
            working_directory: Working directory for the subprocess.
                Defaults to the current directory at construction time.
                With ``image_input`` or ``file_input``, the workspace of the
                agent (``openclaw agents list`` shows it).
            env_vars: Additional environment variables for the subprocess (the
                Gateway does not see them).
            name: Optional agent name for AgentCard generation.
            description: Optional agent description for AgentCard generation.
            skills: Optional list of skill dicts for AgentCard generation.
                Each dict may contain: id, name, description, tags, examples.
            provider: Optional dict with 'organization' and 'url' keys.
            documentation_url: Optional URL to the agent's documentation.
            icon_url: Optional URL to an icon for the agent.
            media_output: Return media attached to OpenClaw's reply as A2A
                URL parts and list the media types in the Agent Card's
                output modes (default: False, text only).
            local: Run turns inside the CLI, one at a time, instead of in
                OpenClaw's Gateway (default: False). Needs the Gateway stopped.
            image_input: Accept static inline images next to a text prompt
                (default: False). Requires the ``images`` extra and a model
                that takes images; the adapter cannot check the model. Only
                enable it for clients you trust.
            image_mime_types: Optional subset of PNG, JPEG, WebP and GIF.
                Requires ``image_input=True``.
            file_input: Accept inline text files next to a text prompt
                (default: False). Only enable it for clients you trust: a file
                can hold instructions the agent follows.
            file_mime_types: Optional subset of the supported text types.
                Requires ``file_input=True``.
        """
        if thinking not in VALID_THINKING_LEVELS:
            raise ValueError(
                f"Invalid thinking level: {thinking}. "
                f"Valid values: {', '.join(sorted(VALID_THINKING_LEVELS))}"
            )
        if isinstance(cli_args, str):
            raise TypeError("cli_args must be a sequence of arguments, not a string")
        if "--" in (cli_args or []):
            raise ValueError("cli_args must not contain '--'")
        policy = ImageInputPolicy(image_input, image_mime_types)
        self._file_types = allowed_types("file", file_input, file_mime_types, FILE_SUFFIXES)
        self._input_types = (*policy.mime_types, *self._file_types)
        if self._input_types:
            # Only now: with a policy, the server refuses a card that lists image types,
            # and a subclass that reads the files itself may have one.
            self._image_policy = policy
            self._rejects_attachments = False
        self._decode_lock = asyncio.Lock()

        # OpenClaw keeps its own sessions keyed by --session-id, which is
        # derived from the context ID, so no adapter session store is needed.
        super().__init__(
            working_dir=working_directory or os.getcwd(),
            timeout=timeout,
            env_vars=env_vars,
        )
        self.session_id = session_id or f"a2a-{uuid.uuid4().hex[:12]}"
        self.agent_id = agent_id
        self.thinking = thinking
        self.openclaw_path = openclaw_path
        self.cli_args = list(cli_args or [])
        self.working_directory = working_directory
        self._name = name
        self._description = description
        self._skills = skills or []
        self._provider = provider
        self._documentation_url = documentation_url
        self._icon_url = icon_url
        self.media_output = media_output
        self.local = local
        self._stop_grace = 0.0 if local else _GATEWAY_STOP_GRACE

    async def invoke(
        self, user_input: str, context_id: str | None = None, **kwargs
    ) -> str | list[Part]:
        """Execute the OpenClaw CLI and return the response text (or parts with media)."""
        context = kwargs.get("context")
        key = self._context_id_to_session_id(context_id)
        task_id = context.task_id if context else key
        if self._input_types and has_attachments(context):
            text = message_text_for_images(context)
            if not text.strip():
                kind = "files" if self._file_types else "images"
                raise UserFacingError(f"OpenClaw requires a text prompt alongside {kind}.")
            turn = self._owned_stream(
                task_id, lambda _deadline: self._file_turn(context, text, key, task_id)
            )
            async with aclosing(turn):
                return await anext(turn)
        # No session ID is empty, so "" is one lock for all local turns.
        async with self._get_context_lock("" if self.local else key):
            if self._closing:  # each stopped turn frees the lock for a waiting message
                raise RuntimeError("OpenClawAdapter is closed")
            return await self._run_subprocess(key, task_id, user_input=user_input)

    async def _file_turn(
        self, context: Any, text: str, key: str, task_id: str
    ) -> AsyncGenerator[str | list[Part], None]:
        failure = None
        # Leaving these in order stops and reaps the CLI, removes the files, then lets the
        # next message start. The lock is the one text messages take in invoke().
        async with self._get_context_lock("" if self.local else key):
            async with self._decode_lock:  # decode one message's images at a time
                self._check_open()
                files = await _in_worker(
                    lambda: read_files(context, self._image_policy, self._file_types)
                )
            self._check_open()
            async with staged_files(files, self.working_dir) as paths:
                # Absolute: the agent works in its own workspace, not in the CLI's directory.
                prompt = prompt_with_files(
                    text, [os.path.abspath(os.path.join(self.working_dir, path)) for path in paths]
                )
                self._check_open()
                try:
                    # _owned_stream times this turn. Given a deadline, the runtime also stops
                    # a CLI that is still starting; else it could run on without its files.
                    answer = await self._run_subprocess(
                        key, task_id, user_input=prompt, deadline=math.inf
                    )
                except (CancelledByAdapterError, UserFacingError, FileNotFoundError):
                    raise  # None of them quotes the message, its files or OpenClaw's error.
                except Exception as error:
                    failure = type(error).__name__
        if failure:
            # OpenClaw's error can quote a path or file. Raised out here, it is not kept
            # in __context__ either, where an error reporter would find it.
            raise RuntimeError(f"OpenClaw file request failed ({failure})")
        yield answer

    def _check_open(self) -> None:
        """Checked before each step of a file turn: Ctrl+C itself stops only running CLIs."""
        if self._closing:
            raise RuntimeError("OpenClawAdapter is closed")

    def get_metadata(self) -> AdapterMetadata:
        """Return adapter metadata for AgentCard generation."""
        return AdapterMetadata(
            name=self._name or "OpenClaw",
            description=self._description or "OpenClaw AI agent",
            input_modes=["text", *self._input_types],
            streaming=False,
            skills=self._skills,
            provider=self._provider,
            documentation_url=self._documentation_url,
            icon_url=self._icon_url,
            output_modes=list(_MEDIA_OUTPUT_MODES) if self.media_output else ["text"],
        )

    # ──── Hooks ────

    def _build_command(self, message: str, context_key: str) -> CommandResult:
        """Build the OpenClaw CLI command. ``context_key`` is the session ID."""
        cmd = [
            self.openclaw_path,
            "agent",
            *self.cli_args,
            *(["--local"] if self.local else []),
            # The prompt goes through stdin (see CommandResult.stdin).
            "--message-file",
            "-",
            "--json",
            "--session-id",
            context_key,
            "--thinking",
            self.thinking,
        ]
        if self.agent_id:
            cmd.extend(["--agent", self.agent_id])
        return CommandResult(args=cmd, used_resume=False, stdin=message)

    def _select_invoke_output(self, stdout_text: str, stderr_text: str) -> str:
        # Some OpenClaw configurations write the JSON result to stderr.
        return stdout_text if stdout_text.strip() else stderr_text

    def _parse_invoke_output(self, stdout_text: str, context_key: str) -> ParseResult:
        parsed = _extract_json_from_output(stdout_text.strip())
        if not isinstance(parsed, dict):
            raise RuntimeError(f"OpenClaw returned unexpected JSON: {stdout_text[:200]}")
        parsed = _openclaw_reply(parsed)
        failure = _extract_openclaw_failure_message(parsed)
        if failure:
            raise RuntimeError(f"OpenClaw reported a failure: {failure}")
        payloads = parsed.get("payloads", [])
        if not isinstance(payloads, list) or not all(isinstance(p, dict) for p in payloads):
            raise RuntimeError(f"OpenClaw returned unexpected JSON: {stdout_text[:200]}")
        if self.media_output:
            return self._parse_media_output(parsed, payloads, stdout_text)
        return ParseResult(text=self._extract_response_text(parsed))

    def _parse_media_output(
        self, parsed: Dict[str, Any], payloads: list[Dict[str, Any]], stdout_text: str
    ) -> ParseResult:
        """Text and usable media from the payloads, in order (see the class docstring)."""
        parts: list[Part] = []
        texts: list[str] = []  # every visible text, for ParseResult.text
        pending: list[str] = []  # texts since the last emitted media part
        seen: set[str] = set()
        skipped: Counter[str] = Counter()
        for payload in payloads:
            text = payload.get("text")
            refs = _media_refs(payload)
            if refs is None or not (text is None or isinstance(text, str)):
                raise RuntimeError(f"OpenClaw returned unexpected JSON: {stdout_text[:200]}")
            if text and text.strip():
                texts.append(text)
                pending.append(text)
            for ref in refs:
                if ref in seen:
                    continue
                seen.add(ref)
                reason = _media_skip_reason(ref)
                if reason:
                    skipped[reason] += 1
                    continue
                if pending:
                    parts.append(Part(text="\n\n".join(pending)))
                    pending = []
                parts.append(Part(url=ref, media_type=self._detect_mime_type(ref)))
        if skipped:
            logger.warning(
                "OpenClaw media not sent to the A2A client (references by reason): %s",
                ", ".join(f"{reason}={count}" for reason, count in sorted(skipped.items())),
            )
        if not parts:  # a text part is only added before a media part
            if seen and not texts:
                message = parsed.get("message")
                if isinstance(message, str) and message.strip():
                    raise RuntimeError(f"OpenClaw reported a failure: {message.strip()}")
                raise UserFacingError(_MEDIA_UNAVAILABLE)
            return ParseResult(text=self._extract_response_text(parsed))
        if pending:
            parts.append(Part(text="\n\n".join(pending)))
        return ParseResult(text="\n\n".join(texts), parts=tuple(parts))

    def _extract_error(self, stdout_text: str) -> str | None:
        """The error of a failed run. Raises what the client can do if none was started."""
        try:
            parsed = _extract_json_from_output(stdout_text.strip())
        except RuntimeError:
            return None
        if not isinstance(parsed, dict):
            return None
        # The CLI's own error, never the agent's output. A run ID means that the
        # Gateway had accepted the turn, so it may have run.
        if parsed.get("ok") is False and "runId" not in parsed:
            message = _openclaw_error_text(parsed.get("error")) or ""
            for start, advice in _NOT_STARTED.items():
                if message.startswith(start):
                    logger.warning("OpenClaw did not start a turn: %s", message)
                    raise UserFacingError(advice)
        return _extract_openclaw_failure_message(_openclaw_reply(parsed), exit_failed=True)

    def _binary_not_found_message(self) -> str:
        return (
            f"OpenClaw binary not found at '{self.openclaw_path}'. "
            "Ensure OpenClaw is installed and in PATH."
        )

    # ──── Internal: Session IDs ────

    def _context_id_to_session_id(self, context_id: str | None) -> str:
        """Map an A2A context_id to its own OpenClaw session_id."""
        return _context_session_id(self.session_id, context_id)

    # ──── Internal: Output Extraction ────

    @staticmethod
    def _extract_response_text(output: Dict[str, Any]) -> str:
        """Extract text from OpenClaw JSON output (payloads array)."""
        parts: list[str] = []
        for payload in output.get("payloads", []):
            text = payload.get("text", "")
            if text:
                parts.append(text)
        return "\n\n".join(parts) if parts else ""

    @staticmethod
    def _detect_mime_type(url: str) -> str:
        """Media type for the URL path's file extension (query and fragment ignored)."""
        extension = os.path.splitext(urlsplit(url).path.lower())[1]
        return _MEDIA_TYPES.get(extension, _DEFAULT_MEDIA_TYPE)


# ═══════════════════════════════════════════════════════════════
# v0.1 Adapter (legacy, deprecated — will be removed in v0.3)
# ═══════════════════════════════════════════════════════════════


class OpenClawAgentAdapter(BaseAgentAdapter):
    """
    Adapter for integrating OpenClaw agents as A2A agents.

    This adapter wraps the OpenClaw CLI (`openclaw agent --local --json`) as a
    subprocess and translates between A2A protocol messages and OpenClaw's
    JSON output format.

    Supports two execution modes:

    1. **Async Task Mode** (default, async_mode=True):
       - Returns a Task with state="working" immediately
       - Processes the command in the background
       - Clients can poll get_task() for status updates
       - Best for typical OpenClaw operations (can take minutes)
       - Tasks time out after timeout seconds (default: 300)

    2. **Synchronous Mode** (async_mode=False):
       - Blocks until the OpenClaw command completes
       - Returns a Message with the response
       - Best for quick operations or testing

    **Requirements**:
    - OpenClaw CLI must be installed and in PATH (or provide custom path)
    - OpenClaw must be configured with API keys (ANTHROPIC_API_KEY, etc.)
    - Valid OpenClaw configuration at ~/.openclaw/config.yaml

    **Memory Considerations (Async Mode)**:

    When using InMemoryTaskStore (the default), completed tasks are automatically
    cleaned up after `task_ttl_seconds` (default: 1 hour). You can also:

    1. Call delete_task() after retrieving completed tasks to free memory immediately
    2. Use DatabaseTaskStore for persistent storage with external cleanup
    3. Set task_ttl_seconds=None to disable auto-cleanup (manual cleanup only)

    Example:
        >>> adapter = OpenClawAgentAdapter(
        ...     session_id="my-session",
        ...     agent_id="main",
        ...     thinking="low",
        ... )
        >>> task = await adapter.handle(params)  # Returns Task immediately
        >>> # Poll for completion
        >>> completed = await adapter.get_task(task.id)
    """

    def __init__(
        self,
        session_id: str | None = None,
        agent_id: str | None = None,
        thinking: str = "low",
        timeout: int = 600,
        openclaw_path: str = "openclaw",
        working_directory: str | None = None,
        env_vars: Dict[str, str] | None = None,
        async_mode: bool = True,
        task_store: "TaskStore | None" = None,
        task_ttl_seconds: int | None = 3600,
        cleanup_interval_seconds: int = 300,
    ):
        """
        Initialize the OpenClaw adapter.

        Args:
            session_id: Session ID for conversation continuity. If not provided,
                        auto-generates a unique session ID.
            agent_id: OpenClaw agent ID (from `openclaw agents list`). If not
                      provided, uses the default agent.
            thinking: Thinking level for the agent. Valid values:
                      off, minimal, low, medium, high, xhigh. Default: "low".
            timeout: Command timeout in seconds (default: 600).
            openclaw_path: Path to the openclaw binary (default: "openclaw").
            working_directory: Working directory for the subprocess. If not
                               provided, uses the current directory.
            env_vars: Additional environment variables to pass to the subprocess.
            async_mode: If True (default), return Task immediately and process
                        in background. If False, block until command completes.
            task_store: Optional TaskStore for persisting task state. If not
                        provided and async_mode is True, uses InMemoryTaskStore.
            task_ttl_seconds: Time-to-live for completed tasks in seconds. After
                              this duration, completed/failed/canceled tasks are
                              automatically deleted. Set to None to disable
                              auto-cleanup. Default: 3600 (1 hour).
            cleanup_interval_seconds: How often to run the cleanup routine in
                                      seconds. Default: 300 (5 minutes).
        """
        # Validate thinking level
        if thinking not in VALID_THINKING_LEVELS:
            raise ValueError(
                f"Invalid thinking level: {thinking}. "
                f"Valid values: {', '.join(sorted(VALID_THINKING_LEVELS))}"
            )

        # Generate session ID if not provided
        self.session_id = session_id or f"a2a-{uuid.uuid4().hex[:12]}"
        self.agent_id = agent_id
        self.thinking = thinking
        self.timeout = timeout
        self.openclaw_path = openclaw_path
        self.working_directory = working_directory
        self.env_vars = dict(env_vars) if env_vars else {}

        # Async task mode configuration
        self.async_mode = async_mode
        self._background_tasks: Dict[str, asyncio.Task[None]] = {}
        self._background_processes: Dict[str, AsyncProcess] = {}
        self._cancelled_tasks: set[str] = set()

        # Push notification configuration per task
        self._push_configs: Dict[str, PushNotificationConfig] = {}
        self._http_client: httpx.AsyncClient | None = None

        # TTL-based cleanup configuration
        self._task_ttl = task_ttl_seconds
        self._cleanup_interval = cleanup_interval_seconds
        self._task_completion_times: Dict[str, float] = {}  # task_id -> completion timestamp
        self._cleanup_task: asyncio.Task[None] | None = None

        # Initialize task store for async mode
        if async_mode:
            if not _HAS_TASK_STORE:
                raise ImportError(
                    "Async task mode requires the A2A SDK with task support. "
                    "Install with: pip install a2a-sdk"
                )
            self.task_store: "TaskStore" = task_store or InMemoryTaskStore()
            # Note: cleanup task is started lazily on first handle() call
            # to avoid requiring a running event loop at init time
        else:
            self.task_store = task_store  # type: ignore

    def _create_minimal_context(self) -> "ServerCallContext":
        """Create a minimal ServerCallContext for task store operations."""
        return ServerCallContext()

    async def handle(self, params: MessageSendParams) -> Message | Task:
        """
        Handle a non-streaming A2A message request.

        In async mode (default): Returns Task immediately, processes in background.
        In sync mode: Blocks until command completes, returns Message.
        """
        if self.async_mode:
            return await self._handle_async(params)
        else:
            return await self._handle_sync(params)

    async def _handle_sync(self, params: MessageSendParams) -> Message:
        """Handle request synchronously - blocks until command completes."""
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
        3. Stores push notification config if provided
        4. Starts a background coroutine to execute the command
        5. Returns the Task immediately
        """
        # Start cleanup loop lazily (requires running event loop)
        self._ensure_cleanup_task_started()

        # Generate IDs
        task_id = str(uuid.uuid4())
        context_id = self._extract_context_id(params) or str(uuid.uuid4())

        # Extract the initial message for history
        initial_message = None
        if hasattr(params, "message") and params.message:
            initial_message = params.message

        # Extract and store push notification config if provided
        push_config = getattr(params, "configuration", None)
        if push_config and hasattr(push_config, "push_notification_config"):
            pn_config = push_config.push_notification_config
            if pn_config and pn_config.url:
                self._push_configs[task_id] = pn_config
                logger.debug(
                    "Stored push notification config for task %s: %s", task_id, pn_config.url
                )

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
            self._execute_command_with_timeout(task_id, context_id, params)
        )
        self._background_tasks[task_id] = bg_task

        # Clean up background task reference when done and handle exceptions
        def _on_task_done(t: asyncio.Task[None]) -> None:
            self._background_tasks.pop(task_id, None)
            self._background_processes.pop(task_id, None)
            self._cancelled_tasks.discard(task_id)
            # Clean up push config after task completes
            self._push_configs.pop(task_id, None)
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

    # ---------- TTL-based Cleanup ----------

    def _ensure_cleanup_task_started(self) -> None:
        """Start the cleanup task if TTL is enabled and not already running."""
        if (
            self.async_mode
            and self._task_ttl is not None
            and self._task_ttl > 0
            and self._cleanup_task is None
        ):
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def _cleanup_loop(self) -> None:
        """
        Background loop that periodically cleans up expired tasks.

        Runs every cleanup_interval_seconds and removes tasks that have been
        in a terminal state for longer than task_ttl_seconds.
        """
        while True:
            try:
                await asyncio.sleep(self._cleanup_interval)
                await self._cleanup_expired_tasks()
            except asyncio.CancelledError:
                logger.debug("Cleanup loop cancelled")
                break
            except Exception as e:
                # Log but don't crash the cleanup loop
                logger.error("Error in cleanup loop: %s", e)

    async def _cleanup_expired_tasks(self) -> None:
        """Remove tasks that have exceeded their TTL."""
        if self._task_ttl is None:
            return

        now = time.time()
        expired_task_ids = [
            task_id
            for task_id, completion_time in list(self._task_completion_times.items())
            if now - completion_time > self._task_ttl
        ]

        if not expired_task_ids:
            return

        deleted_count = 0
        for task_id in expired_task_ids:
            try:
                await self.task_store.delete(task_id, self._create_minimal_context())
                self._task_completion_times.pop(task_id, None)
                deleted_count += 1
                logger.debug("Auto-deleted expired task %s", task_id)
            except Exception as e:
                # Task may already be deleted or store may have issues
                logger.debug("Failed to delete expired task %s: %s", task_id, e)
                # Still remove from tracking to avoid repeated attempts
                self._task_completion_times.pop(task_id, None)

        if deleted_count > 0:
            logger.info(
                "Task cleanup: removed %d expired tasks, %d remaining",
                deleted_count,
                len(self._task_completion_times),
            )

    def _record_task_completion(self, task_id: str) -> None:
        """Record the completion time of a task for TTL tracking."""
        if self._task_ttl is not None:
            self._task_completion_times[task_id] = time.time()

    async def _execute_command_with_timeout(
        self,
        task_id: str,
        context_id: str,
        params: MessageSendParams,
    ) -> None:
        """
        Execute the command with a timeout wrapper.

        This ensures that long-running commands don't hang indefinitely.
        """
        try:
            await asyncio.wait_for(
                self._execute_command_background(task_id, context_id, params),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            # Kill the subprocess if still running to prevent zombie processes
            proc = self._background_processes.get(task_id)
            if proc and proc.returncode is None:
                logger.debug("Killing subprocess for task %s due to timeout", task_id)
                proc.kill()
                try:
                    await proc.wait()  # Reap the zombie process
                except Exception:
                    pass  # Best effort cleanup

            # Check if task was cancelled (don't overwrite canceled state)
            if task_id in self._cancelled_tasks:
                logger.debug("Task %s was cancelled, not marking as failed", task_id)
                return

            logger.error("Task %s timed out after %s seconds", task_id, self.timeout)
            now = datetime.now(timezone.utc)
            error_message = Message(
                role=Role.ROLE_AGENT,
                message_id=str(uuid.uuid4()),
                context_id=context_id,
                parts=[Part(text=f"OpenClaw command timed out after {self.timeout} seconds")],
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

            # Record completion time for TTL cleanup
            self._record_task_completion(task_id)

            # Send push notification for timeout failure
            await self._send_push_notification(task_id, timeout_task)

    async def _execute_command_background(
        self,
        task_id: str,
        context_id: str,
        params: MessageSendParams,
    ) -> None:
        """
        Execute the OpenClaw command in the background and update task state.

        This runs as a background coroutine after the initial Task is returned.
        Sends push notifications on completion/failure if configured.
        """
        try:
            logger.debug("Starting background execution for task %s", task_id)

            # Execute the command (this may take a while)
            framework_input = await self.to_framework(params)
            framework_output = await self._call_framework_with_tracking(
                framework_input, params, task_id
            )

            # Check if task was cancelled during execution
            if task_id in self._cancelled_tasks:
                logger.debug("Task %s was cancelled during execution, not updating state", task_id)
                return

            failure_message = _extract_openclaw_failure_message(framework_output)
            if failure_message:
                failed_task = Task(
                    id=task_id,
                    context_id=context_id,
                    status=TaskStatus(
                        state=TaskState.TASK_STATE_FAILED,
                        message=self._build_status_message(context_id, failure_message),
                        timestamp=datetime.now(timezone.utc),
                    ),
                )
                await self.task_store.save(failed_task, self._create_minimal_context())
                self._record_task_completion(task_id)
                await self._send_push_notification(task_id, failed_task)
                return

            # Convert to message for history
            response_message = self._create_response_message(framework_output, context_id)

            # Build history (Messages for conversation tracking)
            history = []
            if hasattr(params, "message") and params.message:
                history.append(params.message)
            if response_message is not None:
                history.append(response_message)

            # Create artifact for the response (A2A spec: task outputs go in artifacts)
            response_artifact = self._create_response_artifact(framework_output)

            # Update task to completed state
            now = datetime.now(timezone.utc)
            status_message = None
            artifacts = []
            if response_artifact is not None:
                artifacts.append(response_artifact)
            else:
                hint = (
                    _extract_openclaw_status_hint(framework_output)
                    or "OpenClaw completed without visible output"
                )
                status_message = self._build_status_message(context_id, hint)
            completed_task = Task(
                id=task_id,
                context_id=context_id,
                status=TaskStatus(
                    state=TaskState.TASK_STATE_COMPLETED,
                    message=status_message,
                    timestamp=now,
                ),
                artifacts=artifacts,  # A2A-compliant: outputs in artifacts when present
                history=history or None,
            )

            await self.task_store.save(completed_task, self._create_minimal_context())
            logger.debug("Task %s completed successfully", task_id)

            # Record completion time for TTL cleanup
            self._record_task_completion(task_id)

            # Send push notification for completion
            await self._send_push_notification(task_id, completed_task)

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
                parts=[Part(text=f"OpenClaw command failed: {str(e)}")],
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

            # Record completion time for TTL cleanup
            self._record_task_completion(task_id)

            # Send push notification for failure
            await self._send_push_notification(task_id, failed_task)

    async def _call_framework_with_tracking(
        self,
        framework_input: Dict[str, Any],
        params: MessageSendParams,
        task_id: str,
    ) -> Dict[str, Any]:
        """
        Execute the OpenClaw command with process tracking for cancellation.

        This is similar to call_framework but tracks the subprocess for
        cancellation support.
        """
        cmd = self._build_command(framework_input)
        logger.debug("Executing OpenClaw command: %s", " ".join(cmd))

        # Prepare environment
        import os

        env = os.environ.copy()
        env.update(self.env_vars)

        # Create subprocess
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=PIPE,
            stderr=PIPE,
            cwd=self.working_directory,
            env=env,
        )

        # Track the process for cancellation
        self._background_processes[task_id] = proc

        try:
            stdout, stderr = await proc.communicate()
        except asyncio.CancelledError:
            # Timeout (wait_for) or cancel_task() cancelled us. The finally
            # below drops the tracking entry before either caller can reach
            # the process, so kill it here or it outlives the task.
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            raise
        finally:
            # Remove from tracking
            self._background_processes.pop(task_id, None)

        # Check return code
        if proc.returncode != 0:
            stderr_text = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"OpenClaw command failed with exit code {proc.returncode}: {stderr_text}"
            )

        # Parse JSON output
        stdout_text = stdout.decode("utf-8", errors="replace").strip()
        logger.debug("OpenClaw raw stdout length: %d chars", len(stdout_text))
        logger.debug("OpenClaw raw stdout (first 500 chars): %s", stdout_text[:500])
        if not stdout_text:
            raise RuntimeError("OpenClaw command returned empty output")

        parsed = _extract_json_from_output(stdout_text)
        logger.debug(
            "OpenClaw parsed JSON keys: %s",
            list(parsed.keys()) if isinstance(parsed, dict) else type(parsed),
        )
        if isinstance(parsed, dict) and "payloads" in parsed:
            logger.debug("OpenClaw payloads count: %d", len(parsed.get("payloads", [])))
            for i, p in enumerate(parsed.get("payloads", [])):
                text_preview = (p.get("text", "") or "")[:100]
                logger.debug("OpenClaw payload[%d] text preview: %s", i, text_preview)
        return parsed

    def _extract_context_id(self, params: MessageSendParams) -> str | None:
        """Extract context_id from MessageSendParams."""
        if hasattr(params, "message") and params.message:
            return getattr(params.message, "context_id", None)
        return None

    def _context_id_to_session_id(self, context_id: str | None) -> str:
        """Map an A2A context_id to its own OpenClaw session_id."""
        return _context_session_id(self.session_id, context_id)

    # ---------- Input mapping ----------

    async def to_framework(self, params: MessageSendParams) -> Dict[str, Any]:
        """
        Convert A2A message parameters to OpenClaw command input.

        Extracts the user's message text for passing to the OpenClaw CLI.
        Maps A2A context_id to OpenClaw session_id for conversation continuity.

        Args:
            params: A2A message parameters

        Returns:
            Dictionary with command input data
        """
        user_message = ""

        # Extract message from A2A params (new format with message.parts)
        if hasattr(params, "message") and params.message:
            msg = params.message
            if hasattr(msg, "parts") and msg.parts:
                text_parts = []
                for part in msg.parts:
                    text_value = getattr(part, "text", None)
                    if text_value is not None:
                        text_parts.append(text_value)
                user_message = self._join_text_parts(text_parts)

        # Legacy support for messages array (deprecated)
        elif getattr(params, "messages", None):
            last = params.messages[-1]
            content = getattr(last, "content", "")
            if isinstance(content, str):
                user_message = content.strip()
            elif isinstance(content, list):
                text_parts = []
                for item in content:
                    txt = getattr(item, "text", None)
                    if txt and isinstance(txt, str) and txt.strip():
                        text_parts.append(txt.strip())
                user_message = self._join_text_parts(text_parts)

        # Map A2A context_id to OpenClaw session_id
        # This enables conversation continuity: each A2A context gets its own
        # OpenClaw session, so the agent remembers previous messages in that context
        context_id = self._extract_context_id(params)
        effective_session_id = self._context_id_to_session_id(context_id)

        return {
            "message": user_message,
            "session_id": effective_session_id,
            "agent_id": self.agent_id,
            "thinking": self.thinking,
        }

    @staticmethod
    def _join_text_parts(parts: list[str]) -> str:
        """Join text parts into a single string."""
        if not parts:
            return ""
        text = " ".join(p.strip() for p in parts if p)
        return text.strip()

    # ---------- Framework call ----------

    def _build_command(self, framework_input: Dict[str, Any]) -> list[str]:
        """Build the OpenClaw CLI command."""
        cmd = [
            self.openclaw_path,
            "agent",
            "--local",  # CRITICAL: Run embedded, not via gateway
            "--message",
            framework_input["message"],
            "--json",
            "--session-id",
            framework_input["session_id"],
            "--thinking",
            framework_input["thinking"],
        ]

        # Add agent ID if specified
        if framework_input.get("agent_id"):
            cmd.extend(["--agent", framework_input["agent_id"]])

        return cmd

    async def call_framework(
        self, framework_input: Dict[str, Any], params: MessageSendParams
    ) -> Dict[str, Any]:
        """
        Execute the OpenClaw CLI command.

        Args:
            framework_input: Input dictionary from to_framework()
            params: Original A2A parameters (for context)

        Returns:
            Parsed JSON output from OpenClaw

        Raises:
            RuntimeError: If command execution fails
            FileNotFoundError: If openclaw binary is not found
        """
        import os

        cmd = self._build_command(framework_input)
        logger.debug("Executing OpenClaw command: %s", " ".join(cmd))

        # Prepare environment
        env = os.environ.copy()
        env.update(self.env_vars)

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=PIPE,
                stderr=PIPE,
                cwd=self.working_directory,
                env=env,
            )

            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.timeout)

        except FileNotFoundError:
            raise FileNotFoundError(
                f"OpenClaw binary not found at '{self.openclaw_path}'. "
                "Ensure OpenClaw is installed and in PATH."
            )
        except asyncio.TimeoutError:
            # Kill the process if it times out
            proc.kill()
            await proc.wait()
            raise RuntimeError(f"OpenClaw command timed out after {self.timeout} seconds")

        # Check return code
        if proc.returncode != 0:
            stderr_text = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"OpenClaw command failed with exit code {proc.returncode}: {stderr_text}"
            )

        # Parse JSON output
        stdout_text = stdout.decode("utf-8", errors="replace").strip()
        logger.debug("OpenClaw sync raw stdout length: %d chars", len(stdout_text))
        logger.debug("OpenClaw sync raw stdout (first 500 chars): %s", stdout_text[:500])
        if not stdout_text:
            raise RuntimeError("OpenClaw command returned empty output")

        parsed = _extract_json_from_output(stdout_text)
        logger.debug(
            "OpenClaw sync parsed JSON keys: %s",
            list(parsed.keys()) if isinstance(parsed, dict) else type(parsed),
        )
        if isinstance(parsed, dict) and "payloads" in parsed:
            logger.debug("OpenClaw sync payloads count: %d", len(parsed.get("payloads", [])))
            for i, p in enumerate(parsed.get("payloads", [])):
                text_preview = (p.get("text", "") or "")[:100]
                logger.debug("OpenClaw sync payload[%d] text preview: %s", i, text_preview)
        return parsed

    # ---------- Output mapping ----------

    async def from_framework(
        self, framework_output: Dict[str, Any], params: MessageSendParams
    ) -> Message | Task:
        """
        Convert OpenClaw JSON output to A2A Message.

        Handles the OpenClaw JSON output format:
        {
            "payloads": [
                {
                    "text": "Response text",
                    "mediaUrl": null,
                    "mediaUrls": ["https://..."]
                }
            ],
            "meta": {...}
        }

        Args:
            framework_output: JSON output from OpenClaw
            params: Original A2A parameters

        Returns:
            A2A Message with the response
        """
        context_id = self._extract_context_id(params)
        task_context_id = context_id or str(uuid.uuid4())
        failure_message = _extract_openclaw_failure_message(framework_output)
        if failure_message:
            return Task(
                id=str(uuid.uuid4()),
                context_id=task_context_id,
                status=TaskStatus(
                    state=TaskState.TASK_STATE_FAILED,
                    message=self._build_status_message(context_id, failure_message),
                ),
            )

        response_message = self._create_response_message(framework_output, context_id)
        if response_message is not None:
            return response_message

        hint = (
            _extract_openclaw_status_hint(framework_output)
            or "OpenClaw completed without visible output"
        )
        return Task(
            id=str(uuid.uuid4()),
            context_id=task_context_id,
            status=TaskStatus(
                state=TaskState.TASK_STATE_COMPLETED,
                message=self._build_status_message(context_id, hint),
            ),
            artifacts=[],
        )

    @staticmethod
    def _build_status_message(context_id: str | None, text: str) -> Message:
        return Message(
            role=Role.ROLE_AGENT,
            message_id=str(uuid.uuid4()),
            context_id=context_id,
            parts=[Part(text=text)],
        )

    def _create_response_message(
        self, framework_output: Dict[str, Any], context_id: str | None
    ) -> Message | None:
        """Create a response Message from OpenClaw output."""
        logger.debug(
            "_create_response_message called with framework_output keys: %s",
            (
                list(framework_output.keys())
                if isinstance(framework_output, dict)
                else type(framework_output)
            ),
        )
        parts = self._extract_response_parts(framework_output)
        if not parts:
            logger.info("No visible OpenClaw parts extracted for response message")
            return None

        logger.debug("Created Message with %d parts", len(parts))
        for i, part in enumerate(parts):
            text_value = getattr(part, "text", None)
            if text_value is not None:
                logger.debug("Part[%d] text length: %d", i, len(text_value) if text_value else 0)

        return Message(
            role=Role.ROLE_AGENT,
            message_id=str(uuid.uuid4()),
            context_id=context_id,
            parts=parts,
        )

    def _extract_response_parts(self, framework_output: Dict[str, Any]) -> list[Part]:
        """Extract visible response parts from OpenClaw payloads."""
        parts: list[Part] = []
        payloads = framework_output.get("payloads", [])
        logger.debug("Extracting from %d payloads", len(payloads))
        for i, payload in enumerate(payloads):
            text = payload.get("text", "")
            logger.debug(
                "Payload[%d] text length: %d, preview: %s",
                i,
                len(text) if text else 0,
                (text or "")[:100],
            )
            if text:
                parts.append(Part(text=text))

            media_urls = payload.get("mediaUrls") or []
            if payload.get("mediaUrl"):
                media_urls.append(payload["mediaUrl"])
            for url in media_urls:
                mime_type = self._detect_mime_type(url)
                parts.append(
                    Part(
                        url=url,
                        media_type=mime_type,
                    )
                )
        return parts

    def _create_response_artifact(self, framework_output: Dict[str, Any]) -> Artifact | None:
        """
        Create an Artifact from OpenClaw output.

        Per A2A spec, task outputs should be stored in artifacts, not messages.
        Messages are for conversation history; artifacts are for task results.
        """
        parts = self._extract_response_parts(framework_output)
        if not parts:
            return None

        return Artifact(
            artifact_id=str(uuid.uuid4()),
            name="response",
            description="OpenClaw agent response",
            parts=parts,
        )

    @staticmethod
    def _detect_mime_type(url: str) -> str:
        """Detect MIME type from URL extension."""
        url_lower = url.lower()
        if url_lower.endswith(".png"):
            return "image/png"
        elif url_lower.endswith((".jpg", ".jpeg")):
            return "image/jpeg"
        elif url_lower.endswith(".gif"):
            return "image/gif"
        elif url_lower.endswith(".webp"):
            return "image/webp"
        elif url_lower.endswith(".svg"):
            return "image/svg+xml"
        elif url_lower.endswith(".pdf"):
            return "application/pdf"
        elif url_lower.endswith(".mp4"):
            return "video/mp4"
        elif url_lower.endswith(".webm"):
            return "video/webm"
        elif url_lower.endswith(".mp3"):
            return "audio/mpeg"
        elif url_lower.endswith(".wav"):
            return "audio/wav"
        else:
            return "application/octet-stream"

    # ---------- Push Notification Support ----------

    def supports_push_notifications(self) -> bool:
        """Check if this adapter supports push notifications."""
        return self.async_mode

    async def _get_http_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client for push notifications."""
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(timeout=30.0)
        return self._http_client

    async def _send_push_notification(self, task_id: str, task: Task) -> bool:
        """
        Send a push notification for a task status update.

        Per A2A spec section 4.3.3, push notifications use StreamResponse format.
        We send the full Task object (including artifacts) wrapped in StreamResponse.

        Args:
            task_id: The task ID
            task: The updated Task object

        Returns:
            True if notification was sent successfully, False otherwise
        """
        push_config = self._push_configs.get(task_id)
        if not push_config or not push_config.url:
            return False

        try:
            client = await self._get_http_client()

            # A2A-compliant: Send full Task wrapped in StreamResponse format
            # This ensures artifacts (with response content) are included
            payload = {"task": MessageToDict(task)}

            # Build headers
            headers = {"Content-Type": "application/json"}

            # Add Bearer token if provided
            if push_config.token:
                headers["Authorization"] = f"Bearer {push_config.token}"

            # Send the notification
            response = await client.post(
                push_config.url,
                json=payload,
                headers=headers,
            )

            if response.status_code in (200, 201, 202, 204):
                logger.info(
                    "Push notification sent for task %s to %s (status=%s)",
                    task_id,
                    push_config.url,
                    task.status.state,
                )
                return True
            else:
                logger.warning(
                    "Push notification failed for task %s: HTTP %s - %s",
                    task_id,
                    response.status_code,
                    response.text[:200],
                )
                return False

        except Exception as e:
            logger.error(
                "Failed to send push notification for task %s: %s",
                task_id,
                e,
            )
            return False

    async def set_push_notification_config(
        self, task_id: str, config: PushNotificationConfig
    ) -> bool:
        """
        Set or update push notification config for a task.

        Args:
            task_id: The task ID
            config: The push notification configuration

        Returns:
            True if config was set successfully
        """
        if not self.async_mode:
            raise RuntimeError(
                "Push notifications are only available in async mode. "
                "Initialize adapter with async_mode=True"
            )

        task = await self.task_store.get(task_id, self._create_minimal_context())
        if not task:
            return False

        self._push_configs[task_id] = config
        logger.debug("Set push notification config for task %s: %s", task_id, config.url)
        return True

    async def get_push_notification_config(self, task_id: str) -> PushNotificationConfig | None:
        """
        Get push notification config for a task.

        Args:
            task_id: The task ID

        Returns:
            The push notification config, or None if not set
        """
        return self._push_configs.get(task_id)

    async def delete_push_notification_config(self, task_id: str) -> bool:
        """
        Delete push notification config for a task.

        Args:
            task_id: The task ID

        Returns:
            True if config was deleted, False if not found
        """
        if task_id in self._push_configs:
            del self._push_configs[task_id]
            logger.debug("Deleted push notification config for task %s", task_id)
            return True
        return False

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
                f"Only tasks in terminal states can be deleted."
            )

        await self.task_store.delete(task_id, self._create_minimal_context())
        logger.debug("Deleted task %s", task_id)
        return True

    async def cancel_task(self, task_id: str) -> Task | None:
        """
        Attempt to cancel a running task.

        This cancels the background asyncio task and kills the subprocess if
        it's still running.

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

        # Kill the subprocess if still running
        proc = self._background_processes.get(task_id)
        if proc and proc.returncode is None:
            logger.debug("Killing subprocess for task %s", task_id)
            proc.kill()
            try:
                await proc.wait()
            except Exception:
                pass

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

            # Record completion time for TTL cleanup
            self._record_task_completion(task_id)

            # Send push notification for cancellation
            await self._send_push_notification(task_id, canceled_task)

            return canceled_task

        return None

    # ---------- Lifecycle ----------

    async def close(self) -> None:
        """Close the adapter and cancel pending background tasks."""
        # Cancel cleanup task first
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass  # Expected

        # Mark all tasks as cancelled to prevent state updates
        for task_id in self._background_tasks:
            self._cancelled_tasks.add(task_id)

        # Kill all running subprocesses
        for task_id, proc in list(self._background_processes.items()):
            if proc.returncode is None:
                logger.debug("Killing subprocess %s during close", task_id)
                proc.kill()
                try:
                    await proc.wait()
                except Exception:
                    pass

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
        self._background_processes.clear()
        self._cancelled_tasks.clear()
        self._push_configs.clear()
        self._task_completion_times.clear()

        # Close HTTP client
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()

    def supports_streaming(self) -> bool:
        """This adapter does not support streaming responses."""
        return False
