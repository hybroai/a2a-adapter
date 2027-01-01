"""
Claude Code adapter for A2A Protocol.

Wraps the Claude Code CLI as a subprocess via BaseA2AAdapter's built-in
subprocess infrastructure. Only implements CLI-specific hooks:
command building, output parsing, and stream line handling.
"""

import asyncio
import json
import logging
import os
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import AsyncExitStack, aclosing
from contextvars import ContextVar
from dataclasses import dataclass

from a2a.types import Part

from .._file_input import FILE_SUFFIXES, prompt_with_files, staged_files
from .._file_output import OUTPUT_TYPES, outbox
from .._image_input import (
    NO_ATTACHMENTS,
    PDF_TYPES,
    ImageInputPolicy,
    InlineFile,
    allowed_types,
    await_image_worker,
    extract_image_input,
    has_attachments,
)
from ..base_adapter import (
    AdapterMetadata,
    AgentMessages,
    BaseA2AAdapter,
    CommandResult,
    ParseResult,
    StreamEvent,
    default_state_dir,
    _AdapterClosedError,
)
from ..exceptions import CancelledByAdapterError, UserFacingError

logger = logging.getLogger(__name__)

# What Claude Code prints when --resume names an unknown session (found in
# Claude Code 2.1.296). Lowercase; matched against stdout and stderr.
_STALE_SESSION_PATTERNS = ("no conversation found with session id",)

# Used when a result event says is_error but carries no message.
_RESULT_ERROR_FALLBACK = "Claude Code reported an error result without a message"


@dataclass
class _StreamRun:
    """What one streamed claude run has printed so far."""

    started: bool = False
    has_attachments: bool = False
    has_media: bool = False  # sent images or PDFs, which the API can refuse
    file_refused: bool = False
    resumed_session_id: str | None = None
    completed: bool = False
    output: tuple[list[Part], str] | None = None


# The stream() run whose step is executing. _handle_stream_line() only sees one
# line and the adapter is shared by concurrent contexts, so per-run state lives
# here rather than on the instance. stream() sets it around each step.
_stream_run: ContextVar[_StreamRun | None] = ContextVar("claude_code_stream_run", default=None)


class ClaudeCodeAdapter(BaseA2AAdapter):
    """Adapter for Claude Code via the ``claude`` CLI.

    Args:
        image_input: Accept inline images on a vision-capable Claude Code route.
        image_mime_types: Optional subset of supported static image formats.
        file_input: Accept inline PDFs, and inline text files next to a text
            prompt. PDFs need Claude Code 2.1.284 or later. Text files are saved
            in a private folder in ``working_dir`` for the turn, and Claude gets
            their paths. Only enable it for clients you trust: a file can hold
            instructions the agent follows.
        file_mime_types: Optional subset of the supported file types.
        file_output: Return files placed in a per-turn outbox. Claude must
            already have write permission. Enable only for trusted clients.
        skip_permissions: Enable ``--dangerously-skip-permissions`` flag.
            Allows Claude Code to execute tools without confirmation.
            When ``None`` (default), falls back to the
            ``A2A_CLAUDE_SKIP_PERMISSIONS`` env var (``1`` or ``true``
            to enable). **Security risk** — only enable in sandboxed,
            trusted environments.

    Example::

        from a2a_adapter import ClaudeCodeAdapter, serve_agent

        adapter = ClaudeCodeAdapter(working_dir="/path/to/project")
        serve_agent(adapter, port=9010)
    """

    # claude starts each shell command in a process group of its own (2.1.336).
    _kill_detached_descendants = True

    def __init__(
        self,
        working_dir: str,
        timeout: int = 600,
        claude_path: str = "claude",
        cli_args: Sequence[str] | None = None,
        env_vars: dict[str, str] | None = None,
        session_store_path: str | None = None,
        name: str = "",
        description: str = "",
        skills: list[dict] | None = None,
        provider: dict | None = None,
        documentation_url: str | None = None,
        icon_url: str | None = None,
        skip_permissions: bool | None = None,
        *,
        image_input: bool = False,
        image_mime_types: Sequence[str] | None = None,
        file_input: bool = False,
        file_mime_types: Sequence[str] | None = None,
        file_output: bool = False,
    ) -> None:
        if isinstance(cli_args, str):
            raise TypeError("cli_args must be a sequence of arguments, not a string")
        if "--" in (cli_args or []):
            raise ValueError("cli_args must not contain '--'")
        self._image_policy = ImageInputPolicy(image_input, image_mime_types)
        self._file_types = allowed_types(
            "file", file_input, file_mime_types, PDF_TYPES | FILE_SUFFIXES
        )
        text_files = any(mime in FILE_SUFFIXES for mime in self._file_types)
        if text_files and not working_dir:
            raise ValueError("file_input requires a working_dir for text files.")
        if not isinstance(file_output, bool):
            raise ValueError("file_output must be a boolean.")
        if file_output and not working_dir:
            raise ValueError("file_output requires a working_dir.")
        self.file_output = file_output
        if image_input or file_input or file_output:
            option = "image_input" if image_input else "file_input" if file_input else "file_output"
            for arg in cli_args or ():
                flag = arg.partition("=")[0]
                if flag in ("--input-format", "--replay-user-messages"):
                    raise ValueError(f"{option} manages input format and forbids user replay")
                if (file_output or text_files) and (
                    flag in ("--worktree", "--remote", "--teleport") or arg.startswith("-w")
                ):
                    raise ValueError(
                        f"{'file_output' if file_output else 'file_input for text files'} "
                        "requires Claude Code to run locally in working_dir."
                    )
        if image_input or file_input:
            self._decode_lock = asyncio.Lock()
        super().__init__(
            working_dir=working_dir,
            timeout=timeout,
            env_vars=env_vars,
            session_store_path=session_store_path
            or os.path.join(default_state_dir("claude-code", working_dir), "sessions.json"),
        )
        self.claude_path = claude_path
        self.cli_args = list(cli_args or [])
        self._name = name
        self._description = description
        self._skills = skills or []
        self._provider = provider
        self._documentation_url = documentation_url
        self._icon_url = icon_url

        if skip_permissions is not None:
            self.skip_permissions = skip_permissions
        else:
            self.skip_permissions = os.getenv("A2A_CLAUDE_SKIP_PERMISSIONS", "").lower() in (
                "1",
                "true",
            )
        if self.skip_permissions:
            logger.warning(
                "ClaudeCodeAdapter: --dangerously-skip-permissions is ENABLED. "
                "Claude Code will execute tools without permission prompts. "
                "Only use in trusted, sandboxed environments."
            )

    # ──── Public Interface ────

    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs) -> str:
        context = kwargs.get("context")
        if self.file_output:
            messages: list[str] = []
            files: list[Part] = []
            async for chunk in self.stream(user_input, context_id, **kwargs):
                if isinstance(chunk, Part):
                    files.append(chunk)
                elif isinstance(chunk, AgentMessages):
                    messages.append(chunk.messages[-1])
                elif messages:
                    messages[-1] += chunk
                else:
                    messages.append(chunk)
            return AgentMessages(*messages, files=files)
        if has_attachments(context):
            return "".join([chunk async for chunk in self.stream(user_input, context_id, **kwargs)])
        # A context-free call gets a transient identity for its lock and
        # task-id fallback only; context_id=None itself is passed on, so
        # the runtime neither resumes a saved session nor stores the one
        # this run returns. An explicit context_id (even "_default")
        # resumes and stores as before.
        transient_key = context_id if context_id is not None else uuid.uuid4().hex
        task_id = context.task_id if context else transient_key
        async with self._hold(self._get_context_lock(transient_key), self._closing) as stops:
            return await self._run_subprocess(
                context_id, task_id, user_input=user_input, stops=stops
            )

    async def stream(
        self, user_input: str, context_id: str | None = None, **kwargs
    ) -> AsyncIterator[str | Part]:
        context = kwargs.get("context")
        task_id = context.task_id if context is not None else uuid.uuid4().hex
        lock = self._get_context_lock(context_id if context_id is not None else task_id)
        attached = has_attachments(context)
        if attached or self.file_output:
            run = _StreamRun(has_attachments=attached)
            chunks = self._owned_stream(
                task_id,
                lambda deadline: self._file_turn(
                    run, user_input, context, context_id, task_id, lock, deadline
                ),
            )
            has_text = False
            async with aclosing(chunks):
                async for chunk in chunks:
                    has_text = True
                    yield chunk
            # Only a successful owner reaches here. The CLI and directory are
            # gone, so a slow file consumer cannot hold the conversation lock.
            if run.output is not None:
                files, note = run.output
                if not (has_text or files or note):
                    raise RuntimeError("Claude Code returned no output")
                if note:
                    yield ("\n\n" if has_text else "") + note
                for part in files:
                    yield part
            return
        async with self._hold(lock, self._closing) as stops:
            run = _StreamRun()
            inner = self._run_subprocess_streaming(
                context_id, task_id, user_input=user_input, stops=stops
            )
            try:
                while True:
                    # Set around each step only: a consumer may run every step
                    # in its own task (a copied context), and its own code
                    # between chunks must not see this run's state.
                    token = _stream_run.set(run)
                    try:
                        chunk = await inner.__anext__()
                    except StopAsyncIteration:
                        break
                    finally:
                        _stream_run.reset(token)
                    yield chunk
            finally:
                await inner.aclose()

    def _read_message(self, context) -> tuple[list[dict], list[tuple[str, bytes]]]:
        """Return the message's text, image and PDF blocks, and its text files."""
        request = extract_image_input(context, self._image_policy, file_types=self._file_types)
        assert request is not None
        content: list[dict] = []
        files: list[tuple[str, bytes]] = []
        for part in request.parts:
            if isinstance(part, str):
                if part:
                    content.append({"type": "text", "text": part})
            elif part.media_type in FILE_SUFFIXES:
                files.append((part.media_type, part.data))
            else:
                content.append(
                    {
                        "type": "document" if isinstance(part, InlineFile) else "image",
                        "source": {
                            "type": "base64",
                            "media_type": part.media_type,
                            "data": part.base64_data(),
                        },
                    }
                )
        if files and not any(block.get("text", "").strip() for block in content):
            raise UserFacingError("Claude Code requires a text prompt alongside text files.")
        return content, files

    @staticmethod
    def _message_frame(content: list[dict]) -> str:
        message = {
            "type": "user",
            "session_id": "default",
            "message": {"role": "user", "content": content},
        }
        return json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"

    async def _attachment_message(
        self, run: _StreamRun, context, instruction: str, stack: AsyncExitStack
    ) -> str:
        """The frame for stdin, also for a stale-session retry. ``stack`` owns saved text files.

        Apart from ``_file_turn``, so that the decoded parts are not kept while Claude runs.
        """
        async with self._hold(self._decode_lock):
            read = asyncio.to_thread(self._read_message, context)
            content, files = await await_image_worker(asyncio.create_task(read))
            self._check_open()
            run.has_media = any(block["type"] != "text" for block in content)
            if files:
                names = await stack.enter_async_context(staged_files(files, self.working_dir))
                # Absolute, since a session can have moved to a worktree.
                paths = [os.path.abspath(os.path.join(self.working_dir, name)) for name in names]
                last = next(b for b in reversed(content) if b["type"] == "text")
                last["text"] = prompt_with_files(last["text"], paths)
            if instruction:
                content.append({"type": "text", "text": instruction.lstrip()})
            encode = asyncio.to_thread(self._message_frame, content)
            return await await_image_worker(asyncio.create_task(encode))

    async def _file_turn(
        self,
        run: _StreamRun,
        user_input: str,
        context,
        context_id: str | None,
        task_id: str,
        lock: asyncio.Lock,
        deadline: float,
    ) -> AsyncGenerator[str, None]:
        if run.has_attachments and not (self._image_policy.enabled or self._file_types):
            raise UserFacingError(NO_ATTACHMENTS)
        async with self._hold(lock), AsyncExitStack() as stack:
            box = None
            if self.file_output:
                box = await stack.enter_async_context(outbox(self.working_dir))
            instruction = box.instruction if box else ""
            if run.has_attachments:
                message = await self._attachment_message(run, context, instruction, stack)
            else:
                message = user_input + instruction

            def build() -> CommandResult:
                command = self._build_command(message, context_id)
                run.resumed_session_id = self._sessions.get(context_id)
                if run.has_attachments:
                    command.args.extend(["--input-format", "stream-json"])
                return command

            token = _stream_run.set(run)
            try:
                inner = self._run_subprocess_streaming(
                    context_id,
                    task_id,
                    user_input="",
                    build_command=build,
                    before_retry=box.reset if box else None,
                    allow_empty_text=box is not None,
                    deadline=deadline,
                )
                async with aclosing(inner):
                    async for chunk in inner:
                        # Claude goes on without a refused file: do not send that answer.
                        if not run.file_refused:
                            yield chunk
            except (
                CancelledByAdapterError,
                UserFacingError,
                FileNotFoundError,
                _AdapterClosedError,
            ):
                raise
            except Exception:
                if not run.file_refused:
                    # Claude diagnostics can quote stdin, including private paths and files.
                    if run.has_attachments:
                        raise RuntimeError("Claude Code attachment request failed") from None
                    raise RuntimeError("Claude Code file output request failed") from None
            finally:
                _stream_run.reset(token)
            if run.file_refused:
                raise UserFacingError("Claude Code could not process an attached file.")
            if box is not None:
                if not run.completed:
                    raise RuntimeError("Claude Code exited without a successful result")
                run.output = await box.collect()

    def get_metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name=self._name or "Claude Code",
            description=self._description or "Claude Code coding agent",
            input_modes=["text", *self._image_policy.mime_types, *self._file_types],
            output_modes=["text", *OUTPUT_TYPES] if self.file_output else ["text"],
            streaming=True,
            skills=self._skills,
            provider=self._provider,
            documentation_url=self._documentation_url,
            icon_url=self._icon_url,
        )

    # ──── Hooks ────

    def _build_command(self, message: str, context_key: str | None) -> CommandResult:
        cmd = [
            self.claude_path,
            *self.cli_args,
            # The prompt goes through stdin (see CommandResult.stdin): `claude -p`
            # reads it from there when no prompt argument is given.
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--disallowedTools",
            "AskUserQuestion",
        ]
        if self.skip_permissions:
            cmd.append("--dangerously-skip-permissions")
        session_id = self._sessions.get(context_key)
        if session_id:
            cmd.extend(["--resume", session_id])
        run = _stream_run.get()
        if run is not None:  # a new attempt (the base's stale retry builds a second one)
            run.started = False
        return CommandResult(args=cmd, used_resume=bool(session_id), stdin=message)

    def _parse_invoke_output(self, stdout_text: str, context_key: str | None) -> ParseResult:
        accumulated: list[str] = []
        session_id: str | None = None

        for line in stdout_text.split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            obj_type = obj.get("type")
            if obj_type == "error":
                error_msg = (
                    obj.get("error", {}).get("message", "")
                    if isinstance(obj.get("error"), dict)
                    else str(obj.get("error", "Unknown error"))
                )
                raise RuntimeError(f"Claude Code error: {error_msg}")
            if obj_type == "assistant":
                text = "".join(self._extract_text(obj))
                if text:
                    accumulated.append(text)
            if obj_type == "result":
                error = self._result_error(obj)
                if error is not None:
                    raise RuntimeError(f"Claude Code error: {error}")
                session_id = obj.get("session_id") or None

        if not accumulated:
            raise RuntimeError("Claude Code returned no output")
        # Each assistant event is a separate message: one paragraph each.
        return ParseResult(text="\n\n".join(accumulated), session_id=session_id)

    def _handle_stream_line(self, line: str) -> StreamEvent | None:
        run = _stream_run.get()
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            if run is not None and run.resumed_session_id:
                run.started = True  # Unknown transcript: never replay this input.
            return None

        obj_type = obj.get("type")
        if run is not None and run.resumed_session_id:
            # Only a known startup event may precede an unambiguous missing session.
            if not (
                (obj_type == "system" and obj.get("subtype") == "init")
                or obj_type == "error"
                or (obj_type == "result" and obj.get("is_error"))
            ):
                run.started = True
        if obj_type == "error":
            error_msg = (
                obj.get("error", {}).get("message", "")
                if isinstance(obj.get("error"), dict)
                else str(obj.get("error", "Unknown error"))
            )
            return StreamEvent(error=f"Claude Code error: {error_msg}")
        # Evidence the turn started, even when it carries no text to yield.
        # Uses the same predicate as the invoke stale-session check so both
        # paths agree on what counts as work started (see
        # _event_shows_started_work).
        if run is not None and self._event_shows_started_work(obj):
            run.started = True
        if obj_type == "assistant":
            if (
                run is not None
                and run.has_media
                and obj.get("error") == "invalid_request"
                and not obj.get("parent_tool_use_id")
            ):
                # The API refused a file. Claude goes on without it and reports success, so
                # _file_turn fails the turn, but only once Claude has ended: stopped
                # earlier, it keeps the file in the session and the next file fails too.
                run.file_refused = True
                return None
            text = "".join(self._extract_text(obj))
            # A blank first message must not give the first visible one a separator.
            if self.file_output and not text.strip():
                return None
            return StreamEvent(text=text, new_message=True) if text else None
        if obj_type == "result":
            error = self._result_error(obj)
            if error is not None:
                return StreamEvent(error=f"Claude Code error: {error}")
            if run is not None and self.file_output:
                # An explicit error subtype never authorizes file delivery.
                subtype = obj.get("subtype")
                run.completed = (
                    subtype == "success" if subtype is not None else obj.get("is_error") is False
                )
            return StreamEvent(session_id=obj.get("session_id") or None)
        return None

    def _session_id_in(self, line: str) -> str | None:
        # Hook events name the session earlier, but claude has not started it then.
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return None
        if (
            isinstance(obj, dict)
            and obj.get("type") == "system"
            and obj.get("subtype") == "init"
            and obj.get("session_id")
        ):
            return str(obj["session_id"])
        return None

    def _extract_error(self, stdout_text: str) -> str | None:
        for line in reversed(stdout_text.split("\n")):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("type") == "result":
                return self._result_error(obj)
        return None

    @staticmethod
    def _result_error(obj: dict) -> str | None:
        """Error message of a ``result`` event, or None when it succeeded.

        ``is_error`` alone decides: the CLI may omit the message, and text
        delivered before the result must not turn a failed turn into success.
        """
        if not obj.get("is_error"):
            return None
        return (
            "\n".join(ClaudeCodeAdapter._result_error_messages(obj)).strip()
            or _RESULT_ERROR_FALLBACK
        )

    @staticmethod
    def _result_error_messages(obj: dict) -> list[str]:
        """``result`` of a failed run, or its ``errors`` list (a missing session has only that)."""
        if obj.get("result"):
            return [str(obj["result"])]
        errors = obj.get("errors")
        return [str(error) for error in errors] if isinstance(errors, list) else []

    def _is_stale_session_error(self, stdout_text: str, stderr_text: str) -> bool:
        run = _stream_run.get()
        if run is not None and run.resumed_session_id:
            if run.started:
                return False
            expected = f"no conversation found with session id: {run.resumed_session_id}".lower()
            return any(
                error.strip().lower().removeprefix("error: ") == expected
                for error in (*self._error_records(stdout_text), stderr_text)
            )
        # A transcript that shows work already started is never a stale
        # session: retrying would run the turn (and any tools it ran) again.
        # This covers invoke(), which (unlike streaming) has no yielded-output
        # guard at the retry site in the base runtime.
        if self._transcript_shows_started_work(stdout_text):
            return False
        # Only the CLI's own error records and stderr: the rest of stdout is
        # the transcript, where model text or tool output may quote the phrase.
        errors = [*self._error_records(stdout_text), stderr_text]
        output = "\n".join(errors).lower()
        return any(pattern in output for pattern in _STALE_SESSION_PATTERNS)

    @classmethod
    def _transcript_shows_started_work(cls, stdout_text: str) -> bool:
        """Whether stream-json output shows the turn got past startup."""
        for line in stdout_text.split("\n"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if cls._event_shows_started_work(obj):
                return True
        return False

    @classmethod
    def _event_shows_started_work(cls, obj: dict) -> bool:
        """Whether one stream-json event proves the turn started work.

        Assistant events (text or tool_use), tool heartbeats/summaries and
        tool results each prove the turn started and may have run tools.
        This does not assume ordering: tool_progress (a heartbeat while a
        tool is in flight) and tool_use_summary (a summary of preceding
        tool uses) are each independent evidence on their own, so either
        is enough even if the assistant tool_use that caused it is not
        visible. A system/init event is startup-only and deliberately
        does not count, so a genuinely stale resumed session that got no
        further than init can still be retried fresh.

        Shared by stream() (via _handle_stream_line) and the invoke
        stale-session check (via _transcript_shows_started_work) so the
        two paths cannot drift apart on what blocks a retry.
        """
        obj_type = obj.get("type")
        if obj_type in ("assistant", "tool_progress", "tool_use_summary"):
            return True
        return obj_type == "user" and cls._has_tool_result(obj)

    @staticmethod
    def _has_tool_result(obj: dict) -> bool:
        """Whether a user event carries a tool_result block (a tool ran)."""
        message = obj.get("message", {})
        if not isinstance(message, dict):
            return False
        content = message.get("content", [])
        if not isinstance(content, list):
            return False
        return any(
            isinstance(block, dict) and block.get("type") == "tool_result" for block in content
        )

    @classmethod
    def _error_records(cls, stdout_text: str) -> list[str]:
        """Messages of ``error`` events and ``is_error`` results in stream-json output."""
        records = []
        for line in stdout_text.split("\n"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("type") == "error":
                error = obj.get("error")
                records.append(str(error.get("message", "") if isinstance(error, dict) else error))
            elif obj.get("type") == "result" and obj.get("is_error"):
                records.extend(cls._result_error_messages(obj))
        return records

    def _forget_stale_session(self, context_key: str) -> None:
        # The base retries a resumed streamed run that failed without agent
        # text or stderr. If claude printed anything, the turn started and may
        # already have run tools: running it again could repeat a side effect,
        # so fail instead and keep the valid session. (invoke() only retries
        # when stdout is empty.)
        run = _stream_run.get()
        if run is not None and run.started:
            raise RuntimeError(
                "Claude Code run exited with an error and no stderr after it had "
                "started; not retried, since it may already have run tools"
            )
        super()._forget_stale_session(context_key)

    def _binary_not_found_message(self) -> str:
        return (
            f"Claude Code binary not found at '{self.claude_path}'. "
            "Ensure Claude Code CLI is installed and in PATH."
        )

    # ──── Private ────

    @staticmethod
    def _extract_text(obj: dict) -> list[str]:
        """Text Claude itself wrote in an assistant event.

        A subagent's events have ``parent_tool_use_id`` set (it is null on
        Claude's own); its text is a report to Claude, not to the client.
        """
        chunks: list[str] = []
        if obj.get("parent_tool_use_id"):
            return chunks
        message = obj.get("message", {})
        if not isinstance(message, dict):
            return chunks
        content = message.get("content", [])
        if not isinstance(content, list):
            return chunks
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                if text:
                    chunks.append(text)
        return chunks
