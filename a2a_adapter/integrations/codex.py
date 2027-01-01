"""
OpenAI Codex CLI adapter for A2A Protocol.

Wraps the Codex CLI as a subprocess via BaseA2AAdapter's built-in
subprocess infrastructure. Only implements CLI-specific hooks:
command building and output parsing.
"""

import asyncio
import json
import logging
import os
import re
import tempfile
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import AsyncExitStack, ExitStack, aclosing, asynccontextmanager, nullcontext
from typing import Any, TypeVar

from a2a.types import Part

from .._file_input import FILE_SUFFIXES, prompt_with_files, staged_files
from .._file_output import OUTPUT_TYPES, Outbox, outbox
from .._image_input import (
    IMAGE_SUFFIXES,
    NO_ATTACHMENTS,
    ImageInput,
    ImageInputPolicy,
    InlineFile,
    InlineImage,
    allowed_types,
    await_image_worker,
    extract_image_input,
    has_attachments,
    message_text_for_images,
)
from ..base_adapter import (
    AdapterMetadata,
    AgentMessages,
    BaseA2AAdapter,
    CommandResult,
    ParseResult,
    default_state_dir,
    _AdapterClosedError,
)
from ..exceptions import CancelledByAdapterError, UserFacingError

_T = TypeVar("_T")

logger = logging.getLogger(__name__)

# What Codex can print when `exec resume <id>` names an unknown thread. Codex
# 0.162.1 prints the second one on stderr; the others are only in its binary.
_STALE_SESSION_PATTERNS = (
    "no saved session found with id ",
    "no rollout found for thread id ",
    "no rollout found for conversation id ",
    "thread not found: ",
)


async def _finish_io(operation: Callable[[], _T]) -> _T:
    """A worker may still be writing when its caller is cancelled."""
    return await await_image_worker(asyncio.create_task(asyncio.to_thread(operation)))


def _missing_thread(stdout: str, stderr: str, thread_id: str) -> bool:
    """Require only explicit missing-thread errors, never a partial transcript.

    Stderr may hold other lines too: codex logs its MCP clients there.
    """
    phrases = "|".join(map(re.escape, _STALE_SESSION_PATTERNS))
    missing = re.compile(rf"(?:{phrases}){re.escape(thread_id)}(?![\w-])", re.IGNORECASE)
    messages = []
    for line in stdout.split("\n"):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return False
        if not isinstance(event, dict):
            return False
        if event.get("type") == "turn.failed":
            event = event.get("error")
        elif event.get("type") != "error":
            return False
        if not isinstance(event, dict) or not isinstance(event.get("message"), str):
            return False
        messages.append(event["message"])
    return all(map(missing.search, messages)) and bool(messages or missing.search(stderr))


def _sandbox_configured(args: Sequence[str]) -> bool:
    for index, arg in enumerate(args):
        if arg.partition("=")[0] in (
            "--sandbox",
            "--approve-for-me",
            "--dangerously-bypass-approvals-and-sandbox",
            "--yolo",
        ) or arg.startswith("-s"):
            return True
        if arg in ("-c", "--config") and index + 1 < len(args):
            value = args[index + 1]
        elif arg.startswith(("-c", "--config=")):
            value = arg.removeprefix("--config=").removeprefix("-c").removeprefix("=")
        else:
            continue
        if value.partition("=")[0].strip() == "sandbox_mode":
            return True
    return False


def _with_files(answer: AgentMessages, files: list[Part], note: str) -> AgentMessages:
    if not files and not note:
        if not answer.strip():
            raise RuntimeError("Codex returned no visible output")
        return answer
    messages = [message for message in answer.messages if message.strip()]
    if note:
        if messages:
            messages[-1] += f"\n\n{note}"
        else:
            messages.append(note)
    return AgentMessages(*messages, files=files)


class CodexAdapter(BaseA2AAdapter):
    """Adapter for the OpenAI Codex CLI.

    Each prompt is sent on stdin, so it cannot be parsed as a CLI flag or
    subcommand and is not limited by the OS command-line length.

    Args:
        image_input: Enable local inline images with a vision-capable model.
        image_mime_types: Optional subset of supported static image formats.
        file_input: Accept inline text files next to a text prompt. They are
            saved in ``working_dir`` for the turn. Only enable it for clients
            you trust: a file can hold instructions the agent follows.
        file_mime_types: Optional subset of the supported text types.
        file_output: Return files Codex puts in the turn's outbox. Requires
            write access in ``working_dir``. Only enable for trusted clients.
        bypass_approvals: Enable ``--dangerously-bypass-approvals-and-sandbox``.
            Disables all approval prompts and sandboxing. When ``None``
            (default), falls back to ``A2A_CODEX_BYPASS_APPROVALS`` env var
            (``1`` or ``true`` to enable). **Security risk** — only enable
            in sandboxed, trusted environments.
        skip_git_check: Enable ``--skip-git-repo-check``. Allows Codex to
            run outside git repositories. When ``None`` (default), falls
            back to ``A2A_CODEX_SKIP_GIT_CHECK`` env var.

    Example::

        from a2a_adapter import CodexAdapter, serve_agent

        adapter = CodexAdapter(working_dir="/path/to/project")
        serve_agent(adapter, port=9011)
    """

    # codex starts each shell command in a process group of its own (0.162.1).
    _kill_detached_descendants = True

    def __init__(
        self,
        working_dir: str,
        timeout: int = 600,
        codex_path: str = "codex",
        cli_args: Sequence[str] | None = None,
        env_vars: dict[str, str] | None = None,
        session_store_path: str | None = None,
        name: str = "",
        description: str = "",
        skills: list[dict] | None = None,
        provider: dict | None = None,
        documentation_url: str | None = None,
        icon_url: str | None = None,
        bypass_approvals: bool | None = None,
        skip_git_check: bool | None = None,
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
        self._file_types = allowed_types("file", file_input, file_mime_types, FILE_SUFFIXES)
        if self._file_types and not working_dir:
            raise ValueError("file_input requires a working_dir.")
        if not isinstance(file_output, bool):
            raise ValueError("file_output must be a boolean.")
        if file_output and not working_dir:
            raise ValueError("file_output requires a working_dir.")
        self.file_output = file_output
        for arg in cli_args or ():
            option = arg.partition("=")[0]
            not_local = option in ("--remote", "--remote-auth-token-env") or (
                arg in ("review", "resume", "fork")
            )
            if image_input and (not_local or option == "--image" or arg.startswith("-i")):
                raise ValueError(
                    "Codex image input manages local image paths and requires local exec."
                )
            # The prompt names the files relative to working_dir.
            if (file_input or file_output) and (
                not_local or option in ("--cd", "--worktree") or arg.startswith("-C")
            ):
                kind = "input" if file_input else "output"
                raise ValueError(f"Codex file {kind} requires local exec in working_dir.")
        self._attachment_io = asyncio.Lock()
        super().__init__(
            working_dir=working_dir,
            timeout=timeout,
            env_vars=env_vars,
            session_store_path=session_store_path
            or os.path.join(default_state_dir("codex", working_dir), "sessions.json"),
        )
        self.codex_path = codex_path
        self.cli_args = list(cli_args or [])
        self._name = name
        self._description = description
        self._skills = skills or []
        self._provider = provider
        self._documentation_url = documentation_url
        self._icon_url = icon_url

        if bypass_approvals is not None:
            self.bypass_approvals = bypass_approvals
        else:
            self.bypass_approvals = os.getenv("A2A_CODEX_BYPASS_APPROVALS", "").lower() in (
                "1",
                "true",
            )
        if self.bypass_approvals:
            logger.warning(
                "CodexAdapter: --dangerously-bypass-approvals-and-sandbox is "
                "ENABLED. Codex will bypass all approval prompts and "
                "sandboxing. Only use in trusted, sandboxed environments."
            )

        if file_output and not self.bypass_approvals and not _sandbox_configured(self.cli_args):
            logger.warning(
                "Codex file output needs write access. Unless configured in Codex, "
                "pass --sandbox workspace-write to Codex."
            )

        if skip_git_check is not None:
            self.skip_git_check = skip_git_check
        else:
            self.skip_git_check = os.getenv("A2A_CODEX_SKIP_GIT_CHECK", "").lower() in ("1", "true")
        if self.skip_git_check:
            logger.warning(
                "CodexAdapter: --skip-git-repo-check is ENABLED. "
                "Codex will run outside of git repositories."
            )

    # ──── Public Interface ────

    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs: Any) -> str:
        context = kwargs.get("context")
        # Direct Python calls can share a conversation lock, but close() must
        # still own each invocation separately, including those waiting for it.
        task_id = context.task_id if context is not None else uuid.uuid4().hex
        transient_key = context_id if context_id is not None else task_id
        attached = has_attachments(context)
        if attached:
            if not (self._image_policy.enabled or self._file_types):
                raise UserFacingError(NO_ATTACHMENTS)
            user_input = message_text_for_images(context)
            if not user_input.strip():
                kind = "files" if self._file_types else "images"
                raise UserFacingError(f"Codex requires a text prompt alongside {kind}.")
        if attached or self.file_output:
            owned = self._owned_stream(
                task_id,
                lambda deadline: self._file_turn(
                    context if attached else None,
                    user_input,
                    context_id,
                    transient_key,
                    task_id,
                    deadline,
                ),
            )
            async with aclosing(owned):
                return await anext(owned)
        async with self._hold(self._get_context_lock(transient_key), self._closing) as stops:
            return await self._run_subprocess(
                context_id,
                task_id,
                user_input=user_input,
                retry_if=self._thread_is_missing(context_id),
                stops=stops,
            )

    def _thread_is_missing(self, context_id: str | None) -> Callable[[str, str], bool]:
        """Whether a run's (stdout, stderr) says that the thread saved now does not exist."""
        thread_id = self._sessions.get(context_id) if context_id is not None else None
        return lambda out, err: thread_id is not None and _missing_thread(out, err, thread_id)

    @asynccontextmanager
    async def _staged(self, context: Any) -> AsyncIterator[tuple[list[str], list[str]]]:
        """Save the message's images and text files for one turn; yield their paths.

        Both are removed on exit, after any write still running.
        """
        images = ExitStack()

        def prepare() -> tuple[ImageInput, list[str]]:
            message = extract_image_input(context, self._image_policy, file_types=self._file_types)
            assert message is not None
            self._check_open()
            return message, self._stage_images(message, images)

        async with AsyncExitStack() as stack:
            stack.push_async_callback(_finish_io, images.close)
            async with self._hold(self._attachment_io):
                message, image_paths = await _finish_io(prepare)
            files = [(p.media_type, p.data) for p in message.parts if isinstance(p, InlineFile)]
            file_paths: list[str] = []
            if files:
                self._check_open()
                file_paths = await stack.enter_async_context(staged_files(files, self.working_dir))
            yield image_paths, file_paths

    def _stage_images(self, message: ImageInput, files: ExitStack) -> list[str]:
        images = [part for part in message.parts if isinstance(part, InlineImage)]
        if not images:
            return []
        root = os.path.abspath(
            files.enter_context(tempfile.TemporaryDirectory(prefix="a2a-codex-"))
        )
        # Clap splits image arguments on commas, including in parent directories.
        if "," in root:
            raise UserFacingError("Codex requires a temporary directory without commas.")
        paths = []
        for part in images:
            path = os.path.join(root, f"{len(paths)}{IMAGE_SUFFIXES[part.media_type]}")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(part.data)
            paths.append(path)
        return paths

    async def _file_turn(
        self,
        attachments: Any,
        text: str,
        context_id: str | None,
        transient_key: str,
        task_id: str,
        deadline: float,
    ) -> AsyncGenerator[str, None]:
        # Keep the context locked until both input and output directories are gone.
        output = outbox(self.working_dir) if self.file_output else nullcontext()
        async with self._hold(self._get_context_lock(transient_key)), output as box:
            if attachments is None:
                assert box is not None
                answer = await self._run_subprocess(
                    context_id,
                    task_id,
                    user_input=text + box.instruction,
                    retry_if=self._thread_is_missing(context_id),
                    before_retry=box.reset,
                    deadline=deadline,
                )
            else:
                answer = await self._run_with_attachments(
                    attachments, text, box, context_id, task_id, deadline
                )
            assert isinstance(answer, AgentMessages)
            if box is not None:
                answer = _with_files(answer, *await box.collect())
        yield answer

    async def _run_with_attachments(
        self,
        context: Any,
        text: str,
        box: Outbox | None,
        context_id: str | None,
        task_id: str,
        deadline: float,
    ) -> str | list[Part]:
        try:
            async with self._staged(context) as (images, files):
                prompt = prompt_with_files(text, files) if files else text
                if box is not None:
                    prompt += box.instruction

                def build() -> CommandResult:
                    command = self._build_command(prompt, context_id)
                    command.args[-1:-1] = [arg for path in images for arg in ("--image", path)]
                    return command

                return await self._run_subprocess(
                    context_id,
                    task_id,
                    user_input=prompt,
                    build_command=build,
                    retry_if=self._thread_is_missing(context_id),
                    before_retry=box.reset if box else None,
                    deadline=deadline,
                )
        except (CancelledByAdapterError, UserFacingError, _AdapterClosedError):
            raise
        except Exception:
            # Even a filesystem exception or CLI diagnostic can quote a private path.
            raise UserFacingError("Codex could not process the attached files.") from None

    def supports_streaming(self) -> bool:
        return False

    def get_metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name=self._name or "Codex",
            description=self._description or "OpenAI Codex coding agent",
            input_modes=["text", *self._image_policy.mime_types, *self._file_types],
            output_modes=["text", *OUTPUT_TYPES] if self.file_output else ["text"],
            streaming=False,
            skills=self._skills,
            provider=self._provider,
            documentation_url=self._documentation_url,
            icon_url=self._icon_url,
        )

    # ──── Hooks ────

    def _build_command(self, message: str, context_key: str | None) -> CommandResult:
        cmd = [self.codex_path, "exec", *self.cli_args]
        thread_id = self._sessions.get(context_key) if context_key is not None else None
        if thread_id:
            cmd.extend(["resume", thread_id])
        cmd.append("--json")
        if self.bypass_approvals:
            cmd.append("--dangerously-bypass-approvals-and-sandbox")
        if self.skip_git_check:
            cmd.append("--skip-git-repo-check")
        # The prompt goes through stdin ("-" tells Codex to read it there): as
        # an argument it could be parsed as a flag or subcommand, even a plain
        # word like "help", and argv has a size limit.
        cmd.append("-")
        return CommandResult(args=cmd, used_resume=bool(thread_id), stdin=message)

    def _parse_invoke_output(self, stdout_text: str, context_key: str | None) -> ParseResult:
        thread_id: str | None = None
        text_parts: list[str] = []
        completed = False
        pending_error: str | None = None

        for line in stdout_text.split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type", "")
            if event_type == "thread.started":
                thread_id = self._extract_thread_id(event)
            elif event_type == "item.completed":
                item = event.get("item", {})
                if item.get("type") == "agent_message":
                    text = item.get("text", "")
                    if text:
                        text_parts.append(text)
            elif event_type == "turn.completed":
                completed = True
                pending_error = None
            elif self.file_output and event_type == "error":
                # Codex can reconnect and complete the same turn after this event.
                pending_error = event.get("message") or "Unknown error"
            elif event_type == "turn.failed":
                error_msg = event.get("error", {}).get("message", "Unknown error")
                raise RuntimeError(f"Codex turn failed: {error_msg}")

        if pending_error is not None:
            raise RuntimeError(f"Codex turn failed: {pending_error}")
        # Only a completed turn can rely on the outbox instead of a text reply.
        if not text_parts and not (self.file_output and completed):
            raise RuntimeError("Codex returned no visible output")

        return ParseResult(text=AgentMessages(*text_parts), session_id=thread_id)

    def _session_id_in(self, line: str) -> str | None:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return None
        if isinstance(event, dict) and event.get("type") == "thread.started":
            return self._extract_thread_id(event)
        return None

    def _extract_error(self, stdout_text: str) -> str | None:
        error_msg: str | None = None
        for line in stdout_text.split("\n"):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "turn.failed":
                error = event.get("error")
                if isinstance(error, dict) and error.get("message"):
                    error_msg = str(error["message"])
            elif event.get("type") == "error" and error_msg is None:
                error_msg = str(event.get("message") or "Codex reported an error")
            elif self.file_output and event.get("type") == "turn.completed":
                # Attachment turns check diagnostics before parsing the reply.
                error_msg = None
        return self._unwrap_api_error(error_msg) if error_msg else None

    def _binary_not_found_message(self) -> str:
        return (
            f"Codex binary not found at '{self.codex_path}'. "
            "Ensure the OpenAI Codex CLI is installed and in PATH."
        )

    # ──── Private ────

    @staticmethod
    def _unwrap_api_error(message: str) -> str:
        """Codex embeds raw API error JSON in messages; surface its inner text."""
        try:
            payload = json.loads(message)
        except json.JSONDecodeError:
            return message
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict) and error.get("message"):
                return str(error["message"])
        return message

    @staticmethod
    def _extract_thread_id(event: dict[str, Any]) -> str | None:
        thread_id = event.get("thread_id")
        if thread_id:
            return str(thread_id)
        thread = event.get("thread", {})
        if isinstance(thread, dict):
            tid = thread.get("id")
            if tid:
                return str(tid)
        return None
