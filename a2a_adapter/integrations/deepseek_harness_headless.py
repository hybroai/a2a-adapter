"""
DeepSeek Harness headless CLI adapter for A2A Protocol.

Wraps ``dsh --profile headless`` as a subprocess via BaseA2AAdapter's
built-in subprocess infrastructure, with the task on stdin. This adapter
keeps no state: it does not use dsh's ``--session-id`` resume, so every turn
is a fresh dsh session and ``context_id`` carries no history. Prefer
``DeepSeekHarnessAdapter`` (the SDK runtime), which keeps one durable session
per conversation.
"""

import asyncio
import math
import os
import uuid
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing, nullcontext
from typing import Any

from .._file_input import (
    FILE_SUFFIXES,
    _in_worker,
    prompt_with_files,
    read_files,
    staged_files,
)
from .._file_output import OUTPUT_TYPES, Outbox, outbox
from .._image_input import (
    ImageInputPolicy,
    allowed_types,
    has_attachments,
    message_text_for_images,
)
from ..base_adapter import (
    AdapterMetadata,
    AgentMessages,
    BaseA2AAdapter,
    CommandResult,
    ParseResult,
    _AdapterClosedError,
)
from ..exceptions import CancelledByAdapterError, UserFacingError
from .deepseek_harness import _INSTALL_COMMANDS, DeepSeekHarnessAdapter


class DeepSeekHarnessHeadlessAdapter(BaseA2AAdapter):
    """Stateless adapter for the DeepSeek Harness ``dsh`` headless CLI.

    Each request runs ``dsh --profile headless`` once in ``working_dir`` and
    returns the final answer it prints. ``DSH_HOME`` is resolved like
    ``DeepSeekHarnessAdapter`` (``dsh_home``, else a non-empty ``DSH_HOME``,
    else a per-user state directory) unless ``env_vars`` already sets it; a
    relative ``env_vars`` value is taken relative to ``working_dir``.

    Without ``dsh_path`` the adapter launches the runtime bundled with
    deepseek-harness-sdk directly, else ``dsh`` on PATH. On Windows the
    ``dsh`` console script waits on the runtime instead of replacing itself,
    so killing it on cancel or timeout leaves the runtime running; pass the
    runtime executable itself as ``dsh_path`` there. On POSIX the whole
    process group is killed, so this does not apply.

    The CLI takes only text, so files go through private, git-ignored
    folders in ``working_dir``, named in the prompt and removed after the
    turn. That follows the source of dsh 0.2.1rc2 and is tested with a fake
    CLI only, not with the real one.

    Args:
        image_input: Accept static inline images next to a text prompt.
            Requires the ``images`` extra and a model that takes images,
            such as dsh's default ``deepseek-flash``; the adapter cannot
            check the model.
        image_mime_types: Optional subset of PNG, JPEG, WebP and GIF.
            Requires ``image_input=True``.
        file_input: Accept inline text files next to a text prompt. Only
            enable it for clients you trust: a file can hold instructions
            the agent follows.
        file_mime_types: Optional subset of the supported text types.
            Requires ``file_input=True``.
        file_output: Return files dsh puts in the turn's outbox. dsh needs
            write access in ``working_dir``, as its default permission mode
            gives. Only enable it for clients you trust: dsh can copy any
            file it can read.

    Example::

        from a2a_adapter import DeepSeekHarnessHeadlessAdapter, serve_agent

        adapter = DeepSeekHarnessHeadlessAdapter(working_dir="/path/to/project")
        serve_agent(adapter, host="127.0.0.1", port=9014)
    """

    _rejects_attachments = True
    # dsh starts each shell command in a session of its own (0.2.1rc2).
    _kill_detached_descendants = True

    def __init__(
        self,
        working_dir: str,
        timeout: int = 600,
        dsh_path: str | None = None,
        cli_args: Sequence[str] | None = None,
        env_vars: dict[str, str] | None = None,
        dsh_home: str | None = None,
        name: str = "",
        description: str = "",
        skills: list[dict] | None = None,
        agent_provider: dict | None = None,
        documentation_url: str | None = None,
        icon_url: str | None = None,
        *,
        image_input: bool = False,
        image_mime_types: Sequence[str] | None = None,
        file_input: bool = False,
        file_mime_types: Sequence[str] | None = None,
        file_output: bool = False,
    ) -> None:
        if isinstance(cli_args, str):
            raise TypeError("cli_args must be a sequence of arguments, not a string")
        policy = ImageInputPolicy(image_input, image_mime_types)
        self._file_types = allowed_types("file", file_input, file_mime_types, FILE_SUFFIXES)
        if image_input and not working_dir:
            raise ValueError("image_input requires a working_dir.")
        if file_input and not working_dir:
            raise ValueError("file_input requires a working_dir.")
        if not isinstance(file_output, bool):
            raise ValueError("file_output must be a boolean.")
        if file_output and not working_dir:
            raise ValueError("file_output requires a working_dir.")
        self.file_output = file_output
        self._input_types = (*policy.mime_types, *self._file_types)
        if self._input_types:
            # Only now: with a policy, the server refuses a card that lists image types,
            # and a subclass that reads the files itself may have one.
            self._image_policy = policy
            self._rejects_attachments = False
        self._decode_lock = asyncio.Lock()
        super().__init__(working_dir=working_dir, timeout=timeout, env_vars=env_vars)
        env_home = self.env_vars.get("DSH_HOME", "").strip()
        if env_home:
            # dsh runs in working_dir, so resolve a relative home there too.
            self.env_vars["DSH_HOME"] = os.path.abspath(
                os.path.join(working_dir, os.path.expanduser(env_home))
            )
        else:
            self.env_vars["DSH_HOME"] = DeepSeekHarnessAdapter._resolve_dsh_home(
                dsh_home, working_dir
            )
        self.dsh_path = dsh_path
        self._launched = dsh_path or "dsh"
        self.cli_args = list(cli_args or [])
        self._name = name
        self._description = description
        self._skills = skills or []
        self._agent_provider = agent_provider
        self._documentation_url = documentation_url
        self._icon_url = icon_url

    # ──── Public Interface ────

    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs: Any) -> str:
        context = kwargs.get("context")
        attached = self._input_types and has_attachments(context)
        if attached:
            user_input = message_text_for_images(context)
            if not user_input.strip():
                kind = "files" if self._file_types else "images"
                raise UserFacingError(f"DeepSeek Harness requires a text prompt alongside {kind}.")
        elif not user_input.strip():
            raise ValueError("DeepSeek Harness headless needs a non-empty task")
        key = context_id or "_default"
        # Turns share no state and take no lock, so concurrent calls without
        # a context need their own ids to stay cancellable.
        task_id = context.task_id if context else uuid.uuid4().hex
        if attached or self.file_output:
            turn = self._owned_stream(
                task_id,
                lambda _deadline: self._file_turn(
                    context if attached else None, user_input, key, task_id
                ),
            )
            async with aclosing(turn):
                return await anext(turn)
        stops = self._closing
        os.makedirs(self.env_vars["DSH_HOME"], exist_ok=True)
        return await self._run_subprocess(key, task_id, user_input=user_input, stops=stops)

    async def _file_turn(
        self, attachments: Any, text: str, key: str, task_id: str
    ) -> AsyncGenerator[str, None]:
        try:
            files = []
            if attachments is not None:
                async with self._hold(self._decode_lock):  # decode one message's images at a time
                    files = await _in_worker(
                        lambda: read_files(attachments, self._image_policy, self._file_types)
                    )
            self._check_open()
            # Leaving these kills and reaps dsh and its commands, then removes the folders.
            async with staged_files(files, self.working_dir) if files else nullcontext([]) as paths:
                self._check_open()
                async with outbox(self.working_dir) if self.file_output else nullcontext() as box:
                    answer = await self._run_with_folders(text, paths, box, key, task_id)
        except (CancelledByAdapterError, UserFacingError, _AdapterClosedError):
            raise
        except Exception:
            if attachments is None:
                raise
            # dsh prints its reasoning on stderr: that, or an OSError, can quote a file or path.
            raise UserFacingError(
                "DeepSeek Harness could not process the attached files."
            ) from None
        yield answer

    async def _run_with_folders(
        self, text: str, paths: list[str], box: Outbox | None, key: str, task_id: str
    ) -> str:
        prompt = text
        if paths:
            # Absolute, since the agent has a tool that changes its working directory.
            prompt = prompt_with_files(
                text, [os.path.abspath(os.path.join(self.working_dir, path)) for path in paths]
            )
        if box is not None:
            prompt += box.absolute_instruction
        os.makedirs(self.env_vars["DSH_HOME"], exist_ok=True)
        reply = await self._run_subprocess(
            key,
            task_id,
            user_input=prompt,
            # Keeps dsh's stderr out of the error that _file_turn replaces, too.
            build_command=(lambda: self._build_command(prompt, key)) if paths else None,
            allow_empty_text=box is not None,
            # Only _owned_stream times this turn: a second timer could cut short the wait
            # for dsh's exit, and the folders would go before dsh.
            deadline=math.inf,
        )
        if box is None:
            return reply
        files, note = await box.collect()
        if not (reply or files or note):
            raise RuntimeError("DeepSeek Harness returned no visible output")
        messages = ["\n\n".join(filter(None, (reply, note)))] if reply or note else []
        return AgentMessages(*messages, files=files)

    def supports_streaming(self) -> bool:
        return False

    def get_metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name=self._name or "DeepSeek Harness (headless)",
            description=self._description or "DeepSeek Harness coding agent, one task per request",
            input_modes=["text", *self._input_types],
            output_modes=["text", *OUTPUT_TYPES] if self.file_output else ["text"],
            streaming=False,
            skills=self._skills,
            provider=self._agent_provider,
            documentation_url=self._documentation_url,
            icon_url=self._icon_url,
        )

    # ──── Hooks ────

    def _build_command(self, message: str, context_key: str) -> CommandResult:
        # The task goes through stdin: dsh reads a positional task starting
        # with "-" as an option even after "--", and argv has a size limit.
        launch = self._launch_args()
        self._launched = launch[0]
        args = [*launch, "--profile", "headless", *self.cli_args]
        return CommandResult(args=args, used_resume=False, stdin=message)

    def _launch_args(self) -> tuple[str, ...]:
        if self.dsh_path is not None:
            return (self.dsh_path,)
        try:
            from deepseek_harness_runtime import resolve_bundled_launch_args

            return tuple(resolve_bundled_launch_args())
        except (ImportError, FileNotFoundError):
            return ("dsh",)

    def _parse_invoke_output(self, stdout_text: str, context_key: str) -> ParseResult:
        return ParseResult(text=stdout_text.strip(), session_id=None)

    def _binary_not_found_message(self) -> str:
        if self.dsh_path is not None:
            return f"dsh binary not found at '{self._launched}'. Check dsh_path."
        return (
            f"dsh binary not found at '{self._launched}'. Pass dsh_path, or "
            f"install the runtime that ships with the extra.\n{_INSTALL_COMMANDS}"
        )
