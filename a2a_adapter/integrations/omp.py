"""omp (oh-my-pi) coding agent adapter for the A2A Protocol.

omp is a fork of Pi and keeps Pi's JSONL RPC shape (``omp --mode rpc``), so
this module started as a copy of ``pi.py``. The parts still shared with it
(spawning, the stderr tail, JSONL parsing, extension-UI answers, the group
watch, close, and the start, close and unanswered-request note of a conversation)
should stay in step: check a fix to one file against the other. Only omp can
also take a stopped or failed request out of its session
(``remove_unanswered_requests``).

The turn, abort and cancel core differs by design. The stdout reader
dispatches every frame, in arrival order, into the state machine of the one
active turn (``_Turn``), whether or not anyone reads the turn's text; the
generator returned by :meth:`OmpRpcProcess.prompt` only consumes that text.
A turn ends in one place, ``_Turn.finish``. Each turn has at most one abort
task, started by whichever comes first of a cancelled reader,
:meth:`OmpRpcProcess.abort` and the turn's timeout; it writes the one
``abort``, waits until omp settled (at most until the abort's grace deadline),
then kills omp: an ``abort`` stops only omp's foreground command, not its
background jobs. The ``abort`` still comes first, since omp records it in the
session; without it the next turn can take the ended request up again. Every
kill on a turn path goes through ``_kill_once``.
"""

from __future__ import annotations

import asyncio
import enum
import json
import logging
import os
from asyncio.subprocess import PIPE, Process, create_subprocess_exec
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import suppress
from typing import Any

from .._file_output import OUTPUT_TYPES
from .._image_input import (
    ImageInputPolicy,
    RpcTurnGate,
    model_supports_images,
    starts_with_slash_command,
)
from ..base_adapter import (
    AdapterMetadata,
    _FAILED_NOTE,
    _STOPPED_NOTE,
    _MessageTexts,
    _cancel_and_wait,
    _child_env,
    _forget_own_group,
    _forget_own_group_if_empty,
    _kill_process_tree,
    _owns_group,
    _spawn_cli,
    _spawn_owned,
    _wait_reaped,
    default_state_dir,
)
from ..exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from ._rpc_pool import RpcFileTurn, RpcPoolAdapter, digest_name

logger = logging.getLogger(__name__)

# Extension UI requests that block omp until answered. Each is answered
# with ``cancelled: true``, which denies the tool that asked.
_BLOCKING_EXTENSION_UI_METHODS = {"select", "confirm", "input", "editor", "form", "ask"}

_GROUP_POLL_INTERVAL = 0.5  # how often to check whether omp exited, and its group emptied
_SETTLE_POLL_INTERVAL = 0.2  # between get_state calls while waiting for omp to settle
_EXIT_DRAIN = 0.5  # how long frames omp wrote before exiting may still be dispatched
_STDERR_WAIT = 1.0  # how long a startup failure waits for omp's stderr
_TIMEOUT_ABORT_GRACE = 2.0  # most time the abort of a timed-out turn may take
_REMOVAL_TIMEOUT = 5.0  # most time omp may take to remove a request that just failed
_STDOUT_LIMIT = 10 * 1024 * 1024  # longest JSONL line read from omp
_DEFAULT_IMAGE_INPUT_LIMIT = 64 * 1024 * 1024

# Used instead of _STOPPED_NOTE and _FAILED_NOTE when the request was taken out of the
# session. Without "not one that is still shown", "retry my last request" ran an earlier,
# finished job again.
# "Any other": a stopped or failed request that stayed lost its own note if that note stood
# in the message taken out.
_REMOVED_NOTE = (
    "[Note from the server: the latest request in this conversation failed or was stopped before "
    "it was finished. It is no longer shown here, and part of it may already have been done. If "
    "the message below asks to retry, repeat or continue something without naming it, it means "
    "that request and not one that is still shown: run nothing, say that you cannot see it, and "
    "ask for it to be sent again. Any other stopped or failed request that is still shown is "
    "withdrawn: do not carry it out, unless the message below names it. Otherwise just answer the "
    "message below.]\n\n"
)


def _validate_omp_image_args(cli_args: Sequence[str]) -> None:
    if not any(arg == "--no-extensions" for arg in cli_args):
        raise ValueError(
            "omp image_input requires --no-extensions in cli_args so extensions cannot "
            "consume or replace image prompts."
        )
    for arg in cli_args:
        name = arg.split("=", 1)[0]
        if name in {
            "-e",
            "--extension",
            "--trusted-extension",
            "--hook",
            "--plugin-dir",
        }:
            raise ValueError("omp image_input cannot be combined with extension or hook flags.")


class OmpRpcError(RuntimeError):
    """Base error for omp RPC failures."""


class OmpCommandError(OmpRpcError):
    """omp rejected an RPC command."""


class OmpCommandTimeoutError(OmpRpcError):
    """omp did not answer an RPC command before its deadline."""


class OmpProtocolError(OmpRpcError):
    """omp emitted malformed or unexpected protocol output."""


class OmpStartupError(OmpRpcError):
    """omp failed before its session was open."""


class OmpTurnAbortedError(OmpRpcError):
    """The omp turn was aborted."""


class OmpTurnError(OmpRpcError):
    """omp ended the turn with an error.

    Not shown to clients: its text comes from omp and the provider and can
    hold URLs or upstream error bodies.
    """


class OmpCostCapError(OmpTurnError, UserFacingError):
    """omp stopped the turn at its cost cap (a fixed message; the detail is logged)."""


class OmpTurnTimeoutError(OmpRpcError, UserFacingError):
    """The omp turn exceeded its configured timeout."""


class OmpImageInputError(OmpRpcError, UserFacingError):
    """A fixed, client-safe error for an image turn omp could not confirm."""


class OmpProcessLostError(OmpRpcError):
    """The omp process was lost during a turn.

    ``accepted`` distinguishes failures before omp admitted the prompt from
    an uncertain outcome after it did and may have run tools.
    """

    def __init__(self, message: str, *, accepted: bool) -> None:
        super().__init__(message)
        self.accepted = accepted


class _ProcessExitedError(OmpRpcError):
    """Internal: omp exited."""


class _State(enum.Enum):
    NEW = "new"  # registered, prompt line not written
    SENT = "sent"  # written, reply not seen
    RUNNING = "running"  # admitted
    POST_RESULT = "post_result"  # its prompt_result seen, the session not settled
    DONE = "done"


_END = object()  # end marker on a turn's text queue


class _Abort:
    """The one abort of a turn: its task, ``abort`` id, answer and deadline."""

    def __init__(self, deadline: float, timeout_error: OmpTurnTimeoutError | None) -> None:
        self.deadline = deadline
        self.timeout_error = timeout_error  # set if the turn's timeout started it
        self.abort_id: str | None = None
        self.acked = False
        self.wake = asyncio.Event()
        self.task: asyncio.Task[None] | None = None
        self.check: asyncio.Task[None] | None = None  # a get_state of ours
        self.check_unanswered = False  # a get_state of ours timed out unanswered
        self.next_check = 0.0


class _Turn:
    """One prompt's state, driven by the stdout reader."""

    def __init__(self, turn_id: str, *, allow_empty_text: bool = False) -> None:
        self.id = turn_id
        self.allow_empty_text = allow_empty_text
        self.state = _State.NEW
        self.collected: list[str] = []  # command_output seen before the reply
        self.result: dict[str, Any] | None = None
        self.wake_up_failure: BaseException | None = None  # the last wake-up run's
        self.out: asyncio.Queue[Any] = asyncio.Queue()
        self.outcome: BaseException | None = None
        self.timer: asyncio.TimerHandle | None = None
        self.deadline = 0.0  # loop time the turn may run until
        self.abort: _Abort | None = None
        self.detached = False  # no generator reads the text any more
        self.emitted = False  # any text came in
        self.texts = _MessageTexts()
        self.images_expected = 0

    @property
    def done(self) -> bool:
        return self.state is _State.DONE

    def emit(self, text: Any) -> None:
        if text and not self.detached and not self.done:
            self.emitted = True
            if piece := self.texts.add(str(text)):
                self.out.put_nowait(piece)

    def wake(self) -> None:
        if self.abort is not None:
            self.abort.wake.set()

    def finish(self, outcome: BaseException | None) -> bool:
        """End the turn with ``outcome`` (None: completed). The first call wins.

        Once an abort was requested the outcome is always an abort, or the
        timeout that requested it. A run without text fails unless the caller
        judges the answer (``allow_empty_text``). A local command may print nothing.
        """
        if self.done:
            return False
        if self.abort is not None and self.abort.timeout_error is not None:
            outcome = self.abort.timeout_error
        elif self.abort is not None and not isinstance(outcome, OmpTurnAbortedError):
            outcome = OmpTurnAbortedError("omp turn was aborted")
        elif (
            outcome is None
            and self.state in (_State.RUNNING, _State.POST_RESULT)
            and not self.emitted
            and not self.allow_empty_text
        ):
            outcome = OmpTurnError("omp returned no output")
        self.outcome = outcome
        self.state = _State.DONE
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        self.out.put_nowait(_END)
        self.wake()
        return True


def _result_outcome(result: dict[str, Any] | None, *, private: bool) -> BaseException | None:
    """The outcome of a ``prompt_result``: None when completed."""
    result = result or {}
    status = result.get("status")
    if status == "completed":
        return None
    if status == "aborted":
        return OmpTurnAbortedError("omp aborted the turn")
    error = result.get("error")
    error = error if isinstance(error, dict) else {}
    message = "" if private else str(error.get("message") or "").strip()
    if status == "error":
        if error.get("code") == "cost_cap":
            logger.warning("omp stopped at its cost cap: %s", message or "limit reached")
            return OmpCostCapError("omp stopped at its cost cap")
        return OmpTurnError(f"omp turn failed: {message}" if message else "omp turn failed")
    detail = "" if private else f" {status!r}"
    return OmpTurnError(f"omp ended the turn with an unknown status{detail}")


def _run_outcome(messages: Any) -> BaseException | None:
    """How a run ended, from its ``agent_end`` messages: None when it completed.

    omp derives a ``prompt_result`` the same way; a wake-up run after the
    result gets none, so its ``agent_end`` is all there is.
    """
    for message in reversed(messages if isinstance(messages, list) else []):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        reason = message.get("stopReason")
        if reason == "error":
            detail = str(message.get("errorMessage") or "").strip()
            return OmpTurnError(
                f"omp background run failed: {detail}" if detail else "omp background run failed"
            )
        if reason == "aborted":
            return OmpTurnAbortedError("omp aborted a background run")
        return None
    return None


def _is_unanswered(request_id: str, data: dict[str, Any], *, partial_counts: bool) -> bool:
    """Whether the session's branch ends in this request with no answer to it.

    ``data`` is a ``get_entries`` reply for what came after the request. A tool
    call without a result is no answer, and neither is an aborted or failed
    message; with ``partial_counts`` one that has text is.
    Raises AttributeError, KeyError or TypeError if the reply is damaged.
    """
    if not request_id or not isinstance(request_id, str):
        return False
    entries = {entry.get("id"): entry for entry in data.get("entries") or []}
    at = data.get("leafId")
    # Each entry once: the parents of a damaged session can form a circle.
    while at is not None and (entry := entries.pop(at, None)) is not None:
        at = entry.get("parentId")
        if entry["type"] in ("compaction", "reset_boundary"):
            return False  # taking the request out would undo a /compact or /clear
        if entry["type"] != "message":
            continue
        message = entry.get("message") or {}
        if message.get("role") == "fileMention":
            continue  # part of the request: a file it names with @
        details = message.get("details")  # any type: an extension's tool may set it
        if isinstance(details, dict) and details.get("executed") is False:
            continue  # omp's own result for a tool call that it never started
        if message.get("role") != "assistant":
            return False
        if message.get("stopReason") in ("aborted", "error"):
            if not partial_counts:
                continue
        elif message.get("stopReason") != "toolUse":
            return False
        for block in message["content"]:
            if block.get("type") == "text" and (block.get("text") or "").strip():
                return False
    return at == request_id


def _is_home(path: str) -> bool:
    return os.path.realpath(path) == os.path.realpath(os.path.expanduser("~"))


class OmpRpcProcess:
    """Own one long-lived ``omp --mode rpc`` process and one durable omp session."""

    def __init__(
        self,
        *,
        command: Sequence[str],
        cli_args: Sequence[str] | None = None,
        working_dir: str,
        session_dir: str,
        env_vars: dict[str, str] | None = None,
        model: str | None = None,
        approval_mode: str | None = None,
        timeout: float = 600,
        startup_timeout: float = 30,
        cancel_grace_timeout: float = 10,
        image_mode: bool = False,
        file_mode: bool = False,
        max_input_bytes: int = _DEFAULT_IMAGE_INPUT_LIMIT,
    ) -> None:
        if isinstance(command, str):
            raise TypeError("command must be a sequence of arguments, not a string")
        command_list = list(command)
        if not command_list:
            raise ValueError("omp command must not be empty")
        if isinstance(cli_args, str):
            raise TypeError("cli_args must be a sequence of arguments, not a string")
        cli_args_list = list(cli_args or [])
        if "--" in cli_args_list:
            # Own flags (--mode rpc, --session-dir, ...) follow cli_args: omp
            # would read them as prompt text.
            raise ValueError("cli_args must not contain '--'")

        self.command = command_list
        self.cli_args = cli_args_list
        self.working_dir = working_dir
        self.session_dir = session_dir
        self.env_vars = dict(env_vars) if env_vars else {}
        self.model = model
        self.approval_mode = approval_mode
        self.timeout = timeout
        self.startup_timeout = startup_timeout
        self.cancel_grace_timeout = cancel_grace_timeout
        self._private_errors = image_mode or file_mode
        self._file_mode = file_mode
        self.max_input_bytes = max_input_bytes

        self.session_id: str | None = None
        self.resumed: bool | None = None
        self.removed_request = False  # start() took a request out of the session

        self._process: Process | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._write_lock = asyncio.Lock()
        self._request_number = 0
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._exit_task: asyncio.Task[None] | None = None
        self._group_task: asyncio.Task[None] | None = None
        self._ready: asyncio.Future[dict[str, Any]] | None = None
        self._startup_notice: str | None = None
        self._failure: BaseException | None = None
        self._closing = False
        self._close_task: asyncio.Task[None] | None = None
        self._killed = False
        self._kill_requested = False  # kill_now() came before omp was spawned
        self._active: _Turn | None = None
        self.run_started = False  # the last prompt is in the session: omp began to work on it
        self._abort_turns: dict[str, _Turn] = {}  # abort request id -> its turn
        self._stderr_tail: deque[bytes] = deque(maxlen=64)

    @property
    def is_running(self) -> bool:
        return (
            self._process is not None
            and self._process.returncode is None
            and self._failure is None
            and not self._closing
            and not self._killed  # a kill may not be reaped yet
        )

    # ──── Startup ────

    def _build_args(self, session_dir: str) -> list[str]:
        if isinstance(self.command, str):
            raise TypeError("command must be a sequence of arguments, not a string")
        if not self.command:
            raise ValueError("omp command must not be empty")
        if isinstance(self.cli_args, str):
            raise TypeError("cli_args must be a sequence of arguments, not a string")
        if "--" in self.cli_args:
            raise ValueError("cli_args must not contain '--'")
        args = [
            *self.command,
            *self.cli_args,
            "--mode",
            "rpc",
            "--session-dir",
            session_dir,
        ]
        if self.model:
            args.extend(["--model", self.model])
        if self.approval_mode:
            args.extend(["--approval-mode", self.approval_mode])
        if _is_home(self.working_dir):
            # Started in ~, omp would move to a temporary directory.
            args.append("--allow-home")
        return args

    async def start(self) -> None:
        """Start omp, wait for ``ready`` and open the durable session.

        Any failure, a cancel included, closes the process before it is
        re-raised.
        """
        if self.is_running:
            return
        if self._process is not None:
            raise OmpRpcError("An OmpRpcProcess instance cannot be restarted")
        if not os.path.isdir(self.working_dir):
            raise FileNotFoundError(f"Working directory does not exist: '{self.working_dir}'")

        session_dir = os.path.abspath(self.session_dir)
        args = self._build_args(session_dir)
        os.makedirs(session_dir, exist_ok=True)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout
        try:
            self._process = await _spawn_owned(
                create_subprocess_exec,
                *args,
                _spawner=_spawn_cli,
                stdin=PIPE,
                stdout=PIPE,
                stderr=PIPE,
                cwd=self.working_dir,
                env=_child_env(self.env_vars),
                limit=_STDOUT_LIMIT,
                # omp's tools start background jobs in process groups of
                # their own; kill those with omp.
                sweep_descendants=True,
            )
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"omp executable not found at '{self.command[0]}'. "
                "Install omp or set omp_command."
            ) from error
        if self._kill_requested or self._closing:
            # Killed or closed while the spawn was in flight: nothing else
            # knows this process yet.
            self.kill_now()
            await _wait_reaped(self._process)
            raise OmpStartupError(
                "omp was killed while starting"
                if self._kill_requested
                else "omp RPC process is closing"
            )

        self._ready = loop.create_future()
        self._stdout_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())
        self._exit_task = asyncio.create_task(self._watch_exit())
        self._group_task = asyncio.create_task(self._watch_group())

        try:
            await self._open(session_dir, deadline)
        except BaseException:
            await asyncio.shield(self.close())
            raise

    async def _open(self, session_dir: str, deadline: float) -> None:
        loop = asyncio.get_running_loop()
        await self._wait_ready(deadline)
        try:
            provider = model_id = None
            if self.model:
                state = await self.request({"type": "get_state"}, timeout=deadline - loop.time())
                current = (state.get("data") or {}).get("model") or {}
                provider, model_id = current.get("provider"), current.get("id")

            command: dict[str, Any] = {"type": "open_session", "sessionDir": session_dir}
            if provider and model_id:
                # Otherwise omp restores the model the session recorded.
                command.update(provider=provider, modelId=model_id)
            try:
                opened = await self.request(command, timeout=deadline - loop.time())
            except OmpCommandError as error:
                if "Could not restore model" in str(error):
                    raise OmpStartupError(
                        f"omp could not reopen the session in {session_dir}: {error}. "
                        "Set the adapter's model to one available now, or remove the session."
                    ) from error
                raise OmpStartupError(
                    f"omp could not open the session in {session_dir}: {error}"
                ) from error
            data = opened.get("data") or {}
            if data.get("cancelled"):
                raise OmpStartupError(
                    f"omp cancelled opening the session in {session_dir} (an extension "
                    "refused the switch)"
                )
            await self._settle_at_startup(deadline)
            if data.get("resumed"):
                # omp normally hides aborted and failed messages, also their text, from
                # the model when it reopens: the request would stand there alone.
                self.removed_request = await self.remove_unanswered_requests(
                    deadline, partial_counts=False
                )
        except OmpCommandTimeoutError as error:
            raise OmpStartupError(
                f"omp did not finish starting within {self.startup_timeout} seconds"
            ) from error
        except OmpStartupError:
            raise
        except OmpRpcError as error:
            raise OmpStartupError(f"omp failed to start: {error}") from error

        self.session_id = data.get("sessionId")
        self.resumed = bool(data.get("resumed"))
        logger.info("omp session %s opened (resumed: %s)", self.session_id, self.resumed)

    async def _wait_ready(self, deadline: float) -> None:
        ready = self._ready
        assert ready is not None
        loop = asyncio.get_running_loop()
        await asyncio.wait({ready}, timeout=max(deadline - loop.time(), 0))
        if ready.done() and not ready.cancelled():
            error = ready.exception()
            if error is None:
                return
            reason = str(error)
        else:
            reason = f"none within {self.startup_timeout} seconds"

        self._signal_failure(OmpStartupError("omp did not start"))
        self._kill_once()
        if self._stderr_task is not None:
            await asyncio.wait({self._stderr_task}, timeout=_STDERR_WAIT)
        detail = None if self._private_errors else (self._startup_notice or self._stderr_text())
        message = f"omp's ready frame was not received ({reason})"
        if detail:
            message += f": {detail}"
        raise OmpStartupError(message)

    async def _settle_at_startup(self, deadline: float) -> None:
        """Abort work a resumed session is still running (an opt-in goal continuation)."""
        loop = asyncio.get_running_loop()
        state = await self.request({"type": "get_state"}, timeout=deadline - loop.time())
        if (state.get("data") or {}).get("isSettled") is not False:
            return
        logger.warning("omp resumed a session with work still running; aborting that work")
        await self.request({"type": "abort"}, timeout=deadline - loop.time())
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise OmpStartupError(
                    f"omp's resumed session did not settle within {self.startup_timeout} "
                    "seconds after an abort"
                )
            await asyncio.sleep(min(_SETTLE_POLL_INTERVAL, remaining))
            state = await self.request({"type": "get_state"}, timeout=deadline - loop.time())
            if (state.get("data") or {}).get("isSettled") is not False:
                return

    async def remove_unanswered_requests(self, deadline: float, *, partial_counts: bool) -> bool:
        """Take stopped or failed requests without an answer out of the end of the conversation.

        The model would see them right before the next message and carry them
        out. More than one can stand there, if an earlier one could not be taken
        out. omp keeps them in its file, on a side branch. True if omp took one
        out; after an exception omp may still be doing it.
        """
        loop = asyncio.get_running_loop()

        async def ask(command: dict[str, Any]) -> dict[str, Any]:
            reply = await self.request(command, timeout=deadline - loop.time())
            return reply.get("data") or {}

        removed = False
        try:
            requests = (await ask({"type": "get_branch_messages"})).get("messages") or []
            for request in reversed(requests):
                request_id = request.get("entryId")
                after = await ask({"type": "get_entries", "since": request_id})
                if not _is_unanswered(request_id, after, partial_counts=partial_counts):
                    break
                moved = await ask({"type": "navigate_tree", "entryId": request_id})
                if moved.get("cancelled") is not False:
                    break
                removed = True
        except OmpCommandError as error:  # an older omp, or a reply over its 1 MiB limit
            logger.warning("omp could not take out an unanswered request: %s", error)
        except (AttributeError, KeyError, TypeError):  # leave a damaged session as it is
            logger.warning("omp's reply about an unanswered request is damaged", exc_info=True)
        return removed

    # ──── Requests ────

    def _next_id(self) -> str:
        self._request_number += 1
        return f"a2a-{self._request_number}"

    async def request(
        self, command: dict[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        """Send one correlated RPC command and await its reply.

        ``timeout`` None means the turn timeout; a time left of zero or less
        times out at once, without writing.
        """
        kind = command.get("type")
        if not self.is_running:
            raise self._not_running_error() from self._failure
        limit = self.timeout if timeout is None else timeout
        if limit <= 0:
            raise OmpCommandTimeoutError(f"omp RPC command {kind!r} timed out")

        request_id = self._next_id()
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            async with asyncio.timeout(limit):
                try:
                    await self._write_payload({**command, "id": request_id})
                except OmpRpcError:
                    if not future.done():
                        raise
                    # omp was lost while this waited to write: raise that cause.
                response = await future
        except TimeoutError:
            if future.done() and not future.cancelled():
                lost = future.exception()
                if lost is not None:  # omp was lost before the time ran out
                    raise lost from None
            raise OmpCommandTimeoutError(f"omp RPC command {kind!r} timed out") from None
        finally:
            # A late reply then finds no future and is dropped.
            self._pending.pop(request_id, None)
            if future.done() and not future.cancelled():
                future.exception()  # read, so asyncio does not log it

        if not response.get("success", False):
            if self._private_errors:
                raise OmpCommandError("omp rejected an RPC command")
            error = response.get("error") or "unknown omp RPC error"
            raise OmpCommandError(f"omp rejected {kind!r}: {error}")
        return response

    def _not_running_error(self) -> OmpRpcError:
        """Why omp cannot take a command, as specific as is known yet."""
        if self._failure is not None:
            return OmpRpcError(f"omp RPC process is not running: {self._failure}")
        if self._killed:  # the exit watcher has not recorded the exit yet
            return OmpRpcError("omp RPC process was killed")
        if self._closing:  # the close task has not run yet
            return OmpRpcError("omp RPC process is closing")
        return OmpRpcError("omp RPC process is not running")

    async def _write_payload(self, payload: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None or not self.is_running:
            raise self._not_running_error() from self._failure
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode()
        try:
            async with self._write_lock:
                if not self.is_running:  # lost while waiting for the lock
                    raise self._not_running_error() from self._failure
                process.stdin.write(encoded)
                await process.stdin.drain()
        except OSError as error:
            raise OmpRpcError(f"could not write to omp: {error}") from error

    # ──── Turns ────

    async def prompt(
        self,
        message: str,
        images: Sequence[dict[str, str]] | None = None,
        *,
        deadline: float | None = None,
        can_send: Callable[[], None] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Run one prompt, yielding its text until omp ends the turn.

        Closing or cancelling the generator before the end aborts the turn,
        unless omp already ended it, and kills omp. That is waited for (bounded
        by ``cancel_grace_timeout``, plus up to 5 seconds to reap omp) before
        what came in is re-raised; the turn's own outcome is raised only to a
        reader that saw its end.
        """
        if self._active is not None:
            raise OmpRpcError("omp already has an active turn")
        if not self.is_running:
            raise self._process_lost(self._failure or self._not_running_error(), accepted=False)

        loop = asyncio.get_running_loop()
        # A turn with files or an outbox has a deadline, and the adapter judges its answer.
        turn = _Turn(self._next_id(), allow_empty_text=self._file_mode and deadline is not None)
        self._active = turn
        self.run_started = False
        turn.images_expected = len(images or ())
        turn.deadline = deadline if deadline is not None else loop.time() + self.timeout
        turn.timer = loop.call_at(turn.deadline, self._on_turn_deadline, turn)
        try:
            await self._write_prompt(
                turn,
                message,
                images=images,
                can_send=can_send,
            )
            while True:
                item = await turn.out.get()
                if images and loop.time() >= turn.deadline:
                    if not turn.done:
                        self._on_turn_deadline(turn)
                    if turn.outcome is None:
                        turn.outcome = OmpTurnTimeoutError("omp image turn timed out")
                    break
                if item is _END:
                    break
                yield item
        except (asyncio.CancelledError, GeneratorExit):
            self._begin_abort(turn)
            turn.detached = True
            await self._wait_abort(turn, first_cancel_allowed=False)
            raise
        else:
            await self._wait_abort(turn, first_cancel_allowed=True)
        finally:
            if not turn.done:
                # Only an unexpected error leaves the turn unfinished here.
                self._abandon_turn(turn, "its turn was abandoned")
            if self._active is turn:
                self._active = None
        if turn.outcome is not None:
            raise turn.outcome

    async def _write_prompt(
        self,
        turn: _Turn,
        message: str,
        *,
        images: Sequence[dict[str, str]] | None = None,
        can_send: Callable[[], None] | None = None,
    ) -> None:
        process = self._process
        assert process is not None and process.stdin is not None
        payload: dict[str, Any] = {"type": "prompt", "id": turn.id, "message": message}
        if images:
            payload["images"] = list(images)
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode()
        if images and len(encoded) - 1 > self.max_input_bytes:
            turn.finish(OmpImageInputError("The image request exceeds the RPC input limit."))
            return
        try:
            async with self._write_lock:
                if turn.state is not _State.NEW:
                    return  # aborted or timed out while waiting: never written
                if not self.is_running:
                    turn.finish(
                        self._process_lost(
                            self._failure or self._not_running_error(), accepted=False
                        )
                    )
                    return
                if can_send is not None:
                    can_send()
                if (
                    images or self._file_mode
                ) and asyncio.get_running_loop().time() >= turn.deadline:
                    turn.finish(OmpTurnTimeoutError("omp turn timed out"))
                    return
                process.stdin.write(encoded)
                turn.state = _State.SENT  # a cancel during the drain knows the line is out
                # Bounded on its own: a parse error can end the turn (and its
                # timer) while the line is still being written.
                async with asyncio.timeout_at(turn.deadline):
                    await process.stdin.drain()
        except (AgentTimeoutError, CancelledByAdapterError) as error:
            turn.finish(error)
        except TimeoutError:
            turn.finish(OmpTurnTimeoutError(f"omp turn timed out after {self.timeout} seconds"))
            if self._kill_once():
                self._signal_failure(OmpRpcError("omp was killed: it stopped reading the prompt"))
        except Exception as error:
            if turn.state in (_State.NEW, _State.SENT):
                turn.finish(self._process_lost(error, accepted=False))

    def _on_turn_deadline(self, turn: _Turn) -> None:
        turn.timer = None
        if turn.done or (turn.abort is not None and turn.abort.timeout_error is not None):
            return  # the image loop in prompt() calls this too
        error = OmpTurnTimeoutError(f"omp turn timed out after {self.timeout} seconds")
        if turn.abort is None and turn.state is not _State.NEW:
            self._begin_abort(turn, error)
            return
        # Another writer is stuck and holds the prompt back, or a cancel's
        # abort is still under way: neither gets more time.
        turn.finish(error)
        self._kill_once()
        self._signal_failure(OmpRpcError("omp was killed after its turn timed out"))

    def _abandon_turn(self, turn: _Turn, reason: str) -> None:
        turn.finish(OmpTurnAbortedError(f"omp turn was aborted: {reason}"))
        self._kill_once()
        self._signal_failure(OmpRpcError(f"omp was killed: {reason}"))

    # ──── Abort ────

    async def abort(self) -> None:
        """Abort the active turn, then kill omp and wait for both; never raises.

        The kill waits until omp has settled and answered the ``abort``, at
        most until the turn's grace deadline. If omp had already ended the
        turn, it is killed without an ``abort``: its jobs still run. A turn
        whose prompt was never written kills nothing. If the turn's timeout
        already started its abort, this waits for that. Cancelling the caller
        does not stop the abort.
        """
        turn = self._active
        if turn is None:
            return
        record = self._begin_abort(turn)
        if record.task is not None:
            await asyncio.wait({record.task})

    def _begin_abort(self, turn: _Turn, timeout_error: OmpTurnTimeoutError | None = None) -> _Abort:
        """The turn's abort, started now unless it exists."""
        if turn.abort is not None:
            return turn.abort
        grace = self.cancel_grace_timeout
        if timeout_error is not None:
            grace = min(grace, _TIMEOUT_ABORT_GRACE)
        record = _Abort(asyncio.get_running_loop().time() + grace, timeout_error)
        turn.abort = record
        record.task = asyncio.create_task(self._run_abort(turn, record))
        return record

    async def _wait_abort(self, turn: _Turn, *, first_cancel_allowed: bool) -> None:
        """Wait for the turn's abort task, if any.

        With ``first_cancel_allowed`` (the reader already saw the turn end),
        a first cancel only stops being waited for once the abort is done,
        then is raised. Any other cancel here is a second one: omp is killed
        and the cancel goes on at once.
        """
        record = turn.abort
        if record is None or record.task is None:
            return
        pending: asyncio.CancelledError | None = None
        while not record.task.done():
            try:
                await asyncio.wait({record.task})
            except asyncio.CancelledError as error:
                if first_cancel_allowed and pending is None:
                    pending = error
                    continue
                self._abandon_turn(turn, "a second cancellation arrived during its abort")
                raise
        if pending is not None:
            raise pending

    async def _run_abort(self, turn: _Turn, record: _Abort) -> None:
        try:
            await self._abort_turn(turn, record)
        except asyncio.CancelledError:
            self._abandon_turn(turn, "its abort was cancelled")
            raise
        except Exception:
            logger.exception("omp abort failed")
            self._abandon_turn(turn, "its abort failed")

    async def _abort_turn(self, turn: _Turn, record: _Abort) -> None:
        loop = asyncio.get_running_loop()
        if turn.state is _State.NEW:
            turn.finish(OmpTurnAbortedError("omp turn was aborted before its prompt was sent"))
            return

        failed: str | None = None
        written = None if turn.done else await self._write_abort(turn, record)
        if written is False:
            failed = "the abort could not be sent"
        elif written:
            while True:
                record.wake.clear()
                if self._failure is not None:
                    return  # omp lost, killed or closing: the turn is finished
                checking = record.check is not None and not record.check.done()
                if turn.done and record.acked and not checking and not record.check_unanswered:
                    break
                now = loop.time()
                if now >= record.deadline:
                    missing = "answer" if turn.done else "settle"
                    failed = f"it did not {missing} in time after an abort"
                    break
                if (
                    record.acked
                    and turn.state is _State.POST_RESULT
                    and not checking
                    and now >= record.next_check
                ):
                    # After an abort no session_settled may come (no run is
                    # active): ask omp whether it settled.
                    record.check = asyncio.create_task(self._settle_check(turn, record))
                with suppress(TimeoutError):
                    async with asyncio.timeout(min(_SETTLE_POLL_INTERVAL, record.deadline - now)):
                        await record.wake.wait()

        if self._failure is not None:
            return
        # Also when all went well, or the turn had ended before the abort was
        # written: the jobs omp started still run, and omp does not report them.
        reason = failed or f"its turn {'timed out' if record.timeout_error else 'was canceled'}"
        logger.log(logging.WARNING if failed else logging.DEBUG, "Killing omp: %s", reason)
        process = self._process
        self._abandon_turn(turn, reason)
        if process is not None and process.returncode is None:
            await _wait_reaped(process)

    async def _write_abort(self, turn: _Turn, record: _Abort) -> bool | None:
        """Write the turn's ``abort``: True if written, False if that failed,
        None if there is nothing to abort any more."""
        process = self._process
        request_id = self._next_id()
        record.abort_id = request_id
        encoded = (json.dumps({"type": "abort", "id": request_id}) + "\n").encode()
        try:
            # Bounded by the grace deadline: other writers hold the lock across
            # a drain, and a hung omp may stop reading its stdin.
            async with asyncio.timeout_at(record.deadline):
                async with self._write_lock:
                    if turn.done or self._failure is not None:
                        return None
                    if process is None or process.stdin is None or not self.is_running:
                        return False
                    self._abort_turns[request_id] = turn
                    process.stdin.write(encoded)
                    await process.stdin.drain()
        except TimeoutError:
            logger.warning("omp did not take an abort in time")
            return False
        except Exception as error:
            logger.warning("Could not send an abort to omp: %s", error)
            return False
        return True

    async def _settle_check(self, turn: _Turn, record: _Abort) -> None:
        loop = asyncio.get_running_loop()
        try:
            remaining = record.deadline - loop.time()
            if remaining <= 0:
                return
            settled = False
            try:
                response = await self.request({"type": "get_state"}, timeout=remaining)
                settled = (response.get("data") or {}).get("isSettled") is True
            except OmpCommandTimeoutError:
                record.check_unanswered = True
            except OmpRpcError as error:  # rejected or lost: not settled
                logger.debug("omp settle check failed: %s", error)
            if settled:
                turn.finish(OmpTurnAbortedError("omp turn was aborted"))
            record.next_check = loop.time() + _SETTLE_POLL_INTERVAL
        finally:
            record.wake.set()

    # ──── Reading omp ────

    async def _read_stdout(self) -> None:
        process = self._process
        assert process is not None and process.stdout is not None
        try:
            while True:
                try:
                    line = await process.stdout.readline()
                except ValueError as error:  # a line over the limit
                    self._protocol_failure("omp emitted an oversized JSONL line", error)
                    return
                if not line:
                    return
                try:
                    value = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    self._protocol_failure("omp emitted malformed JSONL", error)
                    return
                if not isinstance(value, dict):
                    self._protocol_failure("omp emitted a JSONL record that was not an object")
                    return
                await self._dispatch(value)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._protocol_failure("omp stdout reader failed", error)

    def _protocol_failure(self, message: str, error: Exception | None = None) -> None:
        if error is not None and not self._private_errors:
            message = f"{message}: {error}"
        self._signal_failure(OmpProtocolError(message))
        self._kill_once()

    async def _dispatch(self, frame: dict[str, Any]) -> None:
        """Handle one frame to completion; only an extension-UI answer awaits."""
        kind = frame.get("type")
        ready = self._ready
        if ready is not None and not ready.done():
            if kind == "ready":
                ready.set_result(frame)
            elif kind == "notice":
                text = str(frame.get("message") or "")
                if frame.get("level") == "error" and text:
                    self._startup_notice = text
                elif not self._private_errors:
                    logger.info("omp notice before ready: %s", text)
            else:
                detail = "unexpected" if self._private_errors else repr(kind)
                ready.set_exception(
                    OmpProtocolError(f"omp's first frame was {detail}, not 'ready'")
                )
            return

        if kind == "response":
            if frame.get("id") is None:
                self._on_parse_error(frame)
                return
            request_id = str(frame["id"])
            turn = self._active
            if turn is not None and request_id == turn.id:
                self._on_prompt_reply(turn, frame)
                return
            aborted = self._abort_turns.pop(request_id, None)
            if aborted is not None:
                self._on_abort_reply(aborted, frame)
                return
            future = self._pending.pop(request_id, None)
            if future is not None and not future.done():
                future.set_result(frame)
            return

        if kind == "extension_ui_request":
            await self._answer_extension_ui(frame)
            return

        turn = self._active
        if turn is not None and not turn.done:
            self._on_turn_frame(turn, frame)

    def _on_parse_error(self, frame: dict[str, Any]) -> None:
        """omp could not read a line (e.g. over its 64 MiB cap): it sends no id.

        Only a prompt can be that line; anything else omp would answer is a
        small command of ours. Without this the prompt waits for its timeout.
        """
        if frame.get("command") != "parse" or frame.get("success", True):
            return
        detail = self._command_detail(frame)
        turn = self._active
        if turn is not None and turn.state is _State.SENT:
            turn.finish(OmpCommandError(f"omp could not read the prompt{detail}"))
        else:
            logger.warning("omp could not parse a command%s", detail)

    def _command_detail(self, frame: dict[str, Any]) -> str:
        # The same process handles later text turns; diagnostics may echo
        # bytes from a previous image turn, even without a correlated id.
        if self._private_errors:
            return ""
        return f": {frame.get('error') or 'unknown error'}"

    def _on_prompt_reply(self, turn: _Turn, frame: dict[str, Any]) -> None:
        if turn.state not in (_State.NEW, _State.SENT):
            return
        if not frame.get("success", False):
            turn.finish(OmpCommandError(f"omp rejected the prompt{self._command_detail(frame)}"))
            return
        data = frame.get("data")
        invoked = data.get("agentInvoked") if isinstance(data, dict) else None
        if invoked is False and turn.images_expected:
            turn.collected.clear()
            turn.finish(
                OmpImageInputError("omp handled the image prompt locally instead of running it.")
            )
            return
        if isinstance(invoked, bool):
            # A slash command: what it printed before its reply is its output.
            # A plain prompt's reply has no data, so output seen before it
            # can only be a background command's.
            for text in turn.collected:
                turn.emit(text)
        turn.collected.clear()
        if invoked is False:
            turn.finish(None)  # a local command: no prompt_result follows
            return
        turn.state = _State.RUNNING
        turn.wake()

    def _on_turn_frame(self, turn: _Turn, frame: dict[str, Any]) -> None:
        kind = frame.get("type")
        state = turn.state
        if kind == "command_output":
            if state in (_State.NEW, _State.SENT):
                text = frame.get("text")
                if text:
                    turn.collected.append(str(text))
        elif kind == "agent_start":
            # Not the reply: omp can still refuse the prompt after that (no key, cost cap),
            # and the run of a slash command can start before it.
            self.run_started = True
        elif kind in ("message_start", "message_update"):
            if state not in (_State.RUNNING, _State.POST_RESULT):
                return
            message, event = frame.get("message"), frame.get("assistantMessageEvent")
            if kind == "message_start":
                if isinstance(message, dict) and message.get("role") == "assistant":
                    turn.texts.start()
            elif isinstance(event, dict):
                if event.get("type") == "start":
                    turn.texts.start()  # also when omp begins the message again
                elif event.get("type") == "text_delta":
                    turn.emit(event.get("delta"))
        elif kind == "prompt_result":
            if str(frame.get("id")) != turn.id or state is _State.POST_RESULT:
                return
            turn.result = frame
            if frame.get("sessionSettled") is False:
                # Background work is still running and may wake omp again:
                # part of this turn until session_settled.
                turn.state = _State.POST_RESULT
                turn.wake()
            else:
                turn.finish(_result_outcome(frame, private=self._private_errors))
        elif kind == "agent_end":
            # A wake-up run ended. isTerminal:false is a pause: more follows.
            if state is _State.POST_RESULT and frame.get("isTerminal") is not False:
                turn.wake_up_failure = _run_outcome(frame.get("messages"))
        elif kind == "session_settled":
            # Before the result it can only be an earlier turn's.
            if state is _State.POST_RESULT:
                wake = turn.wake_up_failure
                if self._private_errors and isinstance(wake, OmpTurnError):
                    wake = OmpTurnError("omp background run failed")
                turn.finish(_result_outcome(turn.result, private=self._private_errors) or wake)

    def _on_abort_reply(self, turn: _Turn, frame: dict[str, Any]) -> None:
        record = turn.abort
        if record is None:
            return
        if not frame.get("success", False):
            if self._private_errors:
                logger.warning("omp rejected an abort")
            else:
                logger.warning("omp rejected an abort: %s", frame.get("error"))
        record.acked = True
        record.wake.set()

    async def _answer_extension_ui(self, frame: dict[str, Any]) -> None:
        method = frame.get("method")
        request_id = frame.get("id")
        if method not in _BLOCKING_EXTENSION_UI_METHODS or not request_id:
            return
        try:
            await self._write_payload(
                {"type": "extension_ui_response", "id": request_id, "cancelled": True}
            )
        except Exception as error:
            # While omp exits, frames it wrote are still dispatched: keep reading.
            log = logger.warning if self.is_running else logger.debug
            if self._private_errors:
                log("Could not answer omp's extension UI request")
            else:
                log("Could not answer omp's %s request: %s", method, error)

    async def _read_stderr(self) -> None:
        process = self._process
        assert process is not None and process.stderr is not None
        while True:
            try:
                chunk = await process.stderr.read(8192)
            except Exception as error:  # stderr is only kept for messages
                if not self._private_errors:
                    logger.debug("omp stderr reader stopped: %s", error)
                return
            if not chunk:
                return
            if not self._private_errors:
                self._stderr_tail.append(chunk)

    def _stderr_text(self) -> str:
        if self._private_errors:
            return ""
        return b"".join(self._stderr_tail).decode("utf-8", errors="replace")[-2000:].strip()

    async def _watch_exit(self) -> None:
        """Signal omp's exit once seen, after the frames it wrote first.

        Polls ``returncode`` rather than awaiting ``wait()``, which (like the
        pipe readers) blocks while a detached job holds omp's stdout/stderr.
        """
        process = self._process
        assert process is not None
        while not self._closing:
            if process.returncode is not None:
                if self._stdout_task is not None:
                    await asyncio.wait({self._stdout_task}, timeout=_EXIT_DRAIN)
                if not self._closing and self._failure is None:
                    message = f"omp RPC process exited with code {process.returncode}"
                    if not self._private_errors:
                        stderr = self._stderr_text()
                        if stderr:
                            logger.error("%s; stderr tail: %s", message, stderr)
                    self._signal_failure(_ProcessExitedError(message))
                return
            await asyncio.sleep(_GROUP_POLL_INTERVAL)

    async def _watch_group(self) -> None:
        """Forget omp's process group once omp exited and the group is empty."""
        process = self._process
        assert process is not None
        while _owns_group(process):
            await asyncio.sleep(_GROUP_POLL_INTERVAL)
            _forget_own_group_if_empty(process)

    def _signal_failure(self, error: BaseException) -> None:
        """Record that omp is lost or going (first call wins) and end what waits on it."""
        if self._failure is not None:
            return
        self._failure = error
        ready = self._ready
        if ready is not None and not ready.done():
            ready.set_exception(error)
            # _wait_ready may have stopped waiting (timeout, cancel): mark
            # the exception retrieved so asyncio does not log it.
            ready.exception()
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()
        turn = self._active
        if turn is not None:
            if not turn.done:
                accepted = turn.state in (_State.RUNNING, _State.POST_RESULT)
                turn.finish(self._process_lost(error, accepted=accepted))
            turn.wake()

    # ──── Termination ────

    def _kill_once(self) -> bool:
        """SIGKILL omp's tree (sweeping detached jobs while omp lives), once.

        Never SIGTERM first: omp's graceful exit leaves its background jobs
        running, and they are found only while omp is alive.
        """
        process = self._process
        if process is None or self._killed:
            return False
        if process.returncode is not None and not _owns_group(process):
            return False
        self._killed = True
        _kill_process_tree(process)
        # SIGKILL can't be ignored: the group is done, and its ID may be
        # reused once its members are reaped.
        _forget_own_group(process)
        return True

    def kill_now(self) -> None:
        """SIGKILL omp and its process group immediately (signal-handler safe)."""
        process = self._process
        if process is None:
            self._kill_requested = True  # start() kills it once spawned
            return
        self._killed = True
        _kill_process_tree(process)
        _forget_own_group(process)

    async def _terminate_process(self) -> None:
        process = self._process
        if process is None:
            return
        self._kill_once()
        if process.returncode is None:
            await _wait_reaped(process)

    async def close(self) -> None:
        """Kill omp and stop the protocol tasks.

        The close runs once, as its own task: cancelling a caller (or a
        repeat call) does not cut it short, and every caller waits for it.
        """
        if self._close_task is None:
            self._closing = True
            self._close_task = asyncio.create_task(self._close(asyncio.current_task()))
        await asyncio.shield(self._close_task)

    async def _close(self, caller: asyncio.Task | None) -> None:
        self._signal_failure(OmpRpcError("omp RPC process is closing"))
        if self._process is not None:
            try:
                await self._terminate_process()
            except BaseException:
                self.kill_now()
                raise
        tasks = [self._stdout_task, self._stderr_task, self._exit_task, self._group_task]
        for task in tasks:
            if task is not None and task is not caller and not task.done():
                task.cancel()
        for task in tasks:
            if task is not None and task is not caller:
                with suppress(asyncio.CancelledError):
                    await task

    @staticmethod
    def _process_lost(error: BaseException, *, accepted: bool) -> OmpProcessLostError:
        qualifier = "after" if accepted else "before"
        suffix = (
            " The execution outcome is unknown and the prompt was not replayed." if accepted else ""
        )
        return OmpProcessLostError(
            f"omp process was lost {qualifier} accepting the prompt: {error}.{suffix}",
            accepted=accepted,
        )


class OmpAdapter(RpcPoolAdapter):
    """Expose omp as an A2A agent, with one RPC process and session per conversation.

    The first request of a context starts ``omp --mode rpc`` lazily and opens the
    newest session in the context's own folder in ``session_dir``; later ones reuse
    the process (until a cancel, a timeout or an idle close) and the session, one
    turn at a time. A request without a context gets a new session.
    ``RpcPoolAdapter`` limits how many turns run at once and closes idle processes.
    ``enforce_single_context=False`` lets all contexts share the newest session
    directly in ``session_dir``.

    Things to know before serving it:

    - omp runs tools without asking unless ``approval_mode`` is set. With it
      set, a tool that needs approval is denied: the A2A client is not asked.
    - omp's own settings stay in effect, including ``providers.cacheWarming``
      (default ``idle``), which sends small paid requests between turns to keep
      the provider's prompt cache warm; every open process does. Turn it off in omp's settings, or with
      ``cli_args=["--config", "<overlay.yml>"]``.
    - Messages starting with ``/`` run as omp slash commands, from any A2A
      client, including plugin installs and model switches; they do not go
      through ``approval_mode``. Commands that need omp's terminal (``/new``,
      ``/fork``, ``/resume``) reach the model as normal text (omp 19.8.14).
      ``/move`` and ``/wt`` move the session out of the conversation's folder:
      once its process is closed, the next request starts a new session.
    - Work omp runs after a reply (background jobs, goals) is part of the
      task until omp settles, bounded by ``timeout``; the task fails if the
      last such run fails.
    - ``file_input=True`` accepts inline text files next to a text prompt, with
      any model. They are saved in a private folder in ``working_dir`` for the
      turn, and omp gets their paths, so it needs a tool that reads files.
      ``file_mime_types`` limits the types. Enable only for trusted clients: a
      file can hold instructions.
    - With ``file_output=True`` files from a private
      outbox can be the entire reply. Enable only for trusted clients.
      A local slash command may print nothing and gets no outbox.
    - A failed turn raises ``OmpTurnError``: the client gets a generic error
      and its text (from omp and the provider) goes to the server log. At
      omp's cost cap the client gets the fixed ``OmpCostCapError`` message.
      omp would still carry out the failed request with the next message. If it
      had written no text and run no command for it, the request is taken out of
      the conversation. The next message that is no slash command starts with a
      fixed note that it was taken out, or that it failed.
    - A cancel sends one ``abort``, waits until omp has settled, then kills
      omp (SIGKILL) with every job it still runs, also one that an earlier
      turn left. The next request starts omp again on the newest session. A
      stopped request without an answer is then taken out of the conversation,
      also after a timeout or a crash: omp would carry it out. The next message
      that is no slash command starts with a fixed note about it. The kill comes without waiting longer after
      ``cancel_grace_timeout``, if the abort cannot be written, or on a second
      cancellation. A turn timeout does the same, but the abort gets at most 2
      seconds; close kills omp without an abort.
      Processes omp's daemon supervises are not killed; jobs are orphaned if
      omp exits on its own.
    - ``cli_args`` come before the adapter's own flags and must not repeat
      them (``--mode``, ``--session-dir``, ``--model``, ``--approval-mode``,
      session flags) or contain ``--``. Give ``model`` as ``provider/id``
      rather than ``--provider``: a resumed session's saved model wins over
      it. Do not share ``session_dir`` between working directories.
    """

    def __init__(
        self,
        working_dir: str,
        *,
        omp_command: Sequence[str] | None = None,
        cli_args: Sequence[str] | None = None,
        session_dir: str | None = None,
        model: str | None = None,
        approval_mode: str | None = None,
        timeout: float = 600,
        startup_timeout: float = 30,
        cancel_grace_timeout: float = 10,
        env_vars: dict[str, str] | None = None,
        enforce_single_context: bool = True,
        name: str = "",
        description: str = "",
        skills: list[dict] | None = None,
        provider: dict | None = None,
        documentation_url: str | None = None,
        icon_url: str | None = None,
        image_input: bool = False,
        image_mime_types: Sequence[str] | None = None,
        file_input: bool = False,
        file_mime_types: Sequence[str] | None = None,
        file_output: bool = False,
        _rpc_factory: Callable[[], OmpRpcProcess] | None = None,
    ) -> None:
        if isinstance(omp_command, str):
            raise TypeError("omp_command must be a sequence of arguments, not a string")
        if isinstance(cli_args, str):
            raise TypeError("cli_args must be a sequence of arguments, not a string")
        if "--" in (cli_args or []):
            # The adapter's own flags follow cli_args: omp would read them as prompt text.
            raise ValueError("cli_args must not contain '--'")
        super().__init__(working_dir, file_input, file_mime_types, file_output)
        self._image_policy = ImageInputPolicy(image_input, image_mime_types)
        if image_input:
            _validate_omp_image_args(cli_args or ())

        self.omp_command = list(omp_command or ["omp"])
        self.cli_args = list(cli_args or [])
        self.session_dir = session_dir or os.path.join(
            default_state_dir("omp", working_dir), "sessions"
        )
        self.model = model
        self.approval_mode = approval_mode
        self.timeout = timeout
        self.startup_timeout = startup_timeout
        self.cancel_grace_timeout = cancel_grace_timeout
        self.env_vars = dict(env_vars) if env_vars else {}
        self.enforce_single_context = enforce_single_context

        self._name = name
        self._description = description
        self._skills = skills or []
        self._provider = provider
        self._documentation_url = documentation_url
        self._icon_url = icon_url

        self._rpc_factory = _rpc_factory

    def get_metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name=self._name or "omp",
            description=self._description or "omp (oh-my-pi) coding agent",
            streaming=True,
            input_modes=["text", *self._image_policy.mime_types, *self._file_types],
            output_modes=["text", *OUTPUT_TYPES] if self.file_output else ["text"],
            skills=self._skills,
            provider=self._provider,
            documentation_url=self._documentation_url,
            icon_url=self._icon_url,
        )

    def _conversation_name(self, context_id: str | None) -> str:
        """A folder in ``session_dir``, or "" for ``session_dir`` itself."""
        return digest_name(context_id) if self.enforce_single_context else ""

    def _new_conversation(self, name: str) -> _OmpConversation:
        return _OmpConversation(self, name)

    def _create_rpc(self, name: str) -> OmpRpcProcess:
        if self._rpc_factory is not None:
            return self._rpc_factory()
        return OmpRpcProcess(
            command=self.omp_command,
            cli_args=self.cli_args,
            working_dir=self.working_dir,
            session_dir=os.path.join(self.session_dir, name) if name else self.session_dir,
            env_vars=self.env_vars,
            model=self.model,
            approval_mode=self.approval_mode,
            timeout=self.timeout,
            startup_timeout=self.startup_timeout,
            cancel_grace_timeout=self.cancel_grace_timeout,
            image_mode=self._image_policy.enabled,
            file_mode=self.file_output or bool(self._file_types),
        )


class _OmpConversation:
    """One A2A conversation: its omp process, its turns and its unanswered-request note.

    Turns are serialized: a process runs one at a time. ``OmpAdapter`` says which
    session this is, when a turn may run and when an idle process is closed.
    """

    def __init__(self, adapter: OmpAdapter, name: str) -> None:
        self._adapter = adapter
        self._name = name
        self.turns = 0  # messages that run or wait here; counted by the adapter
        self._rpc: OmpRpcProcess | None = None
        self._startup_lock = asyncio.Lock()
        self._turn_gate = RpcTurnGate(lambda: adapter._place(self))
        self._active_task_id: str | None = None
        self._checking_task_id: str | None = None
        self._checking_request: asyncio.Task | None = None
        self._pending_note = ""  # tells the next message of an unanswered request

    async def stream(
        self,
        user_input: str,
        context_id: str | None,
        context: Any,
        output: RpcFileTurn | None = None,
    ) -> AsyncIterator[str]:
        task_id = (
            output.task_id if output else context.task_id if context else (context_id or "_direct")
        )

        self._raise_if_cancelled(task_id)
        async with self._adapter._turn_input(
            self._turn_gate, task_id, context, user_input, output
        ) as (user_input, image_blocks, deadline):
            self._raise_if_cancelled(task_id)
            if image_blocks:
                self._checking_task_id = task_id

                async def check() -> OmpRpcProcess:
                    rpc = await self._ensure_started_within(deadline)
                    # A cancel during startup marked the task but found no turn.
                    self._raise_if_cancelled(task_id)
                    state = await self._image_state(rpc, deadline)
                    self._raise_if_cancelled(task_id)
                    if not model_supports_images(state):
                        raise UserFacingError("The active model does not support image input.")
                    self._raise_if_cancelled(task_id)
                    return rpc

                request = asyncio.create_task(check())
                self._checking_request = request
                try:
                    rpc = await request
                except asyncio.CancelledError:
                    if task_id in self._adapter._cancelled_tasks:
                        self._adapter._cancelled_tasks.discard(task_id)
                        raise CancelledByAdapterError(f"Task {task_id} was cancelled") from None
                    if self._adapter._closed:
                        raise RuntimeError("OmpAdapter is closed") from None
                    raise
                finally:
                    self._checking_request = None
                    self._checking_task_id = None
            else:
                rpc = await self._ensure_started()
            # A cancel during startup marked the task but found no turn.
            self._raise_if_cancelled(task_id)
            if self._adapter._closed:
                raise RuntimeError("OmpAdapter is closed")
            self._active_task_id = task_id

            def can_send() -> None:
                if task_id in self._adapter._cancelled_tasks:
                    raise CancelledByAdapterError(f"Task {task_id} was cancelled")

            # A slash command must stay first in its message: the note waits.
            noted = not starts_with_slash_command(user_input)
            if noted:
                user_input = self._pending_note + user_input
            inner = (
                rpc.prompt(
                    user_input,
                    images=image_blocks,
                    deadline=deadline,
                    can_send=can_send,
                )
                if image_blocks or output is not None
                else rpc.prompt(user_input)
            )
            lost = finished = False
            try:
                try:
                    async for chunk in inner:
                        yield chunk
                    if output is not None and not await output.collect():
                        raise OmpTurnError("omp returned no output")
                    finished = True
                    if noted:
                        self._pending_note = ""
                except (OmpCommandTimeoutError, OmpTurnTimeoutError):
                    if image_blocks:
                        raise AgentTimeoutError(
                            f"Command timed out after {self._adapter.timeout} seconds"
                        ) from None
                    raise
                except (CancelledByAdapterError, UserFacingError):
                    raise
                except OmpTurnAbortedError as error:
                    if task_id in self._adapter._cancelled_tasks:
                        raise CancelledByAdapterError(f"Task {task_id} was cancelled") from error
                    raise
                except OmpProcessLostError as error:
                    lost = True
                    if task_id in self._adapter._cancelled_tasks:
                        raise CancelledByAdapterError(f"Task {task_id} was cancelled") from error
                    if image_blocks:
                        raise RuntimeError("omp image request failed") from None
                    raise
                except OmpRpcError:
                    if image_blocks:
                        raise RuntimeError("omp image request failed") from None
                    raise
                finally:
                    # Before the lock is released: the turn and its abort end
                    # first. _active_task_id stays set so a cancel() meanwhile
                    # joins that abort.
                    await inner.aclose()
            finally:
                self._active_task_id = None
                self._adapter._cancelled_tasks.discard(task_id)
                ended = lost or not rpc.is_running
                # Its request is unanswered in the session. A slash command leaves a
                # waiting note as it is.
                if not finished and (ended or rpc.run_started):
                    if noted or not self._pending_note:
                        self._pending_note = _STOPPED_NOTE if ended else _FAILED_NOTE
                    if not ended:
                        # The gate is still held: the next message waits for it.
                        await self._forget_failed_request(rpc)
                if ended:
                    # Kills what omp left in its process group.
                    await self._close_rpc(rpc)

    async def _forget_failed_request(self, rpc: OmpRpcProcess) -> None:
        """Have omp take out the request of the turn that just failed, unless it was worked on.

        If that is cut short, omp may still be moving the session. It is closed
        then, and the next start takes the request out.
        """
        deadline = asyncio.get_running_loop().time() + _REMOVAL_TIMEOUT
        try:
            if await rpc.remove_unanswered_requests(deadline, partial_counts=True):
                self._pending_note = _REMOVED_NOTE
        except OmpRpcError as error:  # the client gets the failure of the turn, not this
            logger.warning("Closing omp: it did not take out a failed request: %s", error)
            await self._close_rpc(rpc)
        except asyncio.CancelledError:
            await self._close_rpc(rpc)
            raise

    async def cancel(self, task_id: str) -> None:
        if self._turn_gate.cancel(task_id):
            return
        self._adapter._cancelled_tasks.add(task_id)
        if task_id == self._checking_task_id and self._checking_request is not None:
            await _cancel_and_wait(self._checking_request)
            return

        if task_id == self._active_task_id and self._rpc is not None:
            await self._rpc.abort()

    def kill_now(self) -> None:
        """SIGKILL the omp process group, synchronously, a starting or closing one too."""
        if self._rpc is not None:
            self._rpc.kill_now()

    async def close(self) -> None:
        if self._checking_request is not None:
            await _cancel_and_wait(self._checking_request)
        await self._turn_gate.close()
        if self._startup_lock.locked() and self._rpc is not None:
            # Ends the startup now instead of waiting for it.
            await self._rpc.close()
        async with self._startup_lock:
            if self._rpc is not None:
                await self._close_rpc(self._rpc)

    async def _ensure_started(self) -> OmpRpcProcess:
        async with self._startup_lock:
            if self._adapter._closed:
                raise RuntimeError("OmpAdapter is closed")
            if self._rpc is not None:
                if self._rpc.is_running:
                    return self._rpc
                await self._close_rpc(self._rpc)
                if self._adapter._closed:  # close() came meanwhile
                    raise RuntimeError("OmpAdapter is closed")

            rpc = self._rpc = self._adapter._create_rpc(self._name)
            try:
                await rpc.start()
            except BaseException:  # a cancel during startup must not orphan omp
                await self._close_rpc(rpc)
                raise
            if self._adapter._closed:  # close() came as the start finished
                await self._close_rpc(rpc)
                raise RuntimeError("OmpAdapter is closed")
            if rpc.removed_request:
                self._pending_note = _REMOVED_NOTE
            return rpc

    async def _close_rpc(self, rpc: OmpRpcProcess) -> None:
        """Close *rpc* and forget it. A cancelled caller leaves ``_rpc`` set.

        ``_rpc`` is set from before the start until the close has returned, so the
        next start joins a close that is still under way (two processes would write
        one session) and kill_now() reaches it.
        """
        try:
            # Shielded: cancelling this request must not abandon the close.
            await asyncio.shield(rpc.close())
        except Exception:
            self._forget_rpc(rpc)
            raise
        self._forget_rpc(rpc)

    def _forget_rpc(self, rpc: OmpRpcProcess) -> None:
        if self._rpc is rpc:
            self._rpc = None

    async def _ensure_started_within(self, deadline: float | None) -> OmpRpcProcess:
        if deadline is None:
            return await self._ensure_started()
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise AgentTimeoutError(f"Command timed out after {self._adapter.timeout} seconds")
        try:
            async with asyncio.timeout(remaining):
                return await self._ensure_started()
        except TimeoutError:
            raise AgentTimeoutError(
                f"Command timed out after {self._adapter.timeout} seconds"
            ) from None

    async def _image_state(self, rpc: OmpRpcProcess, deadline: float | None) -> dict[str, Any]:
        if deadline is None:
            timeout = None
        else:
            timeout = deadline - asyncio.get_running_loop().time()
            if timeout <= 0:
                raise AgentTimeoutError(f"Command timed out after {self._adapter.timeout} seconds")
        try:
            return await rpc.request({"type": "get_state"}, timeout=timeout)
        except OmpCommandTimeoutError:
            await self._close_rpc(rpc)
            raise AgentTimeoutError(
                f"Command timed out after {self._adapter.timeout} seconds"
            ) from None
        except (OmpRpcError, OSError):
            if self._adapter._closed:
                raise RuntimeError("OmpAdapter is closed") from None
            raise UserFacingError("omp could not verify image input support.") from None

    def _raise_if_cancelled(self, task_id: str) -> None:
        if task_id in self._adapter._cancelled_tasks:
            self._adapter._cancelled_tasks.discard(task_id)
            raise CancelledByAdapterError(f"Task {task_id} was cancelled before execution started")
