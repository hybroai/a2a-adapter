"""
New v0.2 adapter interface for A2A Protocol integration.

This module defines the simplified BaseA2AAdapter abstract class and
AdapterMetadata dataclass. Framework-specific adapters implement only
invoke() to become A2A-compatible.

Design philosophy:
    The adapter answers ONE question: "Given text, return text or multimodal content."
    Everything else (task management, SSE streaming, push notifications,
    resubscription, state persistence) is handled by the A2A SDK via
    the AdapterAgentExecutor bridge layer.
"""

import asyncio
import atexit
import contextlib
import hashlib
import json
import logging
import os
import signal
import subprocess
import tempfile
import weakref
from abc import ABC, abstractmethod
from asyncio.subprocess import DEVNULL, PIPE, Process, create_subprocess_exec
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, TypeVar

from a2a.types import Part

from .exceptions import AgentTimeoutError, CancelledByAdapterError

logger = logging.getLogger(__name__)

# Why Pi with a fixed session_id refuses a second A2A context.
_ONE_CONVERSATION = (
    "This agent serves one conversation at a time and is already in use by another one. "
    "To continue that conversation, send its contextId; for a second one, use another server."
)
# Put before the next message to Pi or omp after a cancel, a timeout or a crash:
# the stopped request is unanswered in the session they reopen, and without
# this they answer it again. omp takes such a request out where it can (_REMOVED_NOTE).
_STOPPED_NOTE = (
    "[Note from the server: the previous request in this conversation was stopped before it "
    "was finished, and it is withdrawn. Do not carry it out, continue it or repeat it, unless "
    "the message below asks for that. Answer the message below.]\n\n"
)
# The same for a request that failed while the agent went on running, for example because
# its model could not be reached: nobody withdrew it, and the client may ask to try again.
# omp takes the request out if it had not started on it (_REMOVED_NOTE).
_FAILED_NOTE = (
    "[Note from the server: the previous request in this conversation failed before it was "
    "finished. Do not carry it out, continue it or repeat it, unless the message below asks for "
    "that. Answer the message below.]\n\n"
)

# ──── Process-tree management ────
#
# CLI agents (claude, codex, pi, ...) start their own children: shells, MCP
# servers, tool processes. Signalling only the direct child leaves those
# running and holding its stdout/stderr pipes. On POSIX each CLI therefore
# starts in a new session, so it leads its own process group and the whole
# tree can be signalled at once with ``os.killpg``. A tool command that runs in
# yet another session escapes the group: adapters whose CLI starts them that
# way also search for its descendants. Windows keeps the single-process kill.

# Server secrets that must not reach the agent or the tools it runs. Removed
# from a CLI's environment unless the adapter's own env_vars set them.
_SERVER_SECRET_ENV = ("A2A_AUTH_TOKEN",)


def _child_env(env_vars: dict[str, str]) -> dict[str, str]:
    """Environment for a CLI child: os.environ minus server secrets, plus ``env_vars``."""
    env = os.environ.copy()
    for name in _SERVER_SECRET_ENV:
        env.pop(name, None)
    env.update(env_vars)
    return env


_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)
_POST_KILL_WAIT = 5.0  # seconds to wait for a killed process to be reaped
_MIN_TAIL_WAIT = 0.1  # seconds a streaming run gets to exit after its output ends

# Processes this module spawned as process-group leaders. Only these are ever
# passed to ``os.killpg``; anything else (mocks with fake PIDs, processes
# spawned elsewhere) gets the single-process path.
_OWN_GROUPS: "weakref.WeakSet[Process]" = weakref.WeakSet()
# Owned groups whose leader's descendants are killed too when the group is,
# even those that left it (started in a session of their own). Opt-in per
# adapter: see BaseA2AAdapter._kill_detached_descendants.
_SWEEP_DESCENDANTS: "weakref.WeakSet[Process]" = weakref.WeakSet()
# Seconds to wait for `ps` when listing descendants. It runs on the event
# loop (and in the Ctrl+C handler) while the CLI's group is stopped; it
# normally takes a few milliseconds.
_PS_TIMEOUT = 1.0
_ps_failure_logged = False
_atexit_registered = False


def _register_own_group(proc: Process) -> None:
    """Record ``proc`` as a process-group leader we may ``killpg``.

    Only a real ``asyncio.subprocess.Process`` that leads its own group
    (``pgid == pid``) is recorded, or one that has already exited and left
    members in its group. While any member lives, neither the group ID nor
    the PID can be reused.
    """
    global _atexit_registered
    if os.name != "posix" or not isinstance(proc, Process):
        return
    try:
        # Reaped and yet found: another process has the PID, so our group is gone.
        if os.getpgid(proc.pid) != proc.pid or proc.returncode is not None:
            return
    except PermissionError:
        return
    except ProcessLookupError:  # exited (on macOS also when not yet reaped)
        try:
            os.killpg(proc.pid, 0)
        except OSError:  # empty, or the ID is someone else's
            return
    _OWN_GROUPS.add(proc)
    if not _atexit_registered:
        atexit.register(_kill_own_groups_at_exit)
        _atexit_registered = True


def _forget_own_group(proc: Process) -> None:
    """Stop treating ``proc``'s group as ours (its run is over and reaped)."""
    _OWN_GROUPS.discard(proc)
    _SWEEP_DESCENDANTS.discard(proc)


def _owns_group(proc: Process) -> bool:
    return proc in _OWN_GROUPS


def _forget_own_group_if_empty(proc: Process) -> None:
    """Forget ``proc``'s group once its reaped leader left no member behind.

    A child that moved its stdio off the CLI's pipes keeps the group alive
    after ``wait()`` returns; the group stays ours (and killable by cancel,
    close and the exit hook) until it is empty. While any member lives, the
    group ID cannot be reused.
    """
    if not _owns_group(proc) or proc.returncode is None:
        return
    try:
        os.killpg(proc.pid, 0)
    except (ProcessLookupError, PermissionError):  # empty, or the ID is someone else's
        _forget_own_group(proc)
    except OSError:
        pass


async def _spawn_cli(factory, *args, sweep_descendants: bool = False, **kwargs) -> Process:
    """Spawn a CLI with ``factory`` (a ``create_subprocess_exec``) in its own group.

    Callers pass their module's own ``create_subprocess_exec`` so tests that
    patch that name keep working. With ``sweep_descendants``, killing the
    group also kills the CLI's descendants that left it.
    """
    if os.name == "posix":
        kwargs["start_new_session"] = True
    proc = await factory(*args, **kwargs)
    _register_own_group(proc)
    if sweep_descendants and _owns_group(proc):
        _SWEEP_DESCENDANTS.add(proc)
    return proc


_T = TypeVar("_T")


async def _finish_cleanup(task: asyncio.Future[_T]) -> _T:
    """Join cleanup inside a cancellation handler, even on repeated cancel()."""
    while not task.done():
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    return task.result()


async def _cancel_and_wait(task: asyncio.Task) -> None:
    """Cancel once; a concurrent cancellation may already be reaping resources."""
    if not task.done() and not task.cancelling():
        task.cancel()
    await asyncio.wait({task})


async def _spawn_owned(*args, _spawner: Callable = _spawn_cli, **kwargs) -> Process:
    """A cancelled owner must still reap a child returned late by the OS."""
    pending = asyncio.create_task(_spawner(*args, **kwargs))
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        if not pending.cancelled():
            try:
                proc = await _finish_cleanup(pending)
            except OSError:
                pass
            else:
                try:
                    _kill_process_tree(proc)
                    await _finish_cleanup(asyncio.create_task(_wait_reaped(proc)))
                finally:
                    _forget_own_group(proc)
        raise


_ProcessTable = dict[int, list[tuple[int, int]]]  # ppid -> [(pid, pgid)]


def _log_ps_failure(detail: object) -> None:
    global _ps_failure_logged
    if _ps_failure_logged:
        logger.debug("Could not list processes: %s", detail)
        return
    _ps_failure_logged = True
    logger.warning(
        "Could not list processes with `ps` (%s); tool processes an agent started in "
        "sessions of their own will not be killed with it",
        detail,
    )


def _process_table() -> _ProcessTable:
    """Every process's ``(pid, pgid)`` by parent PID, via ``ps``.

    Empty when ``ps`` is missing or fails (logged once as a warning): the
    caller still kills the group.
    """
    try:
        result = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid=,pgid="],
            capture_output=True,
            text=True,
            timeout=_PS_TIMEOUT,
            check=False,
            # Out of the terminal's foreground group: a second Ctrl+C must not kill it.
            start_new_session=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        _log_ps_failure(error)
        return {}
    children: _ProcessTable = {}
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) != 3 or not all(f.isdigit() for f in fields):
            continue
        pid, ppid, pgid = (int(f) for f in fields)
        children.setdefault(ppid, []).append((pid, pgid))
    if result.returncode != 0 or not children:
        _log_ps_failure(f"exit status {result.returncode}, {len(children)} processes listed")
    return children


def _descendants(root: int, table: _ProcessTable | None = None) -> list[tuple[int, int]]:
    """``(pid, pgid)`` of every live descendant of ``root``.

    ``table`` is a snapshot from :func:`_process_table`; one is taken if not given.
    """
    children = _process_table() if table is None else table
    found: list[tuple[int, int]] = []
    seen = {root}
    pending = [root]
    while pending:
        for child in children.get(pending.pop(), []):
            if child[0] in seen:
                continue
            seen.add(child[0])
            found.append(child)
            pending.append(child[0])
    return found


def _identities(processes: Iterable[tuple[int, int]]) -> set[str]:
    """``"pid pgid start-time"`` of each ``(pid, pgid)`` that runs in that group now.

    The start time tells a process from a later one with the same PID.
    Empty when ``ps`` is missing or fails (logged like :func:`_process_table`).
    """
    groups = {str(pid): str(pgid) for pid, pgid in processes}
    if not groups:
        return set()
    try:
        result = subprocess.run(
            ["ps", "-o", "pid=,pgid=,lstart=", "-p", ",".join(groups)],
            capture_output=True,
            text=True,
            timeout=_PS_TIMEOUT,
            check=False,
            start_new_session=True,  # as in _process_table
        )
    except (OSError, subprocess.SubprocessError) as error:
        _log_ps_failure(error)
        return set()
    # Not the exit status: it is 1 when none of the processes exists any more.
    if result.stderr.strip():
        _log_ps_failure(result.stderr.strip())
    lines = [line.split() for line in result.stdout.splitlines()]
    return {" ".join(f) for f in lines if len(f) > 2 and groups.get(f[0]) == f[1]}


def _signal_detached(pid: int, pgid: int, sig: int) -> None:
    """Signal the whole group if ``pid`` leads it, else ``pid`` alone."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if pgid == pid:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)


def _kill_survivors(before: set[str]) -> None:
    """SIGKILL what still runs of ``before``, a result of :func:`_identities`.

    With their descendants, which they may have started since. For a CLI that
    gets to stop its own tools first: once it has exited, they can't be found
    by their parent any more. The risk that :func:`_kill_detached_descendants`
    accepts remains: a PID reused in the few milliseconds between two ``ps``
    runs or between ``ps`` and the kill.
    """

    def pairs(entries: set[str]) -> set[tuple[int, int]]:
        return {(int(pid), int(pgid)) for pid, pgid, *_ in map(str.split, entries)}

    left = pairs(before & _identities(pairs(before)))
    if left:
        table = _process_table()
        for pid, _ in list(left):
            left.update(_descendants(pid, table))
    for pid, pgid in left:
        _signal_detached(pid, pgid, _SIGKILL)


def _sweeps(proc: Process, sig: int) -> bool:
    return sig == _SIGKILL and proc in _SWEEP_DESCENDANTS and proc.returncode is None


def _stop_group(proc: Process) -> None:
    """SIGSTOP ``proc``'s group so the CLI can't start anything new meanwhile."""
    if _owns_group(proc):
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGSTOP)


def _kill_detached_descendants(proc: Process, sig: int, table: _ProcessTable | None = None) -> None:
    """Signal ``proc``'s descendants that are outside its process group.

    A descendant leading its own group (a CLI tool started with setsid) has
    its whole group signalled; any other is signalled alone. Members of the
    CLI's own group are left to the group kill that follows. Run it while
    the CLI's group is stopped: the CLI can then neither start new processes
    nor reap its children, so their PIDs can't be reused before the kill.
    A detached tool is not stopped, so a PID deeper down could in principle
    be reaped and reused in the few milliseconds between ``ps`` and the
    kill; that risk is accepted.
    """
    for pid, pgid in _descendants(proc.pid, table):
        if pgid != proc.pid:
            _signal_detached(pid, pgid, sig)


def _kill_process_tree(
    proc: Process, sig: int = _SIGKILL, *, table: _ProcessTable | None = None
) -> None:
    """Signal ``proc`` and, on POSIX, every process in its group.

    The group is signalled even when the leader already exited, because its
    children can outlive it. Call this only on abnormal paths (cancel,
    timeout, error, close, shutdown), never after a clean exit, and forget the
    process once it is reaped: a group ID can be reused once all its members
    are gone. Safe to call from a Python signal handler. For a process
    spawned with ``sweep_descendants``, the first SIGKILL while the leader
    lives also stops the group and kills its descendants in other groups,
    which runs ``ps`` unless ``table`` (from :func:`_process_table`, taken
    after the group was stopped) is given; once the leader has exited they
    are orphans and can no longer be found.
    """
    sweep = _sweeps(proc, sig)
    try:
        if sweep:
            _stop_group(proc)
            if table is None:
                table = _process_table()
            # Unless a Ctrl+C during `ps` already swept it (and killed the CLI,
            # so this snapshot's PIDs could since have been reused).
            if proc in _SWEEP_DESCENDANTS:
                _kill_detached_descendants(proc, sig, table)
    finally:
        _signal_group(proc, sig)
        # Only now, so a Ctrl+C that interrupts this sweep sweeps again
        # rather than killing the group and orphaning its detached tools.
        if sweep:
            _SWEEP_DESCENDANTS.discard(proc)  # once per process: later kills skip `ps`


def _kill_process_trees(procs: list[Process], sig: int = _SIGKILL) -> None:
    """:func:`_kill_process_tree` for several processes, with one ``ps`` run.

    Every sweeping group is stopped before the snapshot is taken, and
    killed even if something interrupts this, so none is left stopped.
    """
    sweeping = [proc for proc in procs if _sweeps(proc, sig)]
    killed: list[Process] = []
    try:
        table: _ProcessTable | None = None
        if sweeping:
            for proc in sweeping:
                _stop_group(proc)
            table = _process_table()
        for proc in procs:
            try:
                _kill_process_tree(proc, sig, table=table)
            except Exception:  # never let one failure stop the others
                logger.debug("Could not kill subprocess %s", getattr(proc, "pid", "?"))
            killed.append(proc)
    finally:
        for proc in sweeping:
            if proc not in killed:
                with contextlib.suppress(Exception):
                    _signal_group(proc, sig)


def _signal_group(proc: Process, sig: int) -> None:
    if _owns_group(proc):
        try:
            os.killpg(proc.pid, sig)
            return
        except ProcessLookupError:
            return  # the whole group is already gone
        except PermissionError as error:
            logger.debug("killpg(%s) failed (%s); signalling the process only", proc.pid, error)
    if proc.returncode is not None:
        return
    try:
        if sig == _SIGKILL:
            proc.kill()
        elif sig == signal.SIGTERM:
            proc.terminate()
        else:
            proc.send_signal(sig)
    except ProcessLookupError:
        pass


async def _wait_reaped(proc: Process, timeout: float = _POST_KILL_WAIT) -> None:
    """Wait for a killed process, bounded.

    ``Process.wait()`` returns only once the process exited and all its pipes
    closed, so a process outside the group that still holds a pipe would
    block it forever. The leader is dead either way.
    """
    try:
        # Not wait_for(): see _run_subprocess_streaming.
        async with asyncio.timeout(timeout):
            await proc.wait()
    except asyncio.TimeoutError:
        logger.warning(
            "Process %s was killed but its pipes are still open after %ss; moving on",
            getattr(proc, "pid", "?"),
            timeout,
        )


def _kill_own_groups_at_exit() -> None:
    """Last resort at interpreter exit: SIGKILL every group still registered.

    Including groups whose leader already exited, as cancel() and close() do:
    their other members may still run.
    """
    procs = list(_OWN_GROUPS)
    sweeping = [proc for proc in procs if _sweeps(proc, _SIGKILL)]
    try:
        for proc in sweeping:
            _stop_group(proc)
        table = _process_table() if sweeping else None
        for proc in sweeping:
            with contextlib.suppress(Exception):
                _kill_detached_descendants(proc, _SIGKILL, table)
    finally:  # even if a second Ctrl+C interrupts `ps`: leave no group stopped
        for proc in procs:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, _SIGKILL)


def default_state_dir(agent: str, working_dir: str) -> str:
    """Per-user state directory for one agent working in one project.

    Returns ``$XDG_STATE_HOME/a2a-adapter/<agent>/<hash>`` (falling back to
    ``~/.local/state`` when ``XDG_STATE_HOME`` is unset or not absolute),
    where ``<hash>`` is a short digest of the resolved working directory.
    Keeps adapter state out of the agent's project while giving each
    project its own store.
    """
    state_home = os.environ.get("XDG_STATE_HOME", "")
    if not os.path.isabs(state_home):
        state_home = os.path.join(os.path.expanduser("~"), ".local", "state")
    resolved = os.path.realpath(working_dir or ".")
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    return os.path.join(state_home, "a2a-adapter", agent, digest)


@dataclass
class AdapterMetadata:
    """Self-describing metadata for automatic AgentCard generation.

    Instead of forcing users to manually construct AgentCard objects,
    adapters declare their capabilities here. The server layer reads
    this to auto-generate a well-known agent card.

    Attributes:
        name: Human-readable adapter name (defaults to class name).
        description: What this agent does.
        version: Semantic version string.
        skills: List of skill dicts (each with 'id', 'name', 'description').
        input_modes: Supported input MIME types (default: ["text"]).
        output_modes: Supported output MIME types (default: ["text"]).
        streaming: Whether the adapter supports streaming responses.
        provider: Optional dict with 'organization' and 'url' keys.
        documentation_url: Optional URL to the agent's documentation.
        icon_url: Optional URL to an icon for the agent.
        extensions: A2A extensions the agent supports, as dicts with 'uri'
            (required), 'description', 'required' (default False) and
            'params' (a JSON object defined by the extension). They are
            published under ``capabilities.extensions`` on the card.
        signatures: Detached JWS signatures (RFC 7515) for the agent card, as
            dicts with 'protected' and 'signature' (required base64url strings)
            and an optional 'header' dict (unprotected JWS header parameters).
            They are published under ``signatures`` on the card.
    """

    name: str = ""
    description: str = ""
    version: str = "1.0.0"
    skills: list[dict] = field(default_factory=list)
    input_modes: list[str] = field(default_factory=lambda: ["text"])
    output_modes: list[str] = field(default_factory=lambda: ["text"])
    streaming: bool = False
    provider: dict | None = None
    documentation_url: str | None = None
    icon_url: str | None = None
    extensions: list[dict] = field(default_factory=list)
    signatures: list[dict] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class InputRequired:
    """The agent paused and waits for the user's reply.

    Return it from ``invoke()``, or yield it as the last item of
    ``stream()``, and the task ends in ``INPUT_REQUIRED`` instead of
    ``COMPLETED``, with ``message`` as its status message. Output streamed
    before it stays in the task's artifact. The client answers by sending
    its next message to the same task; that message reaches ``invoke()``
    or ``stream()`` like any other, with ``context.current_task`` set (a
    copy of the task as it was when the reply arrived: still input-required).
    ``stream()`` is not read past this item.

    ``metadata`` (JSON-serializable) goes on the status message, so it is
    stored with the task and sent to the client. On the reply, read it back
    from ``context.current_task.status.message.metadata``, e.g. to tell
    which pause the reply answers.
    """

    message: str | Part | list[Part] = ""
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Output of _build_command() — carries resume metadata for stale retry.

    ``stdin`` is written to the subprocess's standard input (then closed) when
    set. Use it for the user message instead of an argv element: Linux limits a
    single argument to 128 KiB (``MAX_ARG_STRLEN``), so large prompts passed on
    the command line fail with ``OSError: [Errno 7] Argument list too long``.
    """

    args: list[str]
    used_resume: bool
    stdin: str | None = None


class _WatchedStdout:
    """A CLI's stdout for ``communicate()``: shows each full line while it is read.

    Only until ``see_line`` returns True: it has what it looks for.
    """

    def __init__(self, stdout: asyncio.StreamReader, see_line: Callable[[str], bool]) -> None:
        self._stdout = stdout
        self._see_line = see_line

    async def read(self) -> bytes:
        chunks: list[bytes] = []
        line: list[bytes] = []  # the pieces of the line that is not complete yet
        done = False
        while chunk := await self._stdout.read(65536):
            chunks.append(chunk)
            if done:
                continue
            *ends, rest = chunk.split(b"\n")
            for end in ends:
                done = self._see_line(b"".join([*line, end]).decode("utf-8", errors="replace"))
                if done:
                    break
                line = []
            line.append(rest)
        return b"".join(chunks)


class AgentMessages(str):
    """An agent's messages as one text, a blank line between them.

    The executor sends the last one as the result and the others as progress.
    A stream marks the start of a new message with ``AgentMessages("", text)``.
    ``files`` are sent after the last message; only ``invoke()`` can return them.
    """

    messages: tuple[str, ...]
    files: tuple[Part, ...]

    def __new__(cls, *messages: str, files: Iterable[Part] = ()) -> "AgentMessages":
        self = super().__new__(cls, "\n\n".join(messages))
        self.messages = messages
        self.files = tuple(files)
        return self


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Output of _parse_invoke_output() — response text + optional session ID.

    ``parts`` carries a multimodal response (text and file parts in order).
    When it is set, ``_run_subprocess`` returns it as ``list[Part]`` and
    ignores ``text``; otherwise it returns ``text``.
    """

    text: str
    session_id: str | None = None
    parts: tuple[Part, ...] = ()


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """Output of _handle_stream_line() — one parsed stdout line."""

    text: str | None = None
    session_id: str | None = None
    error: str | None = None
    # ``text`` starts a new message: the text before it was progress, and only
    # the last message is the task's result (see AgentMessages).
    new_message: bool = False


class _MessageTexts:
    """Marks where the messages of an agent that streams words begin."""

    def __init__(self) -> None:
        self._said = False
        self._held: str | None = None  # a new message's text while it is blank

    def start(self) -> None:
        """The agent begins a message."""
        if self._said:
            self._held = ""

    def add(self, text: str) -> str:
        """The text to pass on for ``text``; "" while the new message is blank."""
        if self._held is None:
            self._said = True
            return text
        self._held += text
        if not self._held.strip():
            return ""
        text, self._held = self._held.lstrip("\r\n"), None
        return AgentMessages("", text)


class _AdapterClosedError(RuntimeError):
    """The adapter was stopped (close, Ctrl+C) before this turn ended. Quotes nothing private."""


class BaseA2AAdapter(ABC):
    """The only interface framework developers need to implement.

    Design philosophy:
        - invoke() is the single required method — answers "given text, return text or multimodal"
        - stream() is optional — for frameworks that support token-by-token output
        - cancel() is optional — for frameworks where execution can be interrupted
        - close() is optional — for resource cleanup (HTTP clients, subprocesses)
        - get_metadata() is optional — for automatic AgentCard generation

    Everything else (task management, SSE streaming, push notifications,
    resubscription, state persistence) is handled by the A2A SDK via
    the AdapterAgentExecutor bridge layer.

    Three levels of control:
        Level 1: invoke(input) -> str | list[Part]     (90% of use cases)
        Level 2: stream(input) -> AsyncIterator        (streaming frameworks)
        Level 3: Implement AgentExecutor directly      (full SDK access)
    """

    # Saved CLI sessions kept per adapter; the oldest are evicted first.
    _MAX_SESSIONS = 10_000

    # Also kill the CLI's descendants that left its process group (tools it
    # starts in a session of their own) on cancel, timeout, close and
    # shutdown. Lists processes with `ps` on each such kill. POSIX only. A
    # process whose parent already exited is not found.
    _kill_detached_descendants = False

    # Seconds a CLI gets to exit on SIGTERM before its process tree is killed,
    # on cancel, timeout, close and shutdown. For a CLI whose work runs in
    # another process that only the CLI can stop. 0: killed at once. For
    # _run_subprocess(): _run_subprocess_streaming() does not fully support it
    # (its own timeout or interruption kills at once). Keep it below the
    # executor's _CANCEL_SETTLE_TIMEOUT. On Windows, SIGTERM is a kill.
    _stop_grace = 0.0

    @property
    def _rejects_attachments(self) -> bool:
        """Whether a message with raw or url parts is refused before a task exists.

        The built-in adapters that pass the agent only the text set it as a class
        attribute (n8n, OpenClaw, Hermes and headless DeepSeek Harness: unless an option
        for files is on); here it covers the adapters with image input, while that and
        their option for files (``_file_types``) are off. A custom adapter can read the parts from
        kwargs["context"].message, and a subclass of a built-in that does so sets
        it to False as a class attribute.
        """
        policy = getattr(self, "_image_policy", None)
        return policy is not None and not (policy.enabled or getattr(self, "_file_types", ()))

    def __init__(
        self,
        *,
        working_dir: str = "",
        timeout: int = 600,
        env_vars: dict[str, str] | None = None,
        session_store_path: str = "",
    ) -> None:
        """Initialize subprocess infrastructure for CLI-based adapters.

        Non-CLI adapters do NOT need to call this. Only adapters that use
        _run_subprocess() or _run_subprocess_streaming() should call
        super().__init__().
        """
        self._cli_runtime_enabled = True

        self.working_dir = working_dir
        self.timeout = timeout
        self.env_vars = dict(env_vars) if env_vars else {}

        # Weak, so a conversation's entry lives only while a holder or waiter
        # references the lock; an unreferenced lock is free, so a fresh one
        # is equivalent.
        self._context_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._active_processes: dict[str, Process] = {}
        # CLIs that got a SIGTERM, with their descendants outside the group then.
        self._asked_to_stop: weakref.WeakKeyDictionary[Process, set[str]] = (
            weakref.WeakKeyDictionary()
        )
        self._owned_turns: dict[str, asyncio.Task[None]] = {}
        # How often the adapter was stopped (close, Ctrl+C); see _check_open(). Later
        # turns may go on, so a flag would miss the next stop.
        self._closing = 0
        self._cancelled_tasks: set[str] = set()
        self._killed_tasks: set[str] = set()

        self._sessions: dict[str, str] = {}
        self._session_store_path = session_store_path
        if self._session_store_path:
            self._load_sessions()

    @abstractmethod
    async def invoke(
        self,
        user_input: str,
        context_id: str | None = None,
        **kwargs,
    ) -> str | list[Part] | InputRequired:
        """Execute the agent and return a response.

        This is the ONLY method you must implement.

        Args:
            user_input: The user's message as plain text.
                Extracted from A2A SendMessageRequest by the bridge layer
                using SDK's RequestContext.get_user_input().
            context_id: Conversation context ID for multi-turn support.
                Same context_id = same conversation. None for single-turn.
            **kwargs: Additional keyword arguments from the bridge layer.

        Keyword Args:
            context: The A2A SDK ``RequestContext`` object, providing access
                to the full message including non-text parts (parts with
                ``url``, ``raw``, or ``data`` fields). Access via
                ``kwargs.get('context')``.
                Use ``context.message.parts`` to iterate over all parts.

        Returns:
            str: Text-only response (backward compatible).
            list[Part]: Multimodal response with text, files, images, etc.
            InputRequired: The agent needs the user's reply before it can
                finish; the task ends in ``INPUT_REQUIRED``.

        Example:
            # Text-only response (backward compatible)
            async def invoke(self, user_input, context_id=None, **kwargs):
                return "Hello, world!"

            # Multimodal response with text and file
            from a2a.types import Part
            async def invoke(self, user_input, context_id=None, **kwargs):
                return [
                    Part(text="Generated report"),
                    Part(url="http://example.com/report.pdf",
                         filename="report.pdf",
                         media_type="application/pdf")
                ]

        Raises:
            Any exception will be caught by the bridge layer and converted
            to a Task with state=failed. The client gets a generic message
            and the exception goes to the server log; raise
            ``UserFacingError`` to show the client your own message.
        """
        ...

    async def stream(
        self,
        user_input: str,
        context_id: str | None = None,
        **kwargs,
    ) -> AsyncIterator[str | Part | InputRequired]:
        """Stream the agent response, yielding chunks.

        Optional. If not implemented, the bridge layer falls back to invoke()
        and delivers the full result as a single event.

        When implemented, each yielded chunk becomes a TaskArtifactUpdateEvent
        in the A2A SSE stream, giving clients real-time token-by-token output.

        Args:
            user_input: The user's message as plain text.
            context_id: Conversation context ID for multi-turn support.
            **kwargs: Additional keyword arguments from the bridge layer.

        Keyword Args:
            context: The A2A SDK ``RequestContext`` object. See
                :meth:`invoke` for details.

        Yields:
            str: Text chunk (backward compatible).
            Part: Multimodal content chunk (images, files, etc.).
            InputRequired: As the last item: the agent needs the user's
                reply; the task ends in ``INPUT_REQUIRED``.

        Example:
            # Text-only streaming (backward compatible)
            async def stream(self, user_input, context_id=None, **kwargs):
                for token in ["Hello", ", ", "world", "!"]:
                    yield token

            # Multimodal streaming
            async def stream(self, user_input, context_id=None, **kwargs):
                from a2a.types import Part
                yield "Generating chart..."
                yield Part(url="http://example.com/chart.png",
                           filename="chart.png",
                           media_type="image/png")
        """
        raise NotImplementedError
        # Make this an async generator so type checkers are happy
        yield  # pragma: no cover

    def supports_streaming(self) -> bool:
        """Whether this adapter supports streaming responses.

        Auto-detects by checking if stream() is overridden.
        Override this method for explicit control.
        """
        return type(self).stream is not BaseA2AAdapter.stream

    async def cancel(self, context_id: str | None = None, **kwargs) -> None:
        """Cancel execution. Two-set mechanism if super().__init__() was called."""
        if not getattr(self, "_cli_runtime_enabled", False):
            return

        context = kwargs.get("context")
        if not context:
            return
        task_id = context.task_id

        owner = self._owned_turns.get(task_id)
        if owner is not None:
            await self._stop_turns([owner])
            return

        proc = self._active_processes.get(task_id)
        # A group we spawned is killed even if the CLI itself already exited:
        # its children may still be running and holding the pipes.
        if proc and (proc.returncode is None or _owns_group(proc)):
            self._killed_tasks.add(task_id)
            logger.debug("Killing subprocess tree for task %s", task_id)
            await self._stop_cli(proc)
        else:
            self._cancelled_tasks.add(task_id)
            logger.debug("Queued cancellation for task %s", task_id)

    def _ask_to_stop(self, procs: list[Process]) -> None:
        """SIGTERM each running CLI, once.

        Only the CLI itself, not its group: a launcher passes the signal on to
        its child, and a second one would end a CLI that is stopping its work.
        Its descendants outside the group are noted first, for
        :meth:`_kill_stopped`: nothing leads to them once the CLI has exited.
        """
        asked = []
        for proc in procs:
            # Checked and marked in one step: a Ctrl+C at any point must not signal it again.
            mark: set[str] = set()
            if proc.returncode is None and self._asked_to_stop.setdefault(proc, mark) is mark:
                asked.append(proc)
        sweeping = [proc for proc in asked if proc in _SWEEP_DESCENDANTS]
        table = _process_table() if sweeping else {}
        for proc in sweeping:
            outside = [p for p in _descendants(proc.pid, table) if p[1] != proc.pid]
            self._asked_to_stop[proc] = _identities(outside)
        for proc in asked:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()

    def _kill_stopped(self, procs: list[Process]) -> None:
        """Kill the CLIs' process trees, with what is left of those asked to stop."""
        _kill_process_trees(procs)
        for proc in procs:
            _kill_survivors(self._asked_to_stop.get(proc, set()))

    async def _stop_cli(self, proc: Process) -> None:
        """Kill a CLI's process tree, first giving it ``_stop_grace`` seconds to exit.

        A cancellation meanwhile does not cut the grace short; it is raised
        once the tree is killed.
        """
        if not self._stop_grace or proc.returncode is not None:
            _kill_process_tree(proc)
            _kill_survivors(self._asked_to_stop.get(proc, set()))  # exited after a Ctrl+C
            return

        async def ask_then_kill() -> None:
            try:
                self._ask_to_stop([proc])
                async with asyncio.timeout(self._stop_grace):
                    await proc.wait()
            except asyncio.TimeoutError:
                logger.warning(
                    "Process %s did not stop within %ss; killing it",
                    getattr(proc, "pid", "?"),
                    self._stop_grace,
                )
            finally:
                self._kill_stopped([proc])

        stop = asyncio.create_task(ask_then_kill())
        try:
            await asyncio.shield(stop)
        except asyncio.CancelledError:
            await _finish_cleanup(stop)
            raise

    def _release_task(self, task_id: str) -> None:
        """Forget per-task cancel markers once the task is done.

        Called by the executor once execute() and cancel() for the task
        have both finished, so a cancel that found no running CLI (and
        queued a marker that no run consumed) does not leak. It runs at
        least once per run and may run more than once (a multi-turn task,
        a second cancellation, an abandoned cancel finishing later), so an
        override must be idempotent. Private, but adapters that keep their
        own per-task cancel markers may override it. Without
        ``super().__init__()`` this is a no-op.
        """
        if not getattr(self, "_cli_runtime_enabled", False):
            return
        self._cancelled_tasks.discard(task_id)
        self._killed_tasks.discard(task_id)

    def kill_children_now(self) -> None:
        """SIGKILL every running CLI process tree, synchronously.

        Called from the server's signal handler on Ctrl+C, so it does no
        awaiting and clears no state; in-flight requests then fail promptly
        and ``close()`` does the rest. A CLI that is just starting is killed
        once its spawn returns. New prepared turns are refused, and turns that
        wait or are still being prepared fail at their next ``_check_open()``.
        With ``_stop_grace`` the CLIs get a SIGTERM now and the SIGKILL after
        it. No-op for non-CLI adapters.
        """
        if not getattr(self, "_cli_runtime_enabled", False):
            return
        self._closing += 1
        procs = list(self._active_processes.values())
        try:
            loop = asyncio.get_running_loop() if self._stop_grace else None
        except RuntimeError:
            loop = None
        if loop is None:
            self._kill_stopped(procs)
            return
        running = [proc for proc in procs if proc.returncode is None]
        self._kill_stopped([proc for proc in procs if proc.returncode is not None])
        if running:
            self._ask_to_stop(running)
            # Not call_later() directly: a signal handler has to wake the loop.
            loop.call_soon_threadsafe(
                loop.call_later, self._stop_grace, self._kill_stopped, running
            )

    async def close(self) -> None:
        """Kill all active subprocess trees. No-op if super().__init__() wasn't called."""
        if not getattr(self, "_cli_runtime_enabled", False):
            return

        self._closing += 1
        if self._owned_turns:
            await self._stop_turns(list(self._owned_turns.values()))
        active = list(self._active_processes.items())
        logger.debug(
            "Killing subprocess trees during close: %s", [task_id for task_id, _ in active]
        )
        if self._stop_grace:
            # return_exceptions: a cancelled close() must wait for every CLI, not the first.
            await asyncio.gather(
                *(self._stop_cli(proc) for _, proc in active), return_exceptions=True
            )
        else:
            _kill_process_trees([proc for _, proc in active])
        for _, proc in active:
            try:
                await _wait_reaped(proc)
            except Exception:
                pass
        self._active_processes.clear()
        self._cancelled_tasks.clear()
        self._killed_tasks.clear()

    async def _run_subprocess(
        self,
        context_key: str | None,
        task_id: str,
        *,
        user_input: str,
        allow_retry: bool = True,
        build_command: Callable[[], CommandResult] | None = None,
        retry_if: Callable[[str, str], bool] | None = None,
        before_retry: Callable[[], Awaitable[None]] | None = None,
        allow_empty_text: bool = False,
        deadline: float | None = None,
        stops: int | None = None,
    ) -> str | list[Part]:
        """Template: spawn CLI subprocess with full lifecycle management.

        Prepared turns run under ``_owned_stream``'s deadline. Their builder
        keeps task-private resources alive across retries; never log its argv
        or infer a stale session from a silent exit.

        ``context_key=None`` is a context-free (one-off) run: no saved
        session is looked up for it and the session it returns is not
        stored, so it cannot evict a named conversation at the session
        cap. The caller keeps any transient identity (for the per-context
        lock and the task-id fallback) separate from this key.
        """
        # An owned turn began before any stop, maybe long before this run; a retry
        # passes the count its turn began with.
        if stops is None:
            stops = 0 if task_id in self._owned_turns else self._closing
        # 1. Cancel check
        if task_id in self._cancelled_tasks:
            self._cancelled_tasks.discard(task_id)
            raise CancelledByAdapterError(f"Task {task_id} was cancelled before execution started")

        # 2. Build command (subclass hook)
        self._touch_session(context_key)
        if build_command is None:
            cmd_result = self._build_command(user_input, context_key)
            logger.debug("Executing command: %s", " ".join(cmd_result.args))
        else:
            cmd_result = build_command()
        stdin_bytes = cmd_result.stdin.encode("utf-8") if cmd_result.stdin is not None else None

        # 3. An owned turn may expire while building a command or preparing a retry.
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            raise AgentTimeoutError(f"Command timed out after {self.timeout} seconds")
        self._check_open(stops)
        spawn = _spawn_owned if deadline is not None or build_command is not None else _spawn_cli
        try:
            proc = await spawn(
                create_subprocess_exec,
                sweep_descendants=self._kill_detached_descendants,
                *cmd_result.args,
                stdin=PIPE if stdin_bytes is not None else DEVNULL,
                stdout=PIPE,
                stderr=PIPE,
                cwd=self.working_dir,
                env=self._build_env(),
                limit=10 * 1024 * 1024,  # 10 MB — prevents LimitOverrunError on large output lines
            )
        except FileNotFoundError:
            if not os.path.isdir(self.working_dir):
                raise FileNotFoundError(f"Working directory does not exist: '{self.working_dir}'")
            raise FileNotFoundError(self._binary_not_found_message())

        # 4. Track
        new_conversation = context_key is not None and context_key not in self._sessions
        names_session = type(self)._session_id_in is not BaseA2AAdapter._session_id_in
        if new_conversation and names_session and proc.stdout is not None:
            proc.stdout = _WatchedStdout(
                proc.stdout, lambda line: self._see_session(context_key, line)
            )
        self._active_processes[task_id] = proc
        aborted = False
        try:
            try:
                self._check_open(stops)  # while the CLI was starting
                if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                    raise asyncio.TimeoutError
                communicate = (
                    proc.communicate(input=stdin_bytes)
                    if stdin_bytes is not None
                    else proc.communicate()
                )
                if deadline is None:
                    # Not wait_for(): see _run_subprocess_streaming.
                    async with asyncio.timeout(self.timeout):
                        stdout_bytes, stderr_bytes = await communicate
                else:
                    stdout_bytes, stderr_bytes = await communicate
            except BaseException as error:
                # Cancellation, a pipe error or a failed hook must not orphan the tree.
                aborted = True
                try:
                    await self._stop_cli(proc)
                finally:  # also when the run is cancelled meanwhile
                    await _wait_reaped(proc)
                if isinstance(error, asyncio.TimeoutError):
                    raise AgentTimeoutError(f"Command timed out after {self.timeout} seconds")
                raise
        finally:
            self._active_processes.pop(task_id, None)
            if proc in self._asked_to_stop:  # only the CLI was signalled: end what it left
                self._kill_stopped([proc])
            _forget_own_group(proc)
            if aborted:
                # After the pop, so a cancel() racing the reap can't re-add a
                # marker that would mark a later run with this ID cancelled.
                self._killed_tasks.discard(task_id)

        # 5. Kill detection (the CLI may have exited on its own before cancel()
        # killed the rest of its group, so don't require a negative exit code)
        if task_id in self._killed_tasks:
            self._killed_tasks.discard(task_id)
            raise CancelledByAdapterError(f"Task {task_id} was killed by cancel request")

        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()

        # 6. Stale retry. A resumed run that fails with no output at all is
        # treated as a stale session; so is one whose output ``retry_if`` or,
        # without it, the _is_stale_session_error() hook recognises. Any other
        # stderr is a real error (auth, env, CLI bug): the session may be valid.
        # So it may be when the CLI was asked to stop.
        retryable = allow_retry and cmd_result.used_resume and proc not in self._asked_to_stop
        is_stale = retry_if or self._is_stale_session_error
        if retryable and proc.returncode is not None and proc.returncode >= 0:
            if build_command is not None:
                stale = retry_if is not None and retry_if(stdout_text, stderr_text)
            else:
                stale = proc.returncode > 0 and (
                    (not stdout_text.strip() and not stderr_text)
                    or is_stale(stdout_text, stderr_text)
                )
            if stale:
                return await self._retry_without_resume(
                    context_key,
                    task_id,
                    user_input,
                    deadline,
                    build_command,
                    before_retry,
                    allow_empty_text,
                    stops,
                )

        # 7. Non-zero exit — prefer the CLI's structured error over stderr noise
        if build_command is not None and (proc.returncode != 0 or self._extract_error(stdout_text)):
            raise RuntimeError("Command failed during attachment processing")
        if proc.returncode != 0:
            detail = self._extract_error(stdout_text) or stderr_text or "(no stderr)"
            raise RuntimeError(f"Command failed with exit code {proc.returncode}: {detail}")

        # An adapter collecting files checks for an empty reply after collection.
        output_text = self._select_invoke_output(stdout_text, stderr_text)
        if not output_text.strip() and not allow_empty_text:
            raise RuntimeError("Command returned empty output")

        # 8. Parse (subclass hook). A CLI may exit 0 and report the missing
        # session only as a failed turn, so the hook is checked here too.
        stale = False
        try:
            result = self._parse_invoke_output(output_text, context_key)
        except Exception:
            stale = retryable and build_command is None and is_stale(stdout_text, stderr_text)
            if not stale:
                raise
        if stale:  # out here, so that no later error is chained to the CLI's text
            return await self._retry_without_resume(
                context_key,
                task_id,
                user_input,
                deadline,
                build_command,
                before_retry,
                allow_empty_text,
                stops,
            )

        # 9. Persist session
        if result.session_id:
            self._remember_session(context_key, result.session_id)

        return list(result.parts) if result.parts else result.text

    async def _retry_without_resume(
        self,
        context_key: str | None,
        task_id: str,
        user_input: str,
        deadline: float | None,
        build_command: Callable[[], CommandResult] | None,
        before_retry: Callable[[], Awaitable[None]] | None,
        allow_empty_text: bool,
        stops: int,
    ) -> str | list[Part]:
        self._check_open(stops)  # a CLI killed by the stop can look stale: keep its session
        self._forget_stale_session(context_key)
        if before_retry is not None:
            await before_retry()
        return await self._run_subprocess(
            context_key,
            task_id,
            user_input=user_input,
            allow_retry=False,
            build_command=build_command,
            allow_empty_text=allow_empty_text,
            deadline=deadline,
            stops=stops,
        )

    def _forget_stale_session(self, context_key: str | None) -> None:
        """Drop the stored session for ``context_key`` (memory and disk).

        A context-free run (``None``) stored nothing, so there is nothing
        to forget and the store file is left untouched.
        """
        if context_key is None:
            return
        logger.warning("Stale session for context %s, retrying once without resume", context_key)
        self._sessions.pop(context_key, None)
        self._save_sessions()

    @staticmethod
    async def _stop_turns(turns: list[asyncio.Task[None]]) -> None:
        for turn in turns:
            if not turn.cancelling():
                turn.cancel()
        await asyncio.shield(asyncio.gather(*turns, return_exceptions=True))

    async def _owned_stream(
        self,
        task_id: str,
        run: Callable[[float], AsyncGenerator[str, None]],
    ) -> AsyncGenerator[str, None]:
        """Own preparation and the subprocess independently of a paused caller.

        Only one chunk can be outstanding. The deadline can interrupt the producer
        even while the consumer is doing unrelated work between two __anext__ calls.
        """
        self._check_open()
        if task_id in self._cancelled_tasks:
            self._cancelled_tasks.discard(task_id)
            raise CancelledByAdapterError("Task cancelled before preparation")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout
        chunks: asyncio.Queue[str | None] = asyncio.Queue(maxsize=2)
        resume = asyncio.Event()
        expired = False

        async def produce() -> None:
            async with contextlib.aclosing(run(deadline)) as stream:
                async for chunk in stream:
                    chunks.put_nowait(chunk)
                    await resume.wait()
                    resume.clear()

        def expire() -> None:
            nonlocal expired
            # Never interrupt a cancellation already waiting for a decoder or child.
            if not owner.cancelling():
                expired = owner.cancel()

        def finished(task: asyncio.Task[None]) -> None:
            timer.cancel()
            if self._owned_turns.get(task_id) is task:
                del self._owned_turns[task_id]
            if not task.cancelled():
                task.exception()  # also observe errors if the caller abandoned the stream
            chunks.put_nowait(None)

        owner = asyncio.create_task(produce())
        timer = loop.call_at(deadline, expire)
        self._owned_turns[task_id] = owner
        owner.add_done_callback(finished)
        try:
            while (chunk := await chunks.get()) is not None:
                if owner.done():
                    break
                yield chunk
                resume.set()
            if expired:
                raise AgentTimeoutError(f"Command timed out after {self.timeout} seconds")
            if owner.cancelled():
                self._check_open()
                raise CancelledByAdapterError("Task cancelled")
            owner.result()
        finally:
            if not owner.done():
                await self._stop_turns([owner])

    async def _run_subprocess_streaming(
        self,
        context_key: str | None,
        task_id: str,
        *,
        user_input: str,
        allow_retry: bool = True,
        build_command: Callable[[], CommandResult] | None = None,
        before_retry: Callable[[], Awaitable[None]] | None = None,
        allow_empty_text: bool = False,
        deadline: float | None = None,
        stops: int | None = None,
    ) -> AsyncGenerator[str, None]:
        """Template: stream CLI subprocess output line by line.

        ``context_key=None`` is context-free, as in :meth:`_run_subprocess`:
        no saved session is resumed and the returned session is not stored.
        """
        # An owned turn began before any stop, maybe long before this run; a retry
        # passes the count its turn began with.
        if stops is None:
            stops = 0 if task_id in self._owned_turns else self._closing
        # 1. Cancel check
        if task_id in self._cancelled_tasks:
            self._cancelled_tasks.discard(task_id)
            raise CancelledByAdapterError(f"Task {task_id} was cancelled before execution started")

        # 2. Build command
        self._touch_session(context_key)
        if build_command is None:
            cmd_result = self._build_command(user_input, context_key)
            logger.debug("Streaming command: %s", " ".join(cmd_result.args))
        else:
            cmd_result = build_command()
            if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                raise AgentTimeoutError(f"Command timed out after {self.timeout} seconds")

        # 3. Spawn
        self._check_open(stops)
        spawn = _spawn_owned if build_command is not None else _spawn_cli
        try:
            proc = await spawn(
                create_subprocess_exec,
                sweep_descendants=self._kill_detached_descendants,
                *cmd_result.args,
                stdin=PIPE if cmd_result.stdin is not None else DEVNULL,
                stdout=PIPE,
                stderr=PIPE,
                cwd=self.working_dir,
                env=self._build_env(),
                limit=10 * 1024 * 1024,  # 10 MB — prevents LimitOverrunError on large output lines
            )
        except FileNotFoundError:
            if not os.path.isdir(self.working_dir):
                raise FileNotFoundError(f"Working directory does not exist: '{self.working_dir}'")
            raise FileNotFoundError(self._binary_not_found_message())

        # 4. Track. ``self.timeout`` bounds the whole run, not each line: a
        # CLI that keeps printing must still stop at the deadline. Each await
        # gets the time that is left instead of one asyncio.timeout() around
        # the loop, which would fire while the generator is suspended at
        # ``yield`` and cancel the consumer at an unrelated await. Time the
        # consumer spends between chunks counts toward the deadline.
        # Not wait_for(): on Python 3.11 it swallows a cancel that lands just as
        # its awaitable finishes, so the run would go on after the stop.
        loop = asyncio.get_running_loop()
        if deadline is None:
            deadline = loop.time() + self.timeout
        self._active_processes[task_id] = proc
        yielded_any = False

        def _remaining() -> float:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            return remaining

        stderr_chunks: list[bytes] = []

        async def _drain_stderr():
            assert proc.stderr is not None
            while True:
                chunk = await proc.stderr.read(8192)
                if not chunk:
                    break
                stderr_chunks.append(chunk)

        stderr_task = asyncio.create_task(_drain_stderr())
        # Feed stdin concurrently with reading stdout so a large prompt cannot
        # deadlock against a child that starts writing before it finishes reading.
        stdin_task = (
            asyncio.create_task(self._feed_stdin(proc, cmd_result.stdin))
            if cmd_result.stdin is not None
            else None
        )
        helpers = [task for task in (stderr_task, stdin_task) if task is not None]

        async def _stop_after_kill() -> None:
            for task in helpers:
                task.cancel()
            # return_exceptions: a helper that failed (or was cancelled) must
            # not skip the others or the reap.
            await asyncio.gather(*helpers, return_exceptions=True)
            await _wait_reaped(proc)

        aborted = False
        tail_timed_out = False
        stale = False

        try:
            self._check_open(stops)  # while the CLI was starting
            assert proc.stdout is not None
            while True:
                async with asyncio.timeout(_remaining()):
                    line = await proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue

                self._see_session(context_key, text)
                event = self._handle_stream_line(text)
                if event is None:
                    continue

                if event.error:
                    if (
                        allow_retry
                        and cmd_result.used_resume
                        and not yielded_any
                        and self._is_stale_session_error(text, "")
                    ):
                        # Retry below. Kill the CLI first so a process (or MCP
                        # child) that keeps running can't hold the tail wait
                        # for the whole deadline.
                        stale = True
                        _kill_process_tree(proc)
                        break
                    raise RuntimeError(event.error)
                if event.session_id:
                    self._remember_session(context_key, event.session_id)
                if event.text:
                    text = event.text
                    if event.new_message and yielded_any:
                        text = AgentMessages("", text)
                    yielded_any = True
                    yield text

        except asyncio.TimeoutError:
            aborted = True
            _kill_process_tree(proc)
            raise AgentTimeoutError(f"Command timed out after {self.timeout} seconds")
        except (GeneratorExit, asyncio.CancelledError):
            aborted = True
            _kill_process_tree(proc)
            raise
        except Exception:
            aborted = True
            _kill_process_tree(proc)
            raise
        finally:
            try:
                if aborted:
                    await _stop_after_kill()
                else:
                    # stdout closed; the CLI (or a child holding stderr) may
                    # still run, so the tail is bounded by the same deadline.
                    try:
                        # A floor, so output that ended right at the deadline
                        # isn't reported as a timeout.
                        async with asyncio.timeout(max(deadline - loop.time(), _MIN_TAIL_WAIT)):
                            await asyncio.gather(proc.wait(), *helpers)
                    except asyncio.TimeoutError:
                        tail_timed_out = True
                        _kill_process_tree(proc)
                        await _stop_after_kill()
                    except BaseException:  # consumer cancelled, or a helper failed
                        aborted = True
                        _kill_process_tree(proc)
                        await _stop_after_kill()
                        raise
            finally:
                # Popped only now, so cancel() and kill_children_now() still
                # reach a CLI that closed stdout but keeps running.
                self._active_processes.pop(task_id, None)
                _forget_own_group(proc)
                if aborted or tail_timed_out:
                    # After the pop, so a cancel() racing the reap can't re-add
                    # a marker that would mark a later run with this ID cancelled.
                    self._killed_tasks.discard(task_id)

        if tail_timed_out:
            raise AgentTimeoutError(f"Command timed out after {self.timeout} seconds")

        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()

        # Kill detection (see _run_subprocess)
        if task_id in self._killed_tasks:
            self._killed_tasks.discard(task_id)
            raise CancelledByAdapterError(f"Task {task_id} was killed by cancel request")

        # Stale retry — never after output reached the client. A resumed run
        # that failed with no output and no stderr, or whose error line or
        # stderr the hook recognises, is treated as a stale session.
        if (
            allow_retry
            and cmd_result.used_resume
            and not yielded_any
            and (
                stale
                or (
                    build_command is None
                    and proc.returncode is not None
                    and proc.returncode > 0
                    and not stderr_text
                )
                or (
                    proc.returncode is not None
                    and proc.returncode >= 0
                    and self._is_stale_session_error("", stderr_text)
                )
            )
        ):
            self._check_open(stops)  # see _retry_without_resume()
            self._forget_stale_session(context_key)
            # Prepared turns keep their deadline and inputs, not failed output.
            if before_retry is not None:
                await before_retry()
            retry = self._run_subprocess_streaming(
                context_key,
                task_id,
                user_input=user_input,
                allow_retry=False,
                build_command=build_command,
                allow_empty_text=allow_empty_text,
                deadline=deadline if build_command is not None else None,
                stops=stops,
            )
            async with contextlib.aclosing(retry):
                async for chunk in retry:
                    yield chunk
            return

        # Terminal state
        if proc.returncode != 0:
            raise RuntimeError(
                f"Command failed with exit code {proc.returncode}: "
                f"{stderr_text or '(no stderr)'}"
            )

        # An adapter collecting files checks for an empty reply after collection.
        if not yielded_any and not allow_empty_text:
            raise RuntimeError("Command returned no output")

    # ──── Utility methods ────

    @staticmethod
    async def _feed_stdin(proc: Process, data: str) -> None:
        """Write ``data`` to the subprocess's stdin, then close it to signal EOF."""
        assert proc.stdin is not None
        try:
            proc.stdin.write(data.encode("utf-8"))
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            # The child exited before reading everything; its exit code and
            # stderr describe the real failure, so don't mask it here.
            pass
        finally:
            proc.stdin.close()

    def _get_context_lock(self, context_key: str) -> asyncio.Lock:
        """Get or create a per-context asyncio.Lock."""
        lock = self._context_locks.get(context_key)
        if lock is None:
            lock = asyncio.Lock()
            self._context_locks[context_key] = lock
        return lock

    def _check_open(self, stops: int = 0) -> None:
        """Fail a turn that began when the adapter had been stopped ``stops`` times, if it was since.

        Ctrl+C reaches only CLIs, and ``close()`` also turns under :meth:`_owned_stream`,
        so a turn checks this after each wait and before each step. Owned turns pass
        no ``stops``: none begins once the adapter was stopped. Other turns pass the
        ``_closing`` they arrived with, since the adapter may be used again.
        """
        if self._closing != stops:
            raise _AdapterClosedError(f"{type(self).__name__} is closed")

    @contextlib.asynccontextmanager
    async def _hold(self, lock: asyncio.Lock, stops: int = 0) -> AsyncIterator[int]:
        """Hold ``lock``, unless the adapter was stopped meanwhile (see :meth:`_check_open`).

        Yields ``stops`` for the runtime: a signal can come before that reads the count.
        """
        async with lock:
            self._check_open(stops)
            yield stops

    def _build_env(self) -> dict[str, str]:
        """Build subprocess environment: os.environ (minus server secrets) + self.env_vars."""
        return _child_env(self.env_vars)

    def _touch_session(self, context_key: str | None) -> None:
        """Mark a saved session as the most recently used."""
        if context_key is None:
            return
        session_id = self._sessions.pop(context_key, None)
        if session_id is not None:
            self._sessions[context_key] = session_id

    def _remember_session(self, context_key: str | None, session_id: str) -> None:
        """Save a session as the newest one, dropping the oldest over the cap.

        ``context_key=None`` (a context-free run) stores nothing: no
        in-memory entry, no disk write, and no eviction of a named
        conversation.
        """
        if context_key is None:
            return
        self._sessions.pop(context_key, None)
        self._sessions[context_key] = session_id
        while len(self._sessions) > self._MAX_SESSIONS:
            del self._sessions[next(iter(self._sessions))]
        self._save_sessions()

    def _see_session(self, context_key: str | None, line: str) -> bool:
        """Save the session a running CLI names, if the conversation has none yet.

        Returns whether there is nothing more to look for in later lines.

        So a first message that is stopped keeps its session. A saved session
        is not replaced before the run has finished: a stopped run may have
        named a new one that the CLI never wrote.
        """
        if context_key is None or context_key in self._sessions:
            return True
        session_id = self._session_id_in(line)
        if session_id:
            self._remember_session(context_key, session_id)
        return bool(session_id)

    def _load_sessions(self) -> None:
        """Load session mapping from disk. Missing/corrupt -> empty dict."""
        try:
            with open(self._session_store_path, "r") as f:
                data = json.load(f)
        except FileNotFoundError:
            self._sessions = {}
            return
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            logger.warning(
                "Could not load sessions from %s, starting with none: %s",
                self._session_store_path,
                e,
            )
            self._sessions = {}
            return
        if isinstance(data, dict):
            sessions = [(str(k), str(v)) for k, v in data.items()]
            if len(sessions) > self._MAX_SESSIONS:
                logger.info(
                    "Session store %s holds %d sessions; keeping the last %d in the file",
                    self._session_store_path,
                    len(sessions),
                    self._MAX_SESSIONS,
                )
                sessions = sessions[-self._MAX_SESSIONS :]
            self._sessions = dict(sessions)
            logger.debug(
                "Loaded %d session(s) from %s",
                len(self._sessions),
                self._session_store_path,
            )
        else:
            logger.warning(
                "Session store %s is not a JSON object, starting with none",
                self._session_store_path,
            )
            self._sessions = {}

    def _save_sessions(self) -> None:
        """Persist session mapping to disk atomically. Creates parent dirs.

        Writes to a temp file in the same directory and replaces the store
        with it, so a crash mid-write never leaves a truncated store.
        """
        tmp_path = None
        try:
            parent_dir = os.path.dirname(self._session_store_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(
                dir=parent_dir or ".",
                prefix=f".{os.path.basename(self._session_store_path)}.",
                suffix=".tmp",
            )
            with os.fdopen(fd, "w") as f:
                json.dump(self._sessions, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self._session_store_path)
            tmp_path = None
            logger.debug(
                "Saved %d session(s) to %s",
                len(self._sessions),
                self._session_store_path,
            )
        except OSError as e:
            logger.warning("Could not save sessions to %s: %s", self._session_store_path, e)
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)

    # ──── Hooks (subclasses override) ────

    def _build_command(self, message: str, context_key: str | None) -> CommandResult:
        """Build CLI command. CLI adapters MUST override.

        ``context_key`` is the caller's context_id, or ``None`` for a
        context-free run, which must not resume any saved session (a
        ``self._sessions.get(context_key)`` lookup already yields ``None``
        then).
        """
        raise NotImplementedError("CLI adapters must implement _build_command")

    def _parse_invoke_output(self, stdout_text: str, context_key: str | None) -> ParseResult:
        """Parse subprocess stdout. CLI adapters MUST override."""
        raise NotImplementedError("CLI adapters must implement _parse_invoke_output")

    def _handle_stream_line(self, line: str) -> StreamEvent | None:
        """Parse one stdout line for streaming. Override if supports_streaming()."""
        raise NotImplementedError("Streaming CLI adapters must implement _handle_stream_line")

    def _session_id_in(self, line: str) -> str | None:
        """Override: the session id a stdout line names when a run starts."""
        return None

    def _select_invoke_output(self, stdout_text: str, stderr_text: str) -> str:
        """Pick the text to parse from a successful run. Optional.

        Defaults to stdout. Override for CLIs that sometimes write their
        result to stderr instead.
        """
        return stdout_text

    def _is_stale_session_error(self, stdout_text: str, stderr_text: str) -> bool:
        """Whether a failed resumed run says its session no longer exists. Optional.

        When True, the stored session is dropped and the run is retried once
        without resume (never after streamed output reached the client).
        Defaults to False: only a resumed run with no output at all counts.
        Match the CLI's own error messages, not the whole transcript: model
        text or tool output may quote the same words. ``stdout_text`` is the
        run's stdout (or one error line when streaming).
        """
        return False

    def _extract_error(self, stdout_text: str) -> str | None:
        """Return the CLI's own error message from stdout of a failed run. Optional.

        Used for non-zero exits, where stderr often holds only warnings.
        """
        return None

    def _binary_not_found_message(self) -> str:
        """Error message when CLI binary not found. Override for custom message."""
        return "CLI binary not found. Ensure it is installed and in PATH."

    def get_metadata(self) -> AdapterMetadata:
        """Return adapter metadata for automatic AgentCard generation. Optional.

        Override to provide agent name, description, skills, and capabilities.
        The server layer uses this to auto-generate the AgentCard served at
        /.well-known/agent-card.json.
        """
        return AdapterMetadata()

    async def __aenter__(self):
        """Support async context manager for resource management."""
        return self

    async def __aexit__(self, *args):
        """Cleanup resources when exiting async context."""
        await self.close()
