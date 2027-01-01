"""
Hermes Agent adapter for A2A Protocol (Gateway Pattern).

This module provides HermesAdapter — a BaseA2AAdapter subclass that wraps
Hermes Agent's AIAgent via the same gateway pattern used by Hermes's own
messaging platforms (Telegram, Discord, Slack, etc.):

1. Load conversation history from SessionDB (SQLite) using context_id.
2. Create a fresh AIAgent instance per turn.
3. Call agent.run_conversation() with the loaded history.
4. Let AIAgent persist the updated history back to SessionDB internally.

AIAgent.run_conversation() is synchronous, so all calls are dispatched to
a ThreadPoolExecutor via loop.run_in_executor().

Hermes-agent must be importable at runtime (e.g. via PYTHONPATH). All Hermes
imports are lazy — inside _make_agent(), _ensure_session_db() and, for messages
with files, _save_files() — so the adapter class always loads for
registry/loader purposes.
"""

import asyncio
import logging
import uuid
import weakref
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from typing import Any, AsyncIterator

from .._file_input import FILE_SUFFIXES, _remove_files, _write_files, prompt_with_files
from .._image_input import (
    ImageInput,
    ImageInputPolicy,
    InlineFile,
    InlineImage,
    allowed_types,
    extract_image_input,
    has_attachments,
    message_text_for_images,
)
from ..base_adapter import AdapterMetadata, BaseA2AAdapter
from ..exceptions import AgentTimeoutError, UserFacingError

logger = logging.getLogger(__name__)

_SENTINEL = object()

# Seconds close() gives interrupted turns to end and remove their files. After
# SIGTERM the process does not wait for the pool's threads.
_CLOSE_WAIT = 5.0

# What a result of run_conversation() holds when the run failed or was cut short.
# Each can come alone, next to a final_response that quotes the error.
_FAILURE_KEYS = ("failed", "error", "failure_reason", "interrupted")


class _TurnStopped(RuntimeError):
    def __init__(self) -> None:
        super().__init__("Hermes turn stopped before the agent started")


class _Turn:
    """One agent run, whose session lock is held until its thread ends.

    The coroutine that started the run can go away first (tasks/cancel, a
    consumer closing the stream). ``run_conversation`` keeps going in its
    thread, so the lock must outlive the coroutine: otherwise the next
    message on the conversation races the run on SessionDB.

    ``_started``, ``_stopped`` and ``_finished`` are shared with the worker
    thread. ``_run`` sets started, and the call then checks stopped before each
    step; ``interrupt`` sets stopped and then checks started, so one always sees
    the other. The lock is released only on the event loop.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, lock: asyncio.Lock | None) -> None:
        self._loop = loop
        self._lock = lock  # also the strong reference the weak lock dict relies on
        self._agent: Any = None
        self._submitted = False
        self._started = False
        self._stopped = False
        self._finished = False
        self._interrupted = False

    def submit(
        self, executor: ThreadPoolExecutor, agent: Any, call: Callable[[], Any]
    ) -> asyncio.Future:
        """Run ``call`` on the pool. Wait with ``asyncio.wait``, then use :meth:`result`."""
        future = self._loop.run_in_executor(executor, self._run, call)
        self._agent = agent
        self._submitted = True
        future.add_done_callback(self._on_done)
        return future

    @staticmethod
    def result(future: asyncio.Future) -> Any:
        if future.cancelled():
            raise RuntimeError("HermesAdapter closed before the turn started")
        return future.result()

    def _run(self, call: Callable[[], Any]) -> Any:
        self._started = True
        try:
            return call()
        finally:
            self._finished = True
            with suppress(RuntimeError):  # the loop closed while this ran
                self._loop.call_soon_threadsafe(self._release)

    def check_open(self) -> None:
        """In the thread, before each step: go on only if nobody stopped the turn."""
        if self._stopped:
            raise _TurnStopped

    def _on_done(self, future: asyncio.Future) -> None:
        if future.cancelled():  # close() dropped it from the pool's queue
            self._finished = True
            self._release()
        else:
            future.exception()  # retrieved, for a run nobody waits for any more

    def abandon(self) -> None:
        """The coroutine is leaving: release now, or interrupt the running thread."""
        if not self._submitted:
            self._release()
            return
        self.interrupt("Interrupting an abandoned Hermes run failed")

    def interrupt(self, failure_message: str) -> None:
        """Stop the turn, and interrupt the run once if its thread is running; log a failure."""
        self._stopped = True
        if self._started and not self._finished and not self._interrupted:
            try:
                self._agent.interrupt()
                self._interrupted = True
            except Exception:
                logger.warning(failure_message, exc_info=True)

    def _release(self) -> None:
        if self._lock is not None:
            lock, self._lock = self._lock, None
            lock.release()


class HermesAdapter(BaseA2AAdapter):
    """A2A adapter for Hermes Agent using the Gateway pattern.

    Each invoke()/stream() call creates a fresh AIAgent, loads conversation
    history from a shared SessionDB, runs the synchronous
    run_conversation() in a thread pool, and lets the agent persist the
    updated history back to SQLite.

    Example::

        from a2a_adapter import HermesAdapter, serve_agent

        adapter = HermesAdapter(
            model="anthropic/claude-sonnet-4",
            enabled_toolsets=["hermes-cli"],
        )
        serve_agent(adapter, port=9010)
    """

    _rejects_attachments = True

    def __init__(
        self,
        model: str | None = None,
        provider: str | None = None,
        enabled_toolsets: list[str] | None = None,
        max_workers: int = 4,
        *,
        timeout: float | None = 600,
        name: str = "",
        description: str = "",
        skills: list[dict] | None = None,
        agent_provider: dict | None = None,
        documentation_url: str | None = None,
        icon_url: str | None = None,
        image_input: bool = False,
        image_mime_types: Sequence[str] | None = None,
        file_input: bool = False,
        file_mime_types: Sequence[str] | None = None,
    ) -> None:
        policy = ImageInputPolicy(image_input, image_mime_types)
        self._file_types = allowed_types("file", file_input, file_mime_types, FILE_SUFFIXES)
        self._input_types = (*policy.mime_types, *self._file_types)
        if self._input_types:
            # Only now: with a policy, the server refuses a card that lists image types,
            # and a subclass that reads the files itself may have one.
            self._image_policy = policy
            self._rejects_attachments = False
        self._model = model
        self._provider_name = provider
        self._enabled_toolsets = enabled_toolsets
        # Seconds one call may take, waiting for the conversation's lock and a
        # pool worker included (None: no limit). On expiry the run is
        # interrupted and the call raises AgentTimeoutError.
        self.timeout = timeout
        self._name = name
        self._description = description
        self._skills = skills or []
        self._agent_provider = agent_provider
        self._documentation_url = documentation_url
        self._icon_url = icon_url

        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="hermes")
        self._closing = False  # set by close(); see _check_open()
        self._session_db = None  # lazy — see _ensure_session_db()
        self._turns: dict[str, _Turn] = {}  # task_id → turn, while a call waits on it
        # Turns with attachments whose thread runs, also after their call is gone.
        self._file_turns: set[asyncio.Future] = set()
        # context_id → lock. Weak: an entry lives only while a holder or waiter
        # references the lock.
        self._session_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )

    # ──── Internal helpers ────

    @staticmethod
    def _session_key(context_id: str | None) -> str:
        """Map an A2A context_id to a Hermes SessionDB session id.

        Deterministic, so a restarted server finds the same history. The
        ``a2a-`` prefix keeps these apart from Hermes's other platforms.
        Without a context_id each call gets a fresh one-off session.
        """
        if context_id:
            return f"a2a-{context_id}"
        return f"a2a-{uuid.uuid4().hex[:12]}"

    def _session_lock(self, session_id: str) -> asyncio.Lock:
        """Get or create a per-session lock.

        Serializes concurrent requests within the same conversation so
        they don't race on SessionDB snapshots or Hermes task-scoped
        resources (VMs, background processes).  Requests across different
        conversations run fully in parallel.

        Called only from the asyncio event loop thread, so the
        get-or-create sequence is safe without its own lock.
        """
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        return lock

    def _ensure_session_db(self):
        """Lazily initialize the shared SessionDB instance.

        Deferred so the adapter class always loads for registry/loader
        purposes even when hermes-agent is not on sys.path.
        """
        if self._session_db is None:
            try:
                from hermes_state import SessionDB
            except ImportError as e:
                raise ImportError(
                    "HermesAdapter requires hermes-agent to be importable. "
                    "Add the hermes-agent directory to PYTHONPATH: "
                    "export PYTHONPATH=/path/to/hermes-agent:$PYTHONPATH"
                ) from e
            self._session_db = SessionDB()
        return self._session_db

    def _make_agent(self, session_id: str):
        """Create a fresh AIAgent for a single turn.

        Mirrors the gateway pattern at gateway/run.py — new agent per
        message with a shared SessionDB for persistence.
        """
        from run_agent import AIAgent
        from hermes_cli.config import load_config
        from hermes_cli.runtime_provider import resolve_runtime_provider

        config = load_config()
        model_cfg = config.get("model")
        default_model = ""
        config_provider = None
        if isinstance(model_cfg, dict):
            default_model = str(model_cfg.get("default") or "")
            config_provider = model_cfg.get("provider")
        elif isinstance(model_cfg, str) and model_cfg.strip():
            default_model = model_cfg.strip()

        kwargs = {
            "platform": "a2a",
            "enabled_toolsets": self._enabled_toolsets,
            "quiet_mode": True,
            "session_id": session_id,
            "session_db": self._ensure_session_db(),
            "model": self._model or default_model,
        }

        try:
            runtime = resolve_runtime_provider(
                requested=self._provider_name or config_provider,
            )
            kwargs.update(
                {
                    "provider": runtime.get("provider"),
                    "api_mode": runtime.get("api_mode"),
                    "base_url": runtime.get("base_url"),
                    "api_key": runtime.get("api_key"),
                    "command": runtime.get("command"),
                    "args": list(runtime.get("args") or []),
                }
            )
        except Exception:
            logger.debug(
                "Could not resolve runtime provider; using AIAgent defaults",
                exc_info=True,
            )

        return AIAgent(**kwargs)

    @staticmethod
    def _extract_task_id(kwargs) -> str:
        """Pull the task identifier from the bridge-provided RequestContext."""
        context = kwargs.get("context")
        if context and hasattr(context, "task_id"):
            return context.task_id
        return uuid.uuid4().hex

    async def _begin_turn(
        self, session_id: str, context_id: str | None, deadline: float | None
    ) -> _Turn:
        self._check_open()
        # A one-off session (no context_id) is never shared, so it needs no
        # lock, and skipping it keeps _session_locks from growing per call.
        lock = self._session_lock(session_id) if context_id else None
        if lock is not None:
            # Bounded too: a timed-out run whose tool ignores interrupt()
            # keeps the lock until its thread ends.
            # asyncio.timeout, not wait_for: on Python 3.11 wait_for can drop
            # a cancellation that races the acquire.
            try:
                async with asyncio.timeout(self._remaining(deadline)):
                    await lock.acquire()
            except TimeoutError:
                raise self._timeout_error() from None
            if self._closing:  # closed while this waited
                lock.release()
                self._check_open()
        return _Turn(asyncio.get_running_loop(), lock)

    def _deadline(self) -> float | None:
        """When this call times out (None: never). It covers waiting for the
        conversation's lock, for a pool worker and for the run itself."""
        if self.timeout is None:
            return None
        return asyncio.get_running_loop().time() + self.timeout

    def _remaining(self, deadline: float | None) -> float | None:
        """Seconds left before ``deadline``; raises once it has passed."""
        if deadline is None:
            return None
        left = deadline - asyncio.get_running_loop().time()
        if left <= 0:
            raise self._timeout_error()
        return left

    def _timeout_error(self) -> AgentTimeoutError:
        return AgentTimeoutError(f"Hermes turn timed out after {self.timeout} seconds")

    # ──── Internal: running the agent ────

    def _takes_attachments(self, context: Any) -> bool:
        return bool(self._input_types) and has_attachments(context)

    def _submit(
        self, turn: _Turn, agent: Any, context: Any, call: Callable[[], Any]
    ) -> asyncio.Future:
        future = turn.submit(self._executor, agent, call)
        if self._takes_attachments(context):
            self._file_turns.add(future)
            future.add_done_callback(self._file_turns.discard)
        return future

    def _run_agent(
        self, turn: _Turn, agent: Any, user_input: str, context: Any, **call: Any
    ) -> dict:
        """Run one turn, in its pool thread.

        A turn's files are handled here and not in the coroutine, which can end long
        before the agent does: they exist as long as the thread that uses them.
        """
        turn.check_open()
        if not self._takes_attachments(context):
            return agent.run_conversation(user_message=user_input, **call)
        cleanup, step = ExitStack(), "checking"
        try:
            message = extract_image_input(context, self._image_policy, file_types=self._file_types)
            turn.check_open()
            step = "saving"
            text = message_text_for_images(context)
            content = self._content(text, message, cleanup, call["task_id"])
            turn.check_open()
            step = "running"
            result = agent.run_conversation(user_message=content, **call)
            if not any(map(result.get, _FAILURE_KEYS)):
                return result
            failure = "reported by Hermes"
        except (UserFacingError, _TurnStopped):
            raise  # Neither quotes the message, its files or Hermes's error.
        except Exception as error:
            failure = type(error).__name__
        finally:
            _remove_files(cleanup)
        # Hermes's error can quote a path or file. Raised out here, it is not kept
        # in __context__ either, where an error reporter would find it.
        raise RuntimeError(f"Hermes file request failed while {step} ({failure})")

    def _content(
        self, text: str, message: ImageInput, cleanup: ExitStack, session_id: str
    ) -> str | list[dict[str, Any]]:
        """The user message for Hermes. ``cleanup`` removes the files it saves."""
        files = [(p.media_type, p.data) for p in message.parts if isinstance(p, InlineFile)]
        images = [part for part in message.parts if isinstance(part, InlineImage)]
        if files:
            if not text.strip():
                raise UserFacingError("Hermes requires a text prompt alongside files.")
            text = prompt_with_files(text, self._save_files(files, cleanup, session_id))
        if not images:
            return text
        if not text.strip():
            text = "What do you see in this image?"  # what Hermes's own gateways ask
        # Hermes goes on without the images if the model's provider refuses them.
        text += (
            f"\n\nThe user attached {len(images)} image(s). If you have neither an image nor a "
            "description of it, say so instead of guessing."
        )
        urls = [f"data:{image.media_type};base64,{image.base64_data()}" for image in images]
        return [
            {"type": "text", "text": text},
            *({"type": "image_url", "image_url": {"url": url}} for url in urls),
        ]

    @staticmethod
    def _save_files(
        files: Sequence[tuple[str, bytes]], cleanup: ExitStack, session_id: str
    ) -> list[str]:
        """Save files where Hermes's gateways do; return their paths as the agent sees them.

        Hermes mounts or copies this folder into the sandbox its tools run in.
        """
        from hermes_constants import get_hermes_dir
        from terminal_backends.credential_files import to_agent_visible_cache_path

        root = get_hermes_dir("cache/documents", "document_cache")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        paths = [
            to_agent_visible_cache_path(str(root / path), task_id=session_id)
            for path in _write_files(files, str(root), cleanup)
        ]
        if None in paths:
            raise UserFacingError("Hermes cannot read files in its current sandbox.")
        return paths

    # ──── Internal: result inspection ────

    @staticmethod
    def _check_hermes_result(result: dict, session_id: str) -> str:
        """Inspect a run_conversation() result dict and return the response.

        Hermes returns structured error metadata on many non-exception exit
        paths (truncation, iteration exhaustion, compression failure, etc.).
        If a usable ``final_response`` exists we return it — the user got
        useful output even if the run was not fully successful.  When no
        response is available **and** the result signals failure, we raise
        so the executor can emit A2A ``failed`` state.

        Raises:
            RuntimeError: When the run failed and produced no usable output.
        """
        final = result.get("final_response") or ""
        error = result.get("error")
        failed = result.get("failed", False)
        completed = result.get("completed", True)

        if error:
            logger.warning(
                "Hermes run_conversation error for session %s: %s",
                session_id,
                error,
            )

        if final:
            return final

        if failed or not completed:
            raise RuntimeError(error or "Hermes run did not complete successfully")

        return final

    # ──── Required: invoke ────

    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs) -> str:
        """Execute Hermes Agent and return the full response.

        Loads conversation history from SessionDB, runs run_conversation()
        in a thread, and lets the agent persist updates internally.
        """
        session_id = self._session_key(context_id)
        deadline = self._deadline()
        turn = await self._begin_turn(session_id, context_id, deadline)
        task_id = self._extract_task_id(kwargs)
        try:
            db = self._ensure_session_db()
            history = db.get_messages_as_conversation(session_id) or []

            agent = self._make_agent(session_id)
            self._turns[task_id] = turn

            context = kwargs.get("context")
            future = self._submit(
                turn,
                agent,
                context,
                lambda: self._run_agent(
                    turn,
                    agent,
                    user_input,
                    context,
                    conversation_history=history,
                    task_id=session_id,
                ),
            )
            done, _ = await asyncio.wait({future}, timeout=self._remaining(deadline))
            if not done:
                raise self._timeout_error()  # abandon() below interrupts the run
            result = turn.result(future)
        except BaseException:
            turn.abandon()
            raise
        finally:
            self._turns.pop(task_id, None)

        return self._check_hermes_result(result, session_id)

    # ──── Optional: streaming ────

    async def stream(
        self, user_input: str, context_id: str | None = None, **kwargs
    ) -> AsyncIterator[str]:
        """Stream Hermes Agent response via callback-to-queue bridge.

        Uses AIAgent's stream_callback parameter to push chunks from the
        synchronous thread into an asyncio.Queue, yielding them as an
        async iterator for the bridge layer.
        """
        session_id = self._session_key(context_id)
        deadline = self._deadline()
        turn = await self._begin_turn(session_id, context_id, deadline)
        task_id = self._extract_task_id(kwargs)
        try:
            db = self._ensure_session_db()
            history = db.get_messages_as_conversation(session_id) or []

            agent = self._make_agent(session_id)
            self._turns[task_id] = turn

            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[str | None] = asyncio.Queue()

            def post(item) -> None:
                with suppress(RuntimeError):  # an abandoned run can outlive the loop
                    loop.call_soon_threadsafe(queue.put_nowait, item)

            ended = False  # set on the loop together with queueing the sentinel

            def finish() -> None:
                nonlocal ended
                ended = True
                queue.put_nowait(_SENTINEL)

            context = kwargs.get("context")

            def _run():
                try:
                    return self._run_agent(
                        turn,
                        agent,
                        user_input,
                        context,
                        conversation_history=history,
                        task_id=session_id,
                        stream_callback=post,
                    )
                finally:
                    with suppress(RuntimeError):  # an abandoned run can outlive the loop
                        loop.call_soon_threadsafe(finish)

            future = self._submit(turn, agent, context, _run)
            # The timeout bounds the whole call, so each await gets the time
            # that is left. One asyncio.timeout() around the loop would fire
            # while this generator is suspended at ``yield`` and cancel the
            # consumer at an unrelated await.

            def wake_if_dropped(done: asyncio.Future) -> None:
                if done.cancelled():  # _run never ran, so it sent no sentinel
                    finish()

            future.add_done_callback(wake_if_dropped)

            streamed = False
            while True:
                # Once the run has ended its output is all queued (the
                # sentinel last), so it is read without a deadline: a deadline
                # that passed while this generator was suspended at ``yield``
                # must not discard a finished answer. While the run goes on,
                # the deadline is checked on every read.
                remaining = None if ended else self._remaining(deadline)
                try:
                    async with asyncio.timeout(remaining):
                        chunk = await queue.get()
                except TimeoutError:
                    if ended:  # the run ended as the deadline passed
                        continue
                    raise self._timeout_error() from None
                if chunk is _SENTINEL:
                    break
                if not chunk:
                    continue
                streamed = True
                yield chunk

            # The sentinel means the run has ended (or never started), so its
            # future resolves at once: no deadline here, which could otherwise
            # discard a finished answer.
            await asyncio.wait({future})
            result = turn.result(future)
            if result:
                text = self._check_hermes_result(result, session_id)
                # Hermes may answer without calling stream_callback.
                if not streamed and text:
                    yield text
        except BaseException:
            turn.abandon()
            raise
        finally:
            self._turns.pop(task_id, None)

    # ──── Optional: cancel ────

    async def cancel(self, context_id: str | None = None, **kwargs) -> None:
        """Cancel an in-flight Hermes Agent execution.

        Calls AIAgent.interrupt() which is thread-safe — it sets an atomic
        flag checked between tool-use iterations. A run still queued for a
        thread is dropped when its invoke() or stream() is interrupted.

        The conversation's lock stays held until the run's thread ends, so
        the next message on it waits, with no time limit: a tool call that
        never returns blocks that conversation until the server restarts.
        """
        turn = self._turns.get(self._extract_task_id(kwargs))
        if turn is not None:
            turn.interrupt("Interrupting a canceled Hermes run failed")

    # ──── Optional: metadata ────

    def get_metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name=self._name or "Hermes",
            description=self._description
            or (
                "Hermes AI Agent \u2014 multi-purpose assistant with tool use, "
                "persistent memory, and subagent delegation."
            ),
            input_modes=["text", *self._input_types],
            streaming=True,
            skills=self._skills,
            provider=self._agent_provider,
            documentation_url=self._documentation_url,
            icon_url=self._icon_url,
        )

    # ──── Optional: cleanup ────

    async def close(self) -> None:
        """Drop the queued turns, then interrupt the running agents.

        In this order: an interrupt frees a worker, which would otherwise take a
        queued turn. Without the interrupt a run keeps its worker thread busy, and
        the interpreter waits for pool threads at exit. After SIGTERM it does not,
        so turns with files get a moment to end and remove them.
        """
        self._closing = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        for turn in list(self._turns.values()):
            turn.interrupt("Interrupting a Hermes run on close failed")
        if self._file_turns:
            await asyncio.wait(self._file_turns, timeout=_CLOSE_WAIT)
        self._session_locks.clear()
