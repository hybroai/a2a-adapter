"""
Bridge layer: AdapterAgentExecutor.

This module translates the simplified BaseA2AAdapter interface into the
A2A SDK's event-driven AgentExecutor model. Users never interact with
this class directly — it's an internal implementation detail.

Design rationale:
    Adapters should never import or use EventQueue, TaskUpdater, etc.
    This bridge handles all the "protocol plumbing" in one place:
    - If the adapter raises an exception, we emit a failed state.
    - If the adapter supports streaming, we emit artifact chunks incrementally.
    - If not, we call invoke() and emit a single artifact + completion.
    - If the adapter returns (or, streaming, finally yields) InputRequired,
      the task ends in input-required instead of completed.
"""

import asyncio
import contextlib
import logging
import uuid
from collections import Counter, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Message, Part, Task, TaskState, TaskStatus

from ._image_input import NO_ATTACHMENTS, has_attachments
from .base_adapter import AgentMessages, BaseA2AAdapter, InputRequired
from .exceptions import CancelledByAdapterError, UserFacingError

logger = logging.getLogger(__name__)

# How long a cancel whose adapter.cancel() raised waits for the run it
# interrupted to unwind before it gives up and reports the task failed. Also bounds
# the wait for a terminal-state enqueue that a cancellation interrupted.
# Longer than base_adapter._POST_KILL_WAIT, so a killed CLI can be reaped.
_CANCEL_SETTLE_TIMEOUT = 10.0

# Failure text when the client's acceptedOutputModes rule out every part.
_NO_ACCEPTED_PARTS = "The agent's response has no parts in the accepted output modes."
# Part content variants filtered by acceptedOutputModes; text always passes.
_FILTERED_VARIANTS = frozenset({"url", "raw", "data"})


def _accepted_output_modes(context: RequestContext) -> tuple[str, ...]:
    """The client's acceptedOutputModes, normalised; empty means no filtering.

    MIME parameters are dropped and entries lowercased. A bare token
    without ``/`` (the Agent Card's ``text``) means ``token/*``, and ``*``
    means ``*/*``. Blank and non-string entries are ignored.
    """
    config = context.configuration
    if config is None:
        return ()
    modes: list[str] = []
    for entry in config.accepted_output_modes:
        if not isinstance(entry, str):
            continue
        mode = entry.split(";", 1)[0].strip().lower()
        if not mode:
            continue
        if mode == "*":
            mode = "*/*"
        elif "/" not in mode:
            mode += "/*"
        modes.append(mode)
    return tuple(modes)


def _part_type(part: Part) -> str:
    """A part's media type without parameters, lowercased; "" when untyped.

    An untyped data part is JSON. Types are never guessed from filenames
    or URLs.
    """
    media_type = part.media_type.split(";", 1)[0].strip().lower()
    if not media_type and part.WhichOneof("content") == "data":
        return "application/json"
    return media_type


def _chunk_accepted(chunk: str | Part, modes: tuple[str, ...]) -> bool:
    """Whether ``chunk`` may be sent to a client accepting ``modes``.

    Only url, raw and data parts are checked: text (a str or a text part)
    always passes, and other types keep failing where they do today. A
    part matches an entry that is ``*/*``, its exact type, or its major
    type's ``type/*``; an untyped part matches only ``*/*``.
    """
    if not modes or not isinstance(chunk, Part):
        return True
    if chunk.WhichOneof("content") not in _FILTERED_VARIANTS:
        return True
    media_type = _part_type(chunk)
    if not media_type:
        return "*/*" in modes
    major_wildcard = media_type.split("/", 1)[0] + "/*"
    return any(mode in ("*/*", media_type, major_wildcard) for mode in modes)


def _drop_unaccepted(parts: list, modes: tuple[str, ...], dropped: Counter[str]) -> list:
    """``parts`` without those ``_chunk_accepted`` rejects, counted in ``dropped``."""
    if not modes:
        return parts
    kept = []
    for part in parts:
        if _chunk_accepted(part, modes):
            kept.append(part)
        else:
            dropped[_part_type(part) or "untyped"] += 1
    return kept


def _log_dropped(task_id: str, dropped: Counter[str]) -> None:
    """Log how many parts acceptedOutputModes withheld from the client, by type only."""
    if dropped:
        logger.warning(
            "Task %s: parts outside the client's accepted output modes were not sent "
            "(count by media type): %s",
            task_id,
            dict(sorted(dropped.items())),
        )


def _first_history(message: Message | None) -> list[Message]:
    """The user's message as a new task keeps it: files without content or link.

    A link can hold a signature, and a ``data:`` URL the file itself. The empty
    part keeps the file's name and type.
    """
    if not isinstance(message, Message):
        return []
    kept = Message()
    kept.CopyFrom(message)
    for part in kept.parts:
        if part.HasField("raw"):
            part.raw = b""
        elif part.HasField("url"):
            part.url = ""
    return [kept]


@dataclass
class _Run:
    """State of one execute() call, shared with a concurrent cancel()."""

    finished: asyncio.Event  # set when _execute() has unwound
    task: asyncio.Task | None = None  # the asyncio task that runs execute()
    terminal: bool = False  # a terminal state was (or is being) enqueued


class TaskObserver(Protocol):
    """Receives task lifecycle events, e.g. to print them in a terminal.

    Observer errors are logged and swallowed: they never change what the
    executor sends over A2A.
    """

    def task_submitted(self, task_id: str, context_id: str, prompt: str) -> None: ...

    def task_working(self, task_id: str, context_id: str) -> None: ...

    def task_completed(
        self, task_id: str, context_id: str, text: str, chunks: int | None
    ) -> None: ...

    def task_input_required(self, task_id: str, context_id: str, text: str) -> None: ...

    def task_failed(self, task_id: str, context_id: str, error: str) -> None: ...

    def task_canceled(self, task_id: str, context_id: str) -> None: ...


class AdapterAgentExecutor(AgentExecutor):
    """Bridge: translates BaseA2AAdapter into SDK's AgentExecutor.

    This is the key innovation of v0.2 — a thin bridge (~80 lines) that
    connects the simple invoke()/stream() contract with the SDK's full
    event-driven execution model.

    Responsibilities:
        1. Extract user input from RequestContext
        2. Create TaskUpdater for emitting lifecycle events
        3. Route to invoke() or stream() based on adapter capabilities
        4. Convert text responses into proper A2A Part/Message/Artifact objects
        5. Handle errors and emit failed state
        6. Handle cancellation by delegating to adapter.cancel()
    """

    def __init__(
        self,
        adapter: BaseA2AAdapter,
        observer: TaskObserver | None = None,
        *,
        expose_error_details: bool = False,
    ) -> None:
        self._adapter = adapter
        self._observer = observer
        self._expose_error_details = expose_error_details
        # tasks/cancel calls in progress, by task id. The run can end while
        # adapter.cancel() is still at work, and the SDK closes the event
        # queue once execute() returns, so execute() waits for these: the
        # terminal state that cancel() sends would otherwise be dropped.
        self._cancelling: dict[str, asyncio.Future[None]] = {}
        # The execute() call in flight, by task id. The SDK runs at most one
        # execute() per task at a time.
        self._runs: dict[str, _Run] = {}
        self._recent_task_ids: deque[str] = deque(maxlen=1000)
        # Messages let through to an existing task whose execute() has not begun.
        self._claims: dict[str, object] = {}

    @property
    def rejects_attachments(self) -> bool:
        """Whether the adapter cannot read raw and url parts."""
        return self._adapter._rejects_attachments

    def has_run(self, task_id: str) -> bool:
        """Whether this process runs the task, or did in one of its 1000 newest runs."""
        return task_id in self._runs or task_id in self._recent_task_ids

    def claim(self, task_id: str) -> object | None:
        """Reserve the task's next run; None if it is reserved or still running."""
        if task_id in self._claims or task_id in self._runs:
            return None
        self._claims[task_id] = claim = object()
        return claim

    def unclaim(self, task_id: str, claim: object) -> None:
        """Give a reservation back, unless its run has begun and ended it."""
        if self._claims.get(task_id) is claim:
            del self._claims[task_id]

    def _notify(self, event: str, *args) -> None:
        if self._observer is None:
            return
        try:
            getattr(self._observer, event)(*args)
        except Exception:
            logger.debug("Task observer %s failed", event, exc_info=True)

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Execute the adapter and emit A2A events to the queue.

        Called by DefaultRequestHandler for each incoming message/send
        or message/stream request. Each call runs in its own asyncio task.

        Args:
            context: Request context with user input, task_id, context_id.
            event_queue: Queue for publishing A2A lifecycle events.
        """
        run = _Run(asyncio.Event(), asyncio.current_task())
        self._runs[context.task_id] = run
        self._recent_task_ids.append(context.task_id)
        self._claims.pop(context.task_id, None)
        try:
            await self._execute(context, event_queue, run)
        finally:
            run.finished.set()
            try:
                cancelling = self._cancelling.get(context.task_id)
                if cancelling is not None:
                    await asyncio.shield(cancelling)
            finally:
                # Also on a second cancellation (e.g. shutdown) during the
                # wait; cancel() then releases again, which is harmless.
                if self._runs.get(context.task_id) is run:
                    del self._runs[context.task_id]
                self._release(context.task_id)

    def _client_error(self, prefix: str, task_id: str, e: Exception) -> str:
        """The failure text sent to the client.

        Exception text can hold URLs, paths, tokens or tool output, so it
        stays in the server log unless the adapter marked it safe or the
        operator opted in. The task id lets a person find the log line.
        """
        if self._expose_error_details or isinstance(e, UserFacingError):
            return f"{prefix}: {e}"
        return f"{prefix} (task {task_id}). Details are in the server log."

    def _release(self, task_id: str) -> None:
        """Let the adapter forget the task's cancel markers."""
        try:
            self._adapter._release_task(task_id)
        except Exception:
            logger.debug("Adapter _release_task failed for task %s", task_id, exc_info=True)

    def _cancel_owns(self, task_id: str, run: _Run) -> bool:
        """Whether execute() must leave the terminal state alone.

        True while a cancel is in progress (cancel() sends the terminal
        state) or once a terminal state was already enqueued.
        """
        return task_id in self._cancelling or run.terminal

    @staticmethod
    async def _send_terminal(
        run: _Run, send: Awaitable[None], on_sent: Callable[[], None] | None = None
    ) -> None:
        """Enqueue a terminal state, even if the caller is cancelled.

        ``run.terminal`` is set before the first await, so a concurrent
        cancel() defers to this state. If the caller is cancelled while the
        enqueue is blocked (e.g. on a full queue), the enqueue keeps going
        and is awaited, bounded, before the cancellation propagates: the
        SDK closes the queue once execute() returns. ``on_sent`` runs once
        the state was enqueued, also on that cancelled path.
        """
        run.terminal = True
        enqueue = asyncio.ensure_future(send)
        try:
            await asyncio.shield(enqueue)
        except asyncio.CancelledError:
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(enqueue), _CANCEL_SETTLE_TIMEOUT)
            if on_sent and enqueue.done() and not enqueue.cancelled() and not enqueue.exception():
                on_sent()
            raise
        except Exception:
            # Nothing was enqueued: let the caller report the failure.
            run.terminal = False
            raise
        if on_sent:
            on_sent()

    async def _execute(self, context: RequestContext, event_queue: EventQueue, run: _Run) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)

        try:
            user_input = context.get_user_input()
            if not user_input and not has_attachments(context):
                logger.warning("Empty user input for task %s", context.task_id)

            # The SDK updates its task object in place as this run's events
            # are processed (start_work() makes it working and clears the
            # status message), so the adapter gets a copy: on a reply it sees
            # the task as it was, e.g. input-required, also after awaiting.
            if isinstance(context.current_task, Task):
                snapshot = Task()
                snapshot.CopyFrom(context.current_task)
                context.current_task = snapshot
            # A follow-up message to an existing task must not replace it;
            # the SDK rejects that with an error log.
            if context.current_task is None:
                await event_queue.enqueue_event(
                    Task(
                        id=context.task_id,
                        context_id=context.context_id,
                        status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                        # The SDK adds every later message, but not this one.
                        history=_first_history(context.message),
                    )
                )
            self._notify("task_submitted", context.task_id, context.context_id, user_input)
            await updater.start_work()
            self._notify("task_working", context.task_id, context.context_id)

            # The server refuses these before; this is for other request handlers.
            if self.rejects_attachments and has_attachments(context):
                raise UserFacingError(NO_ATTACHMENTS)

            if self._adapter.supports_streaming():
                await self._execute_streaming(updater, user_input, context, run)
            else:
                await self._execute_invoke(updater, user_input, context, run)

        except CancelledByAdapterError:
            # cancel() already emitted terminal canceled state.
            # Do NOT emit failed — just exit silently.
            logger.info("Task %s canceled by adapter", context.task_id)
        except Exception as e:
            if self._cancel_owns(context.task_id, run):
                # cancel() sends (or sent) the terminal state.
                logger.info(
                    "Task %s raised during cancel; ignored, cancel in progress: %s",
                    context.task_id,
                    e,
                )
                return
            logger.error(
                "Adapter execution failed for task %s: %s",
                context.task_id,
                e,
                exc_info=True,
                extra={"a2a_activity_reported": self._observer is not None},
            )
            error = f"{type(e).__name__}: {e}"
            error_msg = updater.new_agent_message(
                [Part(text=self._client_error("Agent execution failed", context.task_id, e))]
            )
            await self._send_final_state(
                context,
                run,
                updater.failed(message=error_msg),
                lambda: self._notify("task_failed", context.task_id, context.context_id, error),
                failure=error,
            )

    def _drop_late_result(self, context: RequestContext, run: _Run) -> bool:
        if not self._cancel_owns(context.task_id, run):
            return False
        logger.info("Task %s: result dropped, task is being canceled", context.task_id)
        return True

    @staticmethod
    def _is_empty_chunk(chunk: str | Part) -> bool:
        """Check if a chunk carries no meaningful content.

        That is empty text, and a Part where no ``oneof content`` variant was
        set at all (e.g. ``Part()``), which serializes to ``{}`` on the wire.
        """
        if isinstance(chunk, str):
            return chunk == ""
        if isinstance(chunk, Part):
            try:
                if not chunk.HasField("content"):
                    return True
            except ValueError:
                pass
            variant = chunk.WhichOneof("content")
            if variant == "text":
                return chunk.text == ""
            return variant is None
        return False

    @staticmethod
    def _to_parts(chunk: str | Part) -> list[Part]:
        """Convert a str or Part to a list[Part]."""
        if isinstance(chunk, str):
            return [Part(text=chunk)]
        elif isinstance(chunk, Part):
            return [chunk]
        else:
            raise TypeError(f"Unexpected type {type(chunk).__name__}. Expected str or Part.")

    @staticmethod
    async def _send_progress(updater: TaskUpdater, text: str) -> None:
        """Send a message that was not the agent's last; the SDK keeps it in the history."""
        if text.strip():
            await updater.start_work(message=updater.new_agent_message([Part(text=text)]))

    async def _execute_invoke(
        self,
        updater: TaskUpdater,
        user_input: str,
        context: RequestContext,
        run: _Run,
    ) -> None:
        """Non-streaming execution: invoke() -> single artifact -> complete.

        Of several ``AgentMessages`` only the last is the artifact; the others
        are sent before it as working status messages. Their files follow it.
        Handles both text-only (str) and multimodal (list[Part]) responses.
        A result that arrives while the task is being canceled is dropped.
        """
        result = await self._adapter.invoke(user_input, context.context_id, context=context)
        if self._drop_late_result(context, run):
            return
        if isinstance(result, InputRequired):
            await self._send_input_required(updater, result, context, run)
            return

        files: tuple[Part, ...] = ()
        if isinstance(result, AgentMessages):
            files = result.files
            blank = "" if files else str(result)
            *progress, result = [m for m in result.messages if m.strip()] or [blank]
            for message in progress:
                await self._send_progress(updater, message)
                if self._drop_late_result(context, run):
                    return

        # Type detection: str (backward compatible) or list[Part] (multimodal)
        if isinstance(result, str):
            parts = [*self._to_parts(result), *files]
            response_text = self._extract_text_from_parts(parts) if files else result
        elif isinstance(result, list):
            parts = result
            response_text = self._extract_text_from_parts(parts)
        else:
            raise TypeError(
                f"Adapter invoke() returned unexpected type {type(result).__name__}. "
                f"Expected str, list[Part] or InputRequired."
            )

        # Match the streaming path, which skips empty parts.
        parts = [p for p in parts if not self._is_empty_chunk(p)]
        dropped: Counter[str] = Counter()
        parts = _drop_unaccepted(parts, _accepted_output_modes(context), dropped)
        _log_dropped(context.task_id, dropped)
        if dropped and not parts:
            raise UserFacingError(_NO_ACCEPTED_PARTS)
        if parts:
            await updater.add_artifact(parts, name="response")
        if self._drop_late_result(context, run):
            return

        message = updater.new_agent_message([Part(text=response_text or "[Empty response]")])
        await self._send_terminal(
            run,
            updater.complete(message=message),
            lambda: self._notify(
                "task_completed", context.task_id, context.context_id, response_text, None
            ),
        )

    def _extract_text_from_parts(self, parts: list[Part]) -> str:
        """Extract text content from multimodal parts for completion message.

        Args:
            parts: List of Part objects (may contain text, file, or data parts).

        Returns:
            Concatenated text from all text parts, or a placeholder
            if no text parts are found.
        """
        texts = []
        for part in parts:
            if part.text:
                texts.append(part.text)
        return " ".join(texts) if texts else "[Non-text response]"

    async def _execute_streaming(
        self,
        updater: TaskUpdater,
        user_input: str,
        context: RequestContext,
        run: _Run,
    ) -> None:
        """Streaming execution: stream() -> incremental artifacts -> complete.

        Handles both text chunks (str) and multimodal chunks (Part). Each is
        sent when it arrives; empty text chunks are silently dropped.

        When the agent begins its next message (``AgentMessages``), the text so
        far was progress: it is sent as a working status message, and the new
        text replaces it in the same artifact (``append=False``). So the
        artifact ends up with the agent's last message only.

        One more piece with empty text and ``last_chunk=True`` closes the
        artifact when the stream ends, also when it raises. While the task is
        being canceled nothing more is sent, so the artifact is left open:
        no event may follow the canceled state.

        An ``InputRequired`` item ends the stream: nothing after it is read,
        the artifact is closed and the task ends in input-required.

        A part outside the client's acceptedOutputModes is dropped like an
        empty chunk, so it is never sent. A stream whose every non-empty
        chunk was dropped fails before any artifact event is sent.
        """
        chunks: list[str | Part] = []
        paused: InputRequired | None = None
        artifact_id = uuid.uuid4().hex
        modes = _accepted_output_modes(context)
        dropped: Counter[str] = Counter()

        async def send(chunk: str | Part, last: bool = False) -> None:
            await updater.add_artifact(
                self._to_parts(chunk),
                artifact_id=artifact_id,
                append=bool(chunks),
                last_chunk=last,
            )

        stream = self._adapter.stream(user_input, context.context_id, context=context)
        # Close the generator before returning, also when cancelled, so its
        # cleanup (e.g. killing and reaping a CLI) runs before cancel()
        # decides whether the run stopped, not later in a finalizer.
        closing = (
            contextlib.aclosing(stream) if hasattr(stream, "aclose") else contextlib.nullcontext()
        )
        try:
            async with closing:
                async for chunk in stream:
                    if self._cancel_owns(context.task_id, run):
                        # A stream that ignored the cancel: stop reading it
                        # (it is closed below) and send nothing more.
                        break
                    if isinstance(chunk, InputRequired):
                        paused = chunk
                        break
                    if self._is_empty_chunk(chunk):
                        continue
                    if not _chunk_accepted(chunk, modes):
                        dropped[_part_type(chunk) or "untyped"] += 1
                        continue

                    if isinstance(chunk, AgentMessages):
                        chunk = chunk.messages[-1]
                        if not chunk.strip():
                            continue  # must not replace a real result
                        if chunks:
                            await self._send_progress(updater, self._concatenate_chunks(chunks))
                            chunks.clear()  # the next piece replaces the artifact's text
                            if self._cancel_owns(context.task_id, run):
                                break
                    await send(chunk)
                    chunks.append(chunk)
        except CancelledByAdapterError:
            # cancel() already emitted the canceled state: send nothing more.
            raise
        except Exception:
            if chunks and not self._cancel_owns(context.task_id, run):
                await send("", last=True)
            raise
        finally:
            _log_dropped(context.task_id, dropped)

        if self._drop_late_result(context, run):
            return
        if paused is None and not chunks and dropped:
            raise UserFacingError(_NO_ACCEPTED_PARTS)
        if chunks:
            await send("", last=True)

        if self._drop_late_result(context, run):
            return
        if paused is not None:
            await self._send_input_required(updater, paused, context, run)
            return
        full_text = self._concatenate_chunks(chunks)
        message = updater.new_agent_message([Part(text=full_text)])
        await self._send_terminal(
            run,
            updater.complete(message=message),
            lambda: self._notify(
                "task_completed", context.task_id, context.context_id, full_text, len(chunks)
            ),
        )

    async def _send_input_required(
        self,
        updater: TaskUpdater,
        request: InputRequired,
        context: RequestContext,
        run: _Run,
    ) -> None:
        """End the run in input-required, with the adapter's message.

        Sent like a terminal state: it is the last event of this run (the SDK
        stops reading the queue there), so a cancel racing it defers to it.
        The task itself stays open for the client's reply; a cancel that
        arrives while this is being sent finds the task not yet cancelable
        and must be retried (a known, narrow window).
        """
        message = request.message
        items = [message] if isinstance(message, (str, Part)) else list(message)
        parts = [p for item in items for p in self._to_parts(item) if not self._is_empty_chunk(p)]
        dropped: Counter[str] = Counter()
        parts = _drop_unaccepted(parts, _accepted_output_modes(context), dropped)
        _log_dropped(context.task_id, dropped)
        if not parts:
            parts = [Part(text="[Input required]")]
        text = self._extract_text_from_parts(parts)
        await self._send_terminal(
            run,
            updater.requires_input(
                message=updater.new_agent_message(parts, metadata=request.metadata)
            ),
            lambda: self._notify("task_input_required", context.task_id, context.context_id, text),
        )

    def _concatenate_chunks(self, chunks: list[str | Part]) -> str:
        """Concatenate text from streaming chunks for completion message.

        Args:
            chunks: List of chunks (str or Part objects)

        Returns:
            Concatenated text from all text chunks; "[Empty response]" when
            there were no chunks (as for an empty invoke() result), or
            "[Streamed non-text content]" when no chunk carried text.
        """
        if not chunks:
            return "[Empty response]"
        texts = []
        for chunk in chunks:
            if isinstance(chunk, str):
                texts.append(chunk)
            elif isinstance(chunk, Part) and chunk.text:
                texts.append(chunk.text)
        return "".join(texts) if texts else "[Streamed non-text content]"

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancel an ongoing execution.

        Called by DefaultRequestHandler when a tasks/cancel request arrives.
        Delegates to the adapter's cancel() method, then emits canceled state.
        The run is still going then: the SDK interrupts it when this returns.
        If adapter.cancel() raises, this interrupts the run itself and waits
        (up to ``_CANCEL_SETTLE_TIMEOUT``) for it to unwind. If it
        stopped (invoke() returned or raised, or the stream() generator was
        closed), the task is canceled and the error is only logged.
        Otherwise the work may still be running, so the task is not
        reported canceled: the executor sends a single failed state
        ("Cancel failed ...") and does not re-raise, so tasks/cancel
        returns that failed task instead of a JSON-RPC error. The decision
        and its enqueue finish even if this call is cancelled.

        An execute() that ends meanwhile waits until this returns, so the
        event queue is still open for the terminal state even when
        adapter.cancel() awaits. While a cancel is in progress, execute()
        sends no terminal state and no late artifact of its own. If the
        in-flight execute() had already sent one, this sends nothing; a
        cancel that arrives after execute() returned is not covered.

        A task waiting for input (no execute() in flight, state
        input-required or auth-required) is canceled at once and
        adapter.cancel() runs afterwards; see ``_cancel_idle``.

        Args:
            context: Request context for the task being canceled.
            event_queue: Queue for publishing the cancellation event.
        """
        if context.task_id not in self._runs and self._waits_for_client(context):
            await self._cancel_idle(context, event_queue)
            return
        # Registered before the first await, so execute() sees it.
        cancelling = asyncio.get_running_loop().create_future()
        self._cancelling[context.task_id] = cancelling
        # execute() drops its own result while this runs, so the decision
        # and its enqueue must finish even if this call is cancelled (e.g.
        # on a client disconnect): run them as a shielded task.
        decision = asyncio.ensure_future(self._cancel(context, event_queue))
        try:
            await asyncio.shield(decision)
        finally:
            if not decision.done():
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(decision), _CANCEL_SETTLE_TIMEOUT)
            if not decision.done():
                self._abandon(context.task_id, decision)
            if self._cancelling.get(context.task_id) is cancelling:
                del self._cancelling[context.task_id]
            cancelling.set_result(None)
            # With an execute() in flight, it releases once it has returned.
            if context.task_id not in self._runs:
                self._release(context.task_id)

    @staticmethod
    def _waits_for_client(context: RequestContext) -> bool:
        """Whether the task's last run ended waiting for the client.

        Only then is it safe to cancel before adapter.cancel(): a run that
        just sent completed or failed may not be stored yet, and canceled
        must not overwrite it.
        """
        task = getattr(context, "current_task", None)
        state = getattr(getattr(task, "status", None), "state", None)
        return state in (TaskState.TASK_STATE_INPUT_REQUIRED, TaskState.TASK_STATE_AUTH_REQUIRED)

    async def _cancel_idle(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancel a task that waits for the client, with no execute() in flight.

        The canceled state makes the task's idle producer in the SDK close its
        queues, and the SDK interrupts that producer when this returns. One
        interrupted in the middle of closing never ends, and its task stays in
        memory. So the state is enqueued before anything here awaits
        (TaskUpdater only suspends to put the event). adapter.cancel() then
        runs for cleanup; with nothing of ours running, the task is canceled
        whatever it does, so its errors are only logged.
        """
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        try:
            try:
                await updater.cancel()
            except Exception as e:
                self._notify(
                    "task_failed", context.task_id, context.context_id, f"{type(e).__name__}: {e}"
                )
                raise
            self._notify("task_canceled", context.task_id, context.context_id)
        finally:
            try:
                await self._adapter.cancel(context=context)
            except Exception as e:
                logger.warning(
                    "Adapter cancel() raised for idle task %s; it is canceled anyway: %s",
                    context.task_id,
                    e,
                )
            self._release(context.task_id)

    def _abandon(self, task_id: str, decision: asyncio.Future[None]) -> None:
        """Stop waiting for a cancel decision that outlasted the bounded wait.

        The decision may still send its terminal state, so the run in
        flight must send none of its own from here on; the markers that
        adapter.cancel() may still queue are released when it finishes.
        """
        logger.warning("Cancel of task %s did not finish in time; left running", task_id)
        run = self._runs.get(task_id)
        if run is not None:
            run.terminal = True

        def done(future: asyncio.Future[None]) -> None:
            if not future.cancelled() and future.exception() is not None:
                logger.warning(
                    "Abandoned cancel of task %s failed: %s", task_id, future.exception()
                )
            self._release(task_id)

        decision.add_done_callback(done)

    async def _cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        run = self._runs.get(context.task_id)
        if run is not None and run.terminal:
            # execute() sent (or is sending) the terminal state; the run is
            # over. If that enqueue then fails or times out, no terminal
            # state is sent (a known, rare gap).
            logger.info("Task %s already reached a terminal state; not canceling", context.task_id)
            return

        try:
            await self._adapter.cancel(context=context)
        except Exception as e:
            # Not re-raised: the SDK would add a second, bare failed state
            # and hand the error to every stream subscriber.
            if await self._run_stopped(run):
                logger.warning(
                    "Adapter cancel() raised for task %s, but the run had already "
                    "stopped; reporting canceled: %s",
                    context.task_id,
                    e,
                )
            else:
                logger.warning(
                    "Adapter cancel() raised for task %s and the run is still going; "
                    "marking it failed: %s",
                    context.task_id,
                    e,
                    exc_info=True,
                )
                error = f"cancel failed: {type(e).__name__}: {e}"
                message = updater.new_agent_message(
                    [Part(text=self._client_error("Cancel failed", context.task_id, e))]
                )
                await self._send_final_state(
                    context,
                    run,
                    updater.failed(message=message),
                    lambda: self._notify("task_failed", context.task_id, context.context_id, error),
                    failure=error,
                )
                return

        await self._send_final_state(
            context,
            run,
            updater.cancel(),
            lambda: self._notify("task_canceled", context.task_id, context.context_id),
        )

    async def _send_final_state(
        self,
        context: RequestContext,
        run: _Run | None,
        send: Awaitable[None],
        on_sent: Callable[[], None],
        failure: str | None = None,
    ) -> None:
        """Send a state that nothing can recover from if its enqueue raises.

        The error then leaves execute() or cancel() and the SDK adds its own
        failed state. That one is the task's terminal state, so a run still
        going must send no other, and the observer hears failed (``failure``,
        or else the enqueue error) instead of what could not be sent. If the
        cancel() call was itself cancelled the SDK never sees the error, so
        no failed state follows that report (a known, rare gap).
        """
        # With no execute() in flight, nothing reads the flag.
        owner = run if run is not None else _Run(asyncio.Event())
        try:
            await self._send_terminal(owner, send, on_sent)
        except Exception as e:
            owner.terminal = True
            self._notify(
                "task_failed",
                context.task_id,
                context.context_id,
                failure or f"{type(e).__name__}: {e}",
            )
            raise

    @staticmethod
    async def _run_stopped(run: _Run | None) -> bool:
        """Interrupt the run and wait, bounded, for it to unwind; True if it did.

        The SDK interrupts it only when cancel() returns.

        No run means no execute() is in flight, so nothing of ours runs.
        """
        if run is None:
            return True
        if not run.finished.is_set():
            run.task.cancel()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(run.finished.wait(), _CANCEL_SETTLE_TIMEOUT)
        return run.finished.is_set()
