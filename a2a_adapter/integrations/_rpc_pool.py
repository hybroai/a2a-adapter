"""The conversations of the Pi and omp adapters: one agent process and session each.

Lock order: a conversation's turn gate, then a place, then its startup lock. A
turn that holds a place never waits for a gate, and an idle close takes only the
startup lock.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from abc import abstractmethod
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from itertools import islice
from typing import Any
from uuid import uuid4

from ..base_adapter import BaseA2AAdapter

logger = logging.getLogger(__name__)


def digest_name(context_id: str | None) -> str:
    """The session name of a conversation; without a context a new one each time.

    A digest, so that two contexts never share a name and a context keeps its
    session after a restart without a stored list.
    """
    return "a2a-" + hashlib.sha256((context_id or uuid4().hex).encode()).hexdigest()[:32]


class RpcPoolAdapter(BaseA2AAdapter):
    """Give each A2A conversation its own object, and limit the processes they run.

    A conversation (``_PiConversation``, ``_OmpConversation``) owns one agent
    process and runs its turns one after the other. At most ``_MAX_RUNNING`` turns
    run at once; more wait. A process is idle when no turn holds its place: at most
    ``_MAX_IDLE`` stay open, each for ``_IDLE_SECONDS``. The next message starts a
    closed one again on the same session.
    """

    _MAX_RUNNING = 8
    _MAX_IDLE = 4
    _IDLE_SECONDS: float = 600

    def __init__(self) -> None:
        # Not super().__init__(): that sets up the one-process-per-message runtime.
        self._conversations: OrderedDict[str, Any] = OrderedDict()  # least recently used first
        self._tasks: dict[str, Any] = {}  # task id -> the conversation it runs or waits in
        self._cancelled_tasks: set[str] = set()
        self._places = asyncio.Semaphore(self._MAX_RUNNING)
        self._idle: dict[Any, asyncio.TimerHandle] = {}  # oldest first
        self._closers: set[asyncio.Task[None]] = set()
        self._closed = False

    @abstractmethod
    def _conversation_name(self, context_id: str | None) -> str:
        """The session a message of *context_id* belongs to."""

    @abstractmethod
    def _new_conversation(self, name: str) -> Any:
        """The object that runs the turns of session *name*."""

    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs: Any) -> str:
        chunks = [chunk async for chunk in self.stream(user_input, context_id=context_id, **kwargs)]
        return "".join(chunks)

    async def stream(
        self, user_input: str, context_id: str | None = None, **kwargs: Any
    ) -> AsyncIterator[str]:
        context = kwargs.get("context")
        conversation = self._enter(context_id)
        conversation.turns += 1
        if context:
            self._tasks[context.task_id] = conversation
        self._forget_old_conversations()
        try:
            async with aclosing(conversation.stream(user_input, context_id, context)) as chunks:
                async for chunk in chunks:
                    yield chunk
        finally:
            conversation.turns -= 1
            if context:
                self._tasks.pop(context.task_id, None)

    def _enter(self, context_id: str | None) -> Any:
        """Find or make the conversation of a message; it is now the last one used."""
        if self._closed:
            raise RuntimeError(f"{type(self).__name__} is closed")
        name = self._conversation_name(context_id)
        if name not in self._conversations:
            self._conversations[name] = self._new_conversation(name)
        self._conversations.move_to_end(name)
        return self._conversations[name]

    def _forget_old_conversations(self) -> None:
        """Over the cap only the unanswered-request note is lost: the name finds the session."""
        excess = len(self._conversations) - self._MAX_SESSIONS
        if excess > 0:
            unused = (n for n, c in self._conversations.items() if not c.turns and c._rpc is None)
            for name in list(islice(unused, excess)):
                del self._conversations[name]

    async def cancel(self, context_id: str | None = None, **kwargs: Any) -> None:
        context = kwargs.get("context")
        if context is None:
            return
        conversation = self._tasks.get(context.task_id)
        if conversation is None:
            self._cancelled_tasks.add(context.task_id)
        else:
            await conversation.cancel(context.task_id)

    def _release_task(self, task_id: str) -> None:
        self._cancelled_tasks.discard(task_id)

    def kill_children_now(self) -> None:
        """SIGKILL every agent process, synchronously, and let no message start another.

        The server drains after Ctrl+C: without ``_closed``, each killed turn would
        free its place for a waiting message.
        """
        self._closed = True
        for conversation in self._conversations.values():
            conversation.kill_now()

    async def close(self) -> None:
        self._closed = True
        for conversation in list(self._idle):
            self._not_idle(conversation)
        results = await asyncio.gather(
            *(conversation.close() for conversation in self._conversations.values()),
            return_exceptions=True,
        )
        if self._closers:
            await asyncio.wait(self._closers)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    # ──── Places and idle processes ────

    @asynccontextmanager
    async def _place(self, conversation: Any) -> AsyncIterator[None]:
        """One of the places for running turns; entered by a turn that holds its gate."""
        async with self._places:
            self._not_idle(conversation)
            try:
                yield
            finally:
                if conversation._rpc is not None and not self._closed:
                    self._idle[conversation] = asyncio.get_running_loop().call_later(
                        self._IDLE_SECONDS, self._start_closing, conversation
                    )
                    for old in list(self._idle)[: -self._MAX_IDLE]:
                        self._start_closing(old)

    def _not_idle(self, conversation: Any) -> None:
        timer = self._idle.pop(conversation, None)
        if timer is not None:
            timer.cancel()

    def _start_closing(self, conversation: Any) -> None:
        closer = asyncio.create_task(self._close_idle(conversation))
        self._closers.add(closer)
        closer.add_done_callback(self._closers.discard)

    async def _close_idle(self, conversation: Any) -> None:
        if conversation not in self._idle:  # a message took it since
            return
        self._not_idle(conversation)  # so later turn ends do not close it a second time
        # A message that arrives now waits here, then starts a new process.
        async with conversation._startup_lock:
            if conversation._rpc is not None:
                try:
                    await conversation._close_rpc(conversation._rpc)
                except Exception:
                    logger.warning("Closing an idle agent process failed", exc_info=True)
        # A message cancelled during the close may have put it back.
        self._not_idle(conversation)
