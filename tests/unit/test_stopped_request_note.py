"""pi and omp are told when their previous request was stopped.

Both start again on the saved session after a cancel, a timeout or a crash. The
stopped request is still in it without an answer, so they would answer it again.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from a2a_adapter import OmpAdapter, PiAdapter, _image_input
from a2a_adapter.base_adapter import _STOPPED_NOTE
from a2a_adapter.exceptions import CancelledByAdapterError
from a2a_adapter.integrations import omp, pi
from tests.process_helpers import only_conversation


class ScriptedRpc:
    """Runs one prompt per message; what the message starts with picks how it ends."""

    def __init__(self, module, sent: list[str]) -> None:
        self.names = "Omp" if module is omp else "Pi"
        self.module = module
        self.sent = sent
        self.is_running = False
        self.removed_request = self.run_started = False

    def error(self, name: str, *args, **kwargs) -> Exception:
        return getattr(self.module, self.names + name)(*args, **kwargs)

    async def start(self) -> None:
        self.is_running = True

    async def close(self) -> None:
        self.is_running = False

    abort = close

    async def request(self, *args, **kwargs):
        return {"data": {"model": {"input": ["text", "image"]}}}

    async def prompt(self, message: str, **kwargs):
        self.sent.append(message)
        text = message.removeprefix(_STOPPED_NOTE)
        self.run_started = not text.startswith("refused")
        try:
            yield "text"
        except (asyncio.CancelledError, GeneratorExit):
            self.is_running = False  # the real process is killed when its turn is closed
            raise
        if text.startswith("cancel"):
            while self.is_running:
                await asyncio.sleep(0)
            raise self.error("TurnAbortedError", "aborted")
        if text.startswith("timeout"):
            self.is_running = False
            raise self.error("TurnTimeoutError", "timed out")
        if text.startswith("crash"):
            self.is_running = False
            raise self.error("ProcessLostError", "exited", accepted=True)
        if text.startswith("refused"):  # never accepted; the agent keeps running
            raise self.error("CommandError", "rejected")
        if text.startswith("exit"):  # the answer is complete, then the agent exits
            self.is_running = False


class SlowClosingRpc(ScriptedRpc):
    """Its process ends when the test says so; like the real one, it closes once."""

    def __init__(self, module, processes: list) -> None:
        super().__init__(module, [])
        self.killed = False
        self.ready = asyncio.Event()
        self.may_end = asyncio.Event()
        self.closing: asyncio.Task | None = None
        processes.append(self)

    async def start(self) -> None:
        try:
            await self.ready.wait()
        except asyncio.CancelledError:
            await self.close()
            raise
        self.is_running = True

    async def close(self) -> None:
        if self.closing is None:
            self.is_running = False
            self.closing = asyncio.create_task(self.may_end.wait())
        await asyncio.shield(self.closing)

    def kill_now(self) -> None:
        self.killed = True

    async def prompt(self, message: str, **kwargs):
        try:
            yield "text"
            if message == "slow":
                await asyncio.Future()
        except (asyncio.CancelledError, GeneratorExit):
            await self.close()
            raise


@pytest.fixture
def sent() -> list[str]:
    return []


@pytest.fixture(params=[(OmpAdapter, omp), (PiAdapter, pi)], ids=["omp", "pi"])
async def adapter(request, tmp_path, sent):
    cls, module = request.param
    async with cls(
        str(tmp_path),
        cli_args=["--no-extensions"],
        image_input=True,
        _rpc_factory=lambda: ScriptedRpc(module, sent),
    ) as instance:
        yield instance


async def run(adapter, text: str) -> None:
    """Send *text*; one that says so is canceled after its first chunk or fails."""
    context = MagicMock(task_id=f"task-{text}", message=None)
    stream = adapter.stream(text, context_id="ctx", context=context)
    assert await stream.__anext__() == "text"
    if text.startswith("cancel"):
        await adapter.cancel(context=context)
        with pytest.raises(CancelledByAdapterError):
            await stream.__anext__()
    elif text.startswith(("timeout", "crash", "refused")):
        with pytest.raises(RuntimeError):
            await stream.__anext__()
    else:
        assert [chunk async for chunk in stream] == []


@pytest.mark.parametrize("ending", ["cancel", "timeout", "crash"])
async def test_only_the_next_message_carries_the_note(adapter, sent, ending):
    for text in ("first", ending, "second", "third"):
        await run(adapter, text)
    assert sent == ["first", ending, _STOPPED_NOTE + "second", "third"]


async def test_a_closed_stream_counts_as_stopped(adapter, sent):
    stream = adapter.stream("first", context_id="ctx")
    await stream.__anext__()
    await stream.aclose()
    await run(adapter, "second")
    assert sent == ["first", _STOPPED_NOTE + "second"]


async def test_a_queued_message_carries_the_note(adapter, sent):
    context = MagicMock(task_id="first", message=None)
    stream = adapter.stream("cancel", context_id="ctx", context=context)
    await stream.__anext__()
    queued = asyncio.create_task(run(adapter, "second"))
    await asyncio.sleep(0)  # it now waits for the turn of the first one
    await adapter.cancel(context=context)
    with pytest.raises(CancelledByAdapterError):
        await stream.__anext__()
    await queued
    assert sent == ["cancel", _STOPPED_NOTE + "second"]


async def test_a_failed_cleanup_does_not_lose_the_note(adapter, sent, monkeypatch):
    stream = adapter.stream("crash", context_id="ctx")
    await stream.__anext__()
    with monkeypatch.context() as patch:
        patch.setattr(
            only_conversation(adapter)._rpc, "close", AsyncMock(side_effect=OSError("close failed"))
        )
        with pytest.raises(OSError, match="close failed"):
            await stream.__anext__()
    assert only_conversation(adapter)._rpc is None  # kept, its error would fail every later message
    await run(adapter, "second")
    assert sent == ["crash", _STOPPED_NOTE + "second"]


async def test_no_note_after_a_finished_answer(adapter, sent):
    for text in ("exit", "second"):
        await run(adapter, text)
    assert sent == ["exit", "second"]


async def test_no_note_after_a_message_that_the_agent_refused(adapter, sent):
    for text in ("refused", "second"):
        await run(adapter, text)
    assert sent == ["refused", "second"]


async def test_a_slash_command_stays_as_it_is_and_the_note_waits(adapter, sent):
    for text in ("cancel", "/compact", " /model x", "second"):
        await run(adapter, text)
    assert sent == ["cancel", "/compact", " /model x", _STOPPED_NOTE + "second"]


async def test_a_second_stopped_message_gives_one_note(adapter, sent):
    for text in ("cancel 1", "cancel 2", "second", "third"):
        await run(adapter, text)
    assert sent == ["cancel 1", _STOPPED_NOTE + "cancel 2", _STOPPED_NOTE + "second", "third"]


async def test_the_note_is_kept_until_an_answer_was_finished(adapter, sent):
    for text in ("cancel", "refused", "second", "third"):
        await run(adapter, text)
    assert sent == ["cancel", _STOPPED_NOTE + "refused", _STOPPED_NOTE + "second", "third"]


async def test_a_message_with_an_image_carries_the_note(adapter, sent, monkeypatch):
    from a2a.types import Message, Part

    monkeypatch.setattr(
        _image_input,
        "extract_image_input",
        lambda *_, **__: _image_input.ImageInput((_image_input.InlineImage(b"x", "image/png"),)),
    )
    await run(adapter, "cancel")
    parts = [Part(text="look"), Part(raw=b"x", media_type="image/png")]
    context = SimpleNamespace(task_id="image", message=Message(parts=parts))
    assert await adapter.invoke("look", context_id="ctx", context=context) == "text"
    assert sent == ["cancel", _STOPPED_NOTE + "look"]


@pytest.fixture(params=[(OmpAdapter, omp), (PiAdapter, pi)], ids=["omp", "pi"])
async def slow_closing(request, tmp_path):
    """(adapter, the processes it made)"""
    cls, module = request.param
    processes: list[SlowClosingRpc] = []
    adapter = cls(str(tmp_path), _rpc_factory=lambda: SlowClosingRpc(module, processes))
    yield adapter, processes
    for process in processes:
        process.ready.set()
        process.may_end.set()
    async with asyncio.timeout(5):
        await adapter.close()


async def until(condition) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.001)


@pytest.mark.parametrize("then", ["message", "cancelled message", "kill"])
@pytest.mark.parametrize("when", ["startup", "turn"])
async def test_a_process_that_still_closes_is_not_forgotten(slow_closing, when, then):
    """Repeated cancels end a turn before its process: two processes would share a session."""
    adapter, processes = slow_closing
    stream = adapter.stream("slow", context_id="ctx")
    turn = asyncio.create_task(anext(stream))
    await until(lambda: processes)
    first = processes[0]
    if when == "turn":
        first.ready.set()
        await turn
        turn = asyncio.create_task(anext(stream))
    await asyncio.sleep(0.01)
    await until(lambda: turn.cancel() is False)
    assert first.closing is not None

    if then == "kill":
        adapter.kill_children_now()
        assert first.killed
        return
    if then == "cancelled message":
        cancelled = asyncio.create_task(adapter.invoke("never", context_id="ctx"))
        await asyncio.sleep(0.01)  # it now waits for the close
        cancelled.cancel()
        await asyncio.wait({cancelled}, timeout=5)
        assert cancelled.cancelled()
    reply = asyncio.create_task(adapter.invoke("next", context_id="ctx"))
    await asyncio.sleep(0.01)
    assert len(processes) == 1, "started next to a process that still closes"
    first.may_end.set()
    await until(lambda: len(processes) == 2)
    processes[1].ready.set()
    await until(reply.done)
    assert reply.result() == "text"


async def test_a_kill_reaches_a_starting_process(slow_closing):
    adapter, processes = slow_closing
    reply = asyncio.create_task(adapter.invoke("hi", context_id="ctx"))
    await until(lambda: processes)
    adapter.kill_children_now()
    assert processes[0].killed
    processes[0].ready.set()
    await asyncio.wait({reply}, timeout=5)


async def answered(adapter, processes) -> SlowClosingRpc:
    """The adapter has answered one message; returns its process."""
    reply = asyncio.create_task(adapter.invoke("hi", context_id="ctx"))
    await until(lambda: processes)
    processes[0].ready.set()
    await until(reply.done)
    return processes[0]


async def test_a_kill_reaches_a_process_that_the_adapter_closes(slow_closing):
    """A second Ctrl+C during the shutdown."""
    adapter, processes = slow_closing
    process = await answered(adapter, processes)
    closing = asyncio.create_task(adapter.close())
    await until(lambda: process.closing is not None)
    adapter.kill_children_now()
    assert process.killed
    process.may_end.set()
    await until(closing.done)


async def test_close_while_a_dead_process_closes_starts_no_new_one(slow_closing):
    adapter, processes = slow_closing
    process = await answered(adapter, processes)
    process.is_running = False  # the agent died
    reply = asyncio.create_task(adapter.invoke("next", context_id="ctx"))
    await until(lambda: process.closing is not None)
    closing = asyncio.create_task(adapter.close())
    await asyncio.sleep(0.01)
    process.may_end.set()
    await until(lambda: closing.done() and reply.done())
    with pytest.raises(RuntimeError, match="closed"):
        reply.result()
    assert len(processes) == 1
