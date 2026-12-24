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


class ScriptedRpc:
    """Runs one prompt per message; what the message starts with picks how it ends."""

    def __init__(self, module, sent: list[str]) -> None:
        self.names = "Omp" if module is omp else "Pi"
        self.module = module
        self.sent = sent
        self.is_running = False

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
        if text.startswith("error"):  # the agent reports it and keeps running
            raise self.error("RpcError", "provider error")
        if text.startswith("exit"):  # the answer is complete, then the agent exits
            self.is_running = False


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
    elif text.startswith(("timeout", "crash", "error")):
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
        patch.setattr(adapter._rpc, "close", AsyncMock(side_effect=OSError("close failed")))
        with pytest.raises(OSError, match="close failed"):
            await stream.__anext__()
    await run(adapter, "second")
    assert sent == ["crash", _STOPPED_NOTE + "second"]


async def test_no_note_after_a_finished_answer(adapter, sent):
    for text in ("exit", "second"):
        await run(adapter, text)
    assert sent == ["exit", "second"]


async def test_no_note_after_an_error_that_did_not_stop_the_agent(adapter, sent):
    for text in ("error", "second"):
        await run(adapter, text)
    assert sent == ["error", "second"]


async def test_a_slash_command_stays_as_it_is_and_the_note_waits(adapter, sent):
    for text in ("cancel", "/compact", " /model x", "second"):
        await run(adapter, text)
    assert sent == ["cancel", "/compact", " /model x", _STOPPED_NOTE + "second"]


async def test_a_second_stopped_message_gives_one_note(adapter, sent):
    for text in ("cancel 1", "cancel 2", "second", "third"):
        await run(adapter, text)
    assert sent == ["cancel 1", _STOPPED_NOTE + "cancel 2", _STOPPED_NOTE + "second", "third"]


async def test_the_note_is_kept_until_an_answer_was_finished(adapter, sent):
    for text in ("cancel", "error", "second", "third"):
        await run(adapter, text)
    assert sent == ["cancel", _STOPPED_NOTE + "error", _STOPPED_NOTE + "second", "third"]


async def test_a_message_with_an_image_carries_the_note(adapter, sent, monkeypatch):
    from a2a.types import Message, Part

    monkeypatch.setattr(
        _image_input,
        "extract_image_input",
        lambda *_: _image_input.ImageInput((_image_input.InlineImage(b"x", "image/png"),)),
    )
    await run(adapter, "cancel")
    parts = [Part(text="look"), Part(raw=b"x", media_type="image/png")]
    context = SimpleNamespace(task_id="image", message=Message(parts=parts))
    assert await adapter.invoke("look", context_id="ctx", context=context) == "text"
    assert sent == ["cancel", _STOPPED_NOTE + "look"]
