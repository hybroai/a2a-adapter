"""A suspended consumer must not hold later image requests hostage."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from a2a.types import Message, Part

from a2a_adapter import OmpAdapter, PiAdapter, _image_input
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations.omp import OmpRpcError
from a2a_adapter.integrations.pi import PiRpcError
from tests.process_helpers import only_conversation


def _request(task):
    part = Part(raw=b"never decode while queued", media_type="image/png")
    return SimpleNamespace(task_id=task, message=Message(parts=[part]))


@pytest.fixture(params=[OmpAdapter, PiAdapter])
async def adapter(request, tmp_path):
    async def prompt(text):
        yield "first"
        yield "last"

    rpc = SimpleNamespace(
        is_running=True,
        removed_request=False,
        run_started=True,
        start=AsyncMock(),
        close=AsyncMock(),
        prompt=prompt,
        remove_unanswered_requests=AsyncMock(return_value=False),
    )
    async with request.param(
        str(tmp_path), cli_args=["--no-extensions"], image_input=True, _rpc_factory=lambda: rpc
    ) as instance:
        yield instance


@pytest.mark.parametrize("rpc_error", [False, True])
async def test_close_interrupts_model_check_without_reporting_a_capability_error(
    adapter, monkeypatch, rpc_error
):
    checking, stopped = asyncio.Event(), asyncio.Event()
    rpc = adapter._rpc_factory()
    error_type = PiRpcError if isinstance(adapter, PiAdapter) else OmpRpcError

    async def state(*args, **kwargs):
        checking.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            if rpc_error:
                raise error_type("closed during get_state") from None
            raise
        finally:
            stopped.set()

    rpc.request = state
    rpc.prompt = AsyncMock()
    monkeypatch.setattr(
        _image_input,
        "extract_image_input",
        lambda *_, **__: _image_input.ImageInput((_image_input.InlineImage(b"test", "image/png"),)),
    )
    async with asyncio.timeout(3):
        pending = asyncio.create_task(adapter.invoke("", context=_request("checking")))
        await checking.wait()
        await adapter.close()
        assert stopped.is_set()
        with pytest.raises(RuntimeError, match="closed") as error:
            await pending
        assert not isinstance(error.value, UserFacingError)
        rpc.prompt.assert_not_called()


async def test_duck_typed_message_cannot_hide_slash_command(adapter):
    ctx = _request("slash")
    ctx.message = SimpleNamespace(parts=[Part(text=" /new"), *ctx.message.parts])
    with pytest.raises(UserFacingError, match="slash"):
        await adapter.invoke("safe-looking separate text", context=ctx)


async def test_waiters_finish_independently_of_suspended_stream(adapter):
    stream = adapter.stream("text", "ctx")
    async with asyncio.timeout(3):
        assert await anext(stream) == "first"
        try:
            ctx = _request("queued")
            pending = asyncio.create_task(adapter.invoke("", "ctx", context=ctx))
            await asyncio.sleep(0)
            await adapter.cancel(context=ctx)
            with pytest.raises(CancelledByAdapterError):
                await pending
            adapter.timeout = 0.05
            with pytest.raises(AgentTimeoutError):
                await adapter.invoke("", "ctx", context=_request("expire"))
            assert await anext(stream) == "last"
        finally:
            await stream.aclose()


async def test_second_cancel_cannot_release_slot_while_decoder_runs(adapter, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def blocked(*args, **_):
        entered.set()
        assert release.wait(3)
        return _image_input.ImageInput((_image_input.InlineImage(b"test", "image/png"),))

    monkeypatch.setattr(_image_input, "extract_image_input", blocked)
    ctx = _request("decoding")
    task = asyncio.create_task(adapter.invoke("", context=ctx))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        await adapter.cancel(context=ctx)
        await asyncio.sleep(0)
        task.cancel()
        closing = asyncio.create_task(adapter.close())
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(closing), 0.05)
    finally:
        release.set()
    await closing
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_close_joins_decoder_and_prevents_dispatch(adapter, monkeypatch):
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def blocked(*args, **_):
        entered.set()
        assert release.wait(3)
        finished.set()
        return _image_input.ImageInput((_image_input.InlineImage(b"test", "image/png"),))

    monkeypatch.setattr(_image_input, "extract_image_input", blocked)
    task = asyncio.create_task(adapter.invoke("", context=_request("decoding")))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        closing = asyncio.create_task(adapter.close())
        await asyncio.sleep(0)
        assert not closing.done()
    finally:
        release.set()
    await closing
    assert finished.is_set()
    with pytest.raises(RuntimeError, match="closed"):
        await task
    assert only_conversation(adapter)._rpc is None
