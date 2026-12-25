"""Late subprocess returns must be killed when image startup times out."""

import asyncio
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from a2a.types import Message, Part
from PIL import Image

from a2a_adapter.base_adapter import _spawn_owned
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError
from a2a_adapter.integrations.omp import OmpAdapter, OmpRpcProcess
from a2a_adapter.integrations.pi import PiAdapter, PiRpcProcess
from tests.process_helpers import only_conversation


def _png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (2, 2), "red").save(buffer, format="PNG")
    return buffer.getvalue()


def _ctx():
    return SimpleNamespace(
        task_id="task",
        message=Message(parts=[Part(raw=_png(), media_type="image/png")]),
    )


class _LateProcess:
    def __init__(self) -> None:
        self.pid = 999999
        self.returncode: int | None = None
        self.killed = False

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return -9


async def test_repeated_cancel_cannot_abandon_late_spawn_or_reap():
    spawning, spawned = asyncio.Event(), asyncio.Event()
    waiting, release = asyncio.Event(), asyncio.Event()
    process = _LateProcess()
    reaped = False

    async def spawn(*args, **kwargs):
        spawning.set()
        await spawned.wait()
        return process

    async def wait():
        nonlocal reaped
        waiting.set()
        await release.wait()
        reaped = True
        return -9

    process.wait = wait
    async with asyncio.timeout(3):
        owner = asyncio.create_task(_spawn_owned(spawn))
        await spawning.wait()
        owner.cancel()
        await asyncio.sleep(0)  # now joining the pending spawn
        owner.cancel()
        await asyncio.sleep(0)
        spawned.set()
        await waiting.wait()
        assert process.killed
        owner.cancel()
        await asyncio.sleep(0)
        assert not owner.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await owner
        assert reaped


@pytest.mark.parametrize("adapter_type, module", [(PiAdapter, "pi"), (OmpAdapter, "omp")])
@pytest.mark.parametrize("stop", ["cancel", "close"])
async def test_stop_joins_inflight_image_startup(tmp_path, adapter_type, module, stop):
    ctx = _ctx()
    entered, release = asyncio.Event(), asyncio.Event()
    process = _LateProcess()

    async def spawn(*args, **kwargs):
        entered.set()
        await release.wait()
        return process

    adapter = adapter_type(
        str(tmp_path),
        image_input=True,
        cli_args=["--no-extensions"],
        session_dir=str(tmp_path / "sessions"),
    )

    async def stop_turn():
        if stop == "cancel":
            await adapter.cancel(context=ctx)
        else:
            await adapter.close()

    target = f"a2a_adapter.integrations.{module}.create_subprocess_exec"
    with patch(target, side_effect=spawn):
        async with asyncio.timeout(3), adapter:
            turn = asyncio.create_task(adapter.invoke("", context=ctx))
            await entered.wait()
            check = only_conversation(adapter)._checking_request
            assert check is not None
            first = asyncio.create_task(stop_turn())
            await asyncio.sleep(0)
            second = asyncio.create_task(stop_turn())
            await asyncio.sleep(0)
            try:
                assert check.cancelling() == 1
                assert not first.done() and not second.done()
            finally:
                release.set()
            await asyncio.gather(first, second)
            assert process.killed
            error = CancelledByAdapterError if stop == "cancel" else RuntimeError
            with pytest.raises(error, match="cancelled" if stop == "cancel" else "closed"):
                await turn
            assert not adapter._cancelled_tasks and only_conversation(adapter)._rpc is None


@pytest.mark.parametrize("kind", ["pi", "omp"])
async def test_late_spawn_is_killed_when_image_start_times_out(tmp_path, kind):
    if kind == "pi":
        rpc = PiRpcProcess(
            command=["pi"],
            working_dir=str(tmp_path),
            session_id="session-1",
            session_dir=str(tmp_path / "sessions"),
            timeout=1,
            startup_timeout=1,
            image_mode=True,
        )
        adapter = PiAdapter(
            working_dir=str(tmp_path),
            cli_args=["--no-extensions"],
            image_input=True,
            timeout=0.05,
            _rpc_factory=lambda: rpc,
        )
        target = "a2a_adapter.integrations.pi.create_subprocess_exec"
    else:
        rpc = OmpRpcProcess(
            command=["omp"],
            working_dir=str(tmp_path),
            session_dir=str(tmp_path / "sessions"),
            timeout=1,
            startup_timeout=1,
            image_mode=True,
        )
        adapter = OmpAdapter(
            working_dir=str(tmp_path),
            cli_args=["--no-extensions"],
            image_input=True,
            timeout=0.05,
            _rpc_factory=lambda: rpc,
        )
        target = "a2a_adapter.integrations.omp.create_subprocess_exec"

    entered, release = asyncio.Event(), asyncio.Event()
    process = _LateProcess()

    async def slow_spawn(*args, **kwargs):
        entered.set()
        await release.wait()
        return process

    with patch(target, side_effect=slow_spawn):
        async with asyncio.timeout(3):
            task = asyncio.create_task(adapter.invoke("", context_id="c", context=_ctx()))
            await entered.wait()
            await asyncio.sleep(0.1)
            release.set()
            with pytest.raises(AgentTimeoutError):
                await task

    assert process.killed and process.returncode == -9
    assert only_conversation(adapter)._rpc is None
    assert adapter._cancelled_tasks == set()
