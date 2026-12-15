"""Late subprocess returns must be killed when image startup times out."""

import asyncio
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from a2a.types import Message, Part
from PIL import Image

from a2a_adapter.exceptions import AgentTimeoutError
from a2a_adapter.integrations.omp import OmpAdapter, OmpRpcProcess
from a2a_adapter.integrations.pi import PiAdapter, PiRpcProcess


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
    assert adapter._rpc is None
    assert adapter._cancelled_tasks == set()
