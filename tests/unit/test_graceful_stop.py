"""``_stop_grace``: a CLI is asked to stop (SIGTERM) before its process tree is killed.

For a CLI that works in another process: only the CLI can stop the work there,
and a SIGKILL would leave it running. POSIX only, with real processes.
"""

import asyncio
import contextlib
import os
import signal
import sys
import time
from types import SimpleNamespace

import pytest

from a2a_adapter.base_adapter import BaseA2AAdapter, CommandResult, ParseResult
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError
from tests.process_helpers import cancel_and_wait, wait_dead

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX signals")

# Notes each SIGTERM in the log. `stop` is how long the CLI then needs to stop
# its work elsewhere; a second SIGTERM meanwhile ends it at once, as Node's
# default action does once OpenClaw has removed its handler.
_CLI = """
import os, signal, subprocess, sys, time
log, stop, child = sys.argv[1], float(sys.argv[2]), sys.argv[3] == "child"
def note(text):
    with open(log, "a") as file:
        file.write(text + "\\n")
def on_term(*_):
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    note("term")
    time.sleep(stop)
    note("stopped")
    os._exit(143)
signal.signal(signal.SIGTERM, on_term if stop >= 0 else signal.SIG_IGN)
pids = [os.getpid()]
if child:
    null = subprocess.DEVNULL
    pids.append(subprocess.Popen(["sleep", "30"], stdin=null, stdout=null, stderr=null).pid)
note("pids " + " ".join(map(str, pids)))
time.sleep(30)
"""


class GracefulCli(BaseA2AAdapter):
    _stop_grace = 3.0

    def __init__(self, tmp_path, *, stop: float = 0.2, child: bool = False, timeout: float = 60):
        super().__init__(working_dir=str(tmp_path), timeout=timeout)
        self.log = tmp_path / "log"
        self._argv = [sys.executable, "-c", _CLI, str(self.log), str(stop)]
        self._argv.append("child" if child else "alone")

    async def invoke(self, user_input, context_id=None, **kwargs):
        return await self._run_subprocess("ctx", kwargs["context"].task_id, user_input=user_input)

    def _build_command(self, message, context_key):
        return CommandResult(args=self._argv, used_resume=False)

    def _parse_invoke_output(self, stdout_text, context_key):
        return ParseResult(text=stdout_text)

    def notes(self) -> list[str]:
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        return [line for line in lines if not line.startswith("pids ")]

    async def pids(self) -> list[int]:
        async with asyncio.timeout(10):
            while not (self.log.exists() and self.log.read_text().startswith("pids ")):
                await asyncio.sleep(0.02)
            return [int(pid) for pid in self.log.read_text().splitlines()[0].split()[1:]]


CONTEXT = SimpleNamespace(task_id="t")


@contextlib.asynccontextmanager
async def running(adapter: GracefulCli):
    task = asyncio.create_task(adapter.invoke("hi", context=CONTEXT))
    pids: list[int] = []
    try:
        pids = await adapter.pids()
        yield task, pids
    finally:
        await cancel_and_wait(task)
        for pid in pids:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)


async def test_cancel_lets_the_cli_stop_its_work(tmp_path):
    adapter = GracefulCli(tmp_path)
    async with running(adapter) as (task, pids):
        await adapter.cancel(context=CONTEXT)
        assert adapter.notes() == ["term", "stopped"]
        with pytest.raises(CancelledByAdapterError):
            await asyncio.wait_for(task, 5)
        assert await wait_dead(pids[0])


async def test_timeout_lets_the_cli_stop_its_work(tmp_path):
    adapter = GracefulCli(tmp_path, timeout=1.5)
    async with running(adapter) as (task, _):
        with pytest.raises(AgentTimeoutError):
            await asyncio.wait_for(task, 10)
        assert adapter.notes() == ["term", "stopped"]


async def test_close_lets_the_cli_stop_its_work(tmp_path):
    adapter = GracefulCli(tmp_path)
    async with running(adapter) as (task, _):
        await adapter.close()
        assert adapter.notes() == ["term", "stopped"]
        with pytest.raises(RuntimeError, match="exit code 143"):
            await asyncio.wait_for(task, 5)


async def test_repeated_task_cancellation_does_not_cut_the_stop_short(tmp_path):
    adapter = GracefulCli(tmp_path, stop=0.5)
    async with running(adapter) as (task, _):
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0.1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert adapter.notes() == ["term", "stopped"]


async def test_stops_at_the_same_time_signal_the_cli_once(tmp_path):
    adapter = GracefulCli(tmp_path, stop=0.5)
    async with running(adapter) as (task, _):
        adapter.kill_children_now()
        task.cancel()
        await asyncio.gather(adapter.cancel(context=CONTEXT), adapter.close())
        assert adapter.notes() == ["term", "stopped"]


async def test_interrupt_lets_the_cli_stop_its_work(tmp_path):
    adapter = GracefulCli(tmp_path)
    async with running(adapter) as (task, _):
        adapter.kill_children_now()
        with pytest.raises(RuntimeError, match="exit code 143"):
            await asyncio.wait_for(task, 5)
        assert adapter.notes() == ["term", "stopped"]


@pytest.mark.parametrize("how", ["cancel", "close", "kill_children_now"])
async def test_cli_that_ignores_the_signal_is_killed(tmp_path, how):
    adapter = GracefulCli(tmp_path, stop=-1, child=True)
    adapter._stop_grace = 0.3
    async with running(adapter) as (task, pids):
        started = time.monotonic()
        if how == "kill_children_now":
            adapter.kill_children_now()
        elif how == "close":
            await adapter.close()
        else:
            await adapter.cancel(context=CONTEXT)
        with pytest.raises((RuntimeError, CancelledByAdapterError)):
            await asyncio.wait_for(task, 5)
        assert time.monotonic() - started >= 0.3
        for pid in pids:
            assert await wait_dead(pid)


@pytest.mark.parametrize("how", ["cancel", "close", "kill_children_now"])
async def test_child_left_by_a_stopped_cli_is_killed(tmp_path, how):
    adapter = GracefulCli(tmp_path, child=True)
    async with running(adapter) as (task, pids):
        result = getattr(adapter, how)(**({"context": CONTEXT} if how == "cancel" else {}))
        if result is not None:
            await result
        with pytest.raises((RuntimeError, CancelledByAdapterError)):
            await asyncio.wait_for(task, 5)
        assert adapter.notes() == ["term", "stopped"]
        assert await wait_dead(pids[1])


async def test_without_a_grace_the_cli_is_killed_at_once(tmp_path):
    adapter = GracefulCli(tmp_path)
    adapter._stop_grace = BaseA2AAdapter._stop_grace
    async with running(adapter) as (task, _):
        await adapter.cancel(context=CONTEXT)
        with pytest.raises(CancelledByAdapterError):
            await asyncio.wait_for(task, 5)
        assert adapter.notes() == []


async def test_adapter_can_still_be_used_after_close(tmp_path):
    """As before for a CLI adapter: only a run that is starting during close() is stopped."""
    adapter = GracefulCli(tmp_path)
    adapter._argv = ["echo", "hello"]
    await adapter.close()
    assert (await adapter.invoke("hi", context=CONTEXT)).strip() == "hello"
