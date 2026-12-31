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

from a2a_adapter import base_adapter
from a2a_adapter.base_adapter import BaseA2AAdapter, CommandResult, ParseResult
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError
from tests.process_helpers import cancel_and_wait, wait_dead

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX signals")

# Notes each SIGTERM in the log. `stop` is how long the CLI then needs to stop
# its work elsewhere; a second SIGTERM meanwhile ends it at once, as Node's
# default action does once OpenClaw has removed its handler. `child`: "alone",
# "child" (in the CLI's group), "detached" (in a session of its own) or
# "detached with pipes" (which also holds the CLI's stdout and stderr).
_CLI = """
import os, signal, subprocess, sys, time
log, stop, child = sys.argv[1], float(sys.argv[2]), sys.argv[3]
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
if child != "alone":
    null = subprocess.DEVNULL
    out = None if child == "detached with pipes" else null
    detached = child != "child"
    pids.append(
        subprocess.Popen(
            ["sleep", "30"], stdin=null, stdout=out, stderr=out, start_new_session=detached
        ).pid
    )
note("pids " + " ".join(map(str, pids)))
time.sleep(30)
"""


class GracefulCli(BaseA2AAdapter):
    _stop_grace = 3.0
    _kill_detached_descendants = True
    used_resume = False

    def __init__(self, tmp_path, *, stop: float = 0.2, child: str = "alone", timeout: float = 60):
        super().__init__(working_dir=str(tmp_path), timeout=timeout)
        self.log = tmp_path / "log"
        self._argv = [sys.executable, "-c", _CLI, str(self.log), str(stop), child]

    async def invoke(self, user_input, context_id=None, **kwargs):
        return await self._run_subprocess("ctx", kwargs["context"].task_id, user_input=user_input)

    def _build_command(self, message, context_key):
        return CommandResult(args=self._argv, used_resume=self.used_resume)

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
        async with asyncio.timeout(10):
            while "t" not in adapter._active_processes:  # the CLI can be faster than its spawn
                await asyncio.sleep(0.01)
        for pid in pids[1:]:
            if os.getpgid(pid) == pid:  # conftest's guard has to see it before it is an orphan
                os.killpg(pid, 0)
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
    adapter = GracefulCli(tmp_path, timeout=1.5, child="detached")
    async with running(adapter) as (task, pids):
        with pytest.raises(AgentTimeoutError):
            await asyncio.wait_for(task, 10)
        assert adapter.notes() == ["term", "stopped"]
        assert await wait_dead(pids[1])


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


@pytest.mark.parametrize("child", ["child", "detached"])
@pytest.mark.parametrize("how", ["cancel", "close", "kill_children_now"])
async def test_cli_that_ignores_the_signal_is_killed(tmp_path, how, child):
    adapter = GracefulCli(tmp_path, stop=-1, child=child)
    adapter._stop_grace = 0.3
    async with running(adapter) as (task, pids):
        started = time.monotonic()
        await stop(adapter, how)
        with pytest.raises((RuntimeError, CancelledByAdapterError)):
            await asyncio.wait_for(task, 5)
        assert time.monotonic() - started >= 0.3
        for pid in pids:
            assert await wait_dead(pid)


async def stop(adapter: GracefulCli, how: str) -> None:
    if how == "kill_children_now":
        adapter.kill_children_now()
    elif how == "close":
        await adapter.close()
    else:
        await adapter.cancel(context=CONTEXT)


@pytest.mark.parametrize("child", ["child", "detached", "detached with pipes"])
@pytest.mark.parametrize("how", ["cancel", "close", "kill_children_now"])
async def test_child_left_by_a_stopped_cli_is_killed(tmp_path, how, child):
    adapter = GracefulCli(tmp_path, child=child)
    async with running(adapter) as (task, pids):
        await stop(adapter, how)
        with pytest.raises((RuntimeError, CancelledByAdapterError)):
            await asyncio.wait_for(task, 5)
        assert adapter.notes() == ["term", "stopped"]
        assert await wait_dead(pids[1], 1)


@pytest.mark.parametrize("how", ["cancel", "close"])
async def test_stop_after_an_interrupt_kills_what_the_exited_cli_left(tmp_path, how):
    adapter = GracefulCli(tmp_path, child="detached with pipes")
    adapter._stop_grace = 30.0  # the interrupt's own timer comes too late to help
    async with running(adapter) as (task, pids):
        proc = adapter._active_processes["t"]
        adapter.kill_children_now()
        async with asyncio.timeout(5):
            while proc.returncode is None:
                await asyncio.sleep(0.01)
        await stop(adapter, how)
        assert await wait_dead(pids[1], 1)
        with pytest.raises((RuntimeError, CancelledByAdapterError)):
            await asyncio.wait_for(task, 5)


async def test_cancelled_cancel_finishes_the_stop_and_then_raises(tmp_path):
    adapter = GracefulCli(tmp_path, stop=0.5)
    async with running(adapter) as (task, pids):
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.1):
                await adapter.cancel(context=CONTEXT)
        assert adapter.notes() == ["term", "stopped"]
        assert await wait_dead(pids[0])


async def test_cancelled_close_lets_every_cli_stop(tmp_path):
    slow = GracefulCli(tmp_path / "slow", stop=1.0)
    adapter = GracefulCli(tmp_path, stop=0.1)
    slow.log.parent.mkdir()
    async with running(slow) as (slow_task, _), running(adapter) as (task, _):
        adapter._active_processes["slow"] = slow._active_processes["t"]
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await adapter.close()
        assert adapter.notes() == slow.notes() == ["term", "stopped"]
        for stopped in (task, slow_task):
            with pytest.raises(RuntimeError, match="exit code 143"):
                await asyncio.wait_for(stopped, 5)


async def test_run_cancelled_while_it_times_out_is_cancelled_and_reaped(tmp_path, monkeypatch):
    reaped = []
    real = base_adapter._wait_reaped

    async def wait_reaped(proc):
        await real(proc)
        reaped.append(proc.returncode)

    monkeypatch.setattr(base_adapter, "_wait_reaped", wait_reaped)
    adapter = GracefulCli(tmp_path, stop=0.5, timeout=1.5)
    async with running(adapter) as (task, _):
        async with asyncio.timeout(10):
            while not adapter.notes():
                await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert adapter.notes() == ["term", "stopped"]
        assert reaped == [143]


@pytest.mark.parametrize("how", ["close", "kill_children_now"])
async def test_stopped_cli_is_not_taken_for_a_stale_session(tmp_path, how):
    """It exits with a positive code and no output, like one that lost its session."""
    adapter = GracefulCli(tmp_path)
    adapter.used_resume = True
    adapter._sessions["ctx"] = "session"
    async with running(adapter) as (task, _):
        await stop(adapter, how)
        with pytest.raises(RuntimeError, match="exit code 143"):
            await asyncio.wait_for(task, 5)
        assert adapter._sessions == {"ctx": "session"}
        assert adapter.log.read_text().count("pids ") == 1


async def test_interrupt_while_a_stop_begins_does_not_signal_twice(tmp_path, monkeypatch):
    adapter = GracefulCli(tmp_path, stop=0.5)
    async with running(adapter) as (task, _):

        class InterruptedMarks(type(adapter._asked_to_stop)):
            """Ctrl+C between any look at the marks and the next step."""

            interrupted = False

            def _interrupt(self):
                if not self.interrupted:
                    self.interrupted = True
                    adapter.kill_children_now()

            def __contains__(self, proc):
                found = super().__contains__(proc)
                self._interrupt()
                return found

            def setdefault(self, proc, default=None):
                mark = super().setdefault(proc, default)
                self._interrupt()
                return mark

        monkeypatch.setattr(adapter, "_asked_to_stop", InterruptedMarks())
        await adapter.cancel(context=CONTEXT)
        with pytest.raises(CancelledByAdapterError):
            await asyncio.wait_for(task, 5)
        assert adapter._asked_to_stop.interrupted
        assert adapter.notes() == ["term", "stopped"]


async def test_interrupt_without_a_running_cli_schedules_nothing(tmp_path, monkeypatch):
    adapter = GracefulCli(tmp_path)
    scheduled = []
    monkeypatch.setattr(
        asyncio.get_running_loop(), "call_soon_threadsafe", lambda *args: scheduled.append(args)
    )
    adapter.kill_children_now()
    assert scheduled == []


async def test_interrupt_kills_at_once_what_an_exited_cli_left(tmp_path):
    adapter = GracefulCli(tmp_path)
    adapter._stop_grace = 30.0
    adapter._argv = ["sh", "-c", 'sleep 30 & echo "pids $$ $!" > "$0"', str(adapter.log)]
    async with running(adapter) as (task, pids):
        async with asyncio.timeout(5):
            while adapter._active_processes["t"].returncode is None:
                await asyncio.sleep(0.02)
        adapter.kill_children_now()
        assert await wait_dead(pids[1])
        with pytest.raises(RuntimeError, match="empty output"):
            await asyncio.wait_for(task, 5)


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
