"""A stop must reach commands that the agent runs in a session of their own.

claude 2.1.336, codex 0.162.1, pi 1.10.0 and headless dsh 0.2.1rc2 start each
shell command outside their own process group, so killing that group alone leaves
it running. The fakes here do the same.
"""

import asyncio
import contextlib
import json
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from a2a_adapter import (
    ClaudeCodeAdapter,
    CodexAdapter,
    DeepSeekHarnessHeadlessAdapter,
    PiAdapter,
)
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError
from a2a_adapter.integrations.pi import PiTurnTimeoutError
from tests.e2e.harness import FAKE_AGENT
from tests.omp_fake import FakeOmp
from tests.process_helpers import cancel_and_wait, wait_dead

pytestmark = pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")

CONTEXT = SimpleNamespace(task_id="task", message=None)


class _OneShot:
    """claude or codex, played by the end-to-end checks' fake CLI."""

    prompt = "mode:child tag:run"

    def __init__(self, adapter_class, path_option: str, tmp_path: Path) -> None:
        self._state = tmp_path / "state"
        cli = tmp_path / "cli"
        cli.write_text(f'#!/bin/sh\nexec {shlex.join([sys.executable, str(FAKE_AGENT)])} "$@"\n')
        cli.chmod(0o755)
        self._class = adapter_class
        self._options = {
            "working_dir": str(tmp_path),
            "session_store_path": str(tmp_path / "sessions.json"),
            "env_vars": {"FAKE_AGENT_STATE": str(self._state)},
            path_option: str(cli),
        }

    def adapter(self, timeout: float):
        return self._class(timeout=timeout, **self._options)

    def pids(self) -> list[int]:
        path = self._state / "pids" / "run.json"
        return json.loads(path.read_text()) if path.exists() else []


class _Pi:
    """A stuck Pi: it ignores abort and SIGTERM (on which Pi stops its own commands)."""

    prompt = "go"

    def __init__(self, tmp_path: Path) -> None:
        turn = [{"reply": {}}, {"spawn_detached": "child"}, {"delta": "a"}, {"hang": True}]
        scenario = {
            "startup": {"no_ready": True},
            "ignore_term": True,
            "prompts": {"*": turn},
            "on_abort": [],
        }
        self._fake = FakeOmp(tmp_path, scenario)
        self._cwd = tmp_path

    def adapter(self, timeout: float):
        return PiAdapter(
            working_dir=str(self._cwd),
            pi_command=self._fake.command,
            session_id="fake-session",  # what the fake's get_state reports
            session_dir=str(self._cwd / "sessions"),
            timeout=timeout,
            cancel_grace_timeout=0.3,
            env_vars=self._fake.env,
        )

    def pids(self) -> list[int]:
        child = self._fake.child_pid("child")
        return [*self._fake.pids, child] if child else []


class _DshHeadless:
    """Headless dsh with a command that has its own output, or that holds dsh's pipes."""

    prompt = "go"

    def __init__(self, tmp_path: Path, *, holds_pipes: bool) -> None:
        self._cwd = tmp_path
        self._pids = tmp_path / "pids.json"
        output = "None" if holds_pipes else "subprocess.DEVNULL"
        self._cli = tmp_path / "cli"
        self._cli.write_text(f"""#!{sys.executable}
import json, os, subprocess, time
tool = subprocess.Popen(["sleep", "30"], stdout={output}, stderr={output}, start_new_session=True)
with open("pids.tmp", "w") as f:
    json.dump([os.getpid(), tool.pid], f)
os.replace("pids.tmp", "pids.json")
time.sleep(30)
""")
        self._cli.chmod(0o755)

    def adapter(self, timeout: float):
        return DeepSeekHarnessHeadlessAdapter(
            working_dir=str(self._cwd),
            dsh_path=str(self._cli),
            dsh_home=str(self._cwd / "home"),
            timeout=timeout,
        )

    def pids(self) -> list[int]:
        return json.loads(self._pids.read_text()) if self._pids.exists() else []


@pytest.fixture
def agent(name, tmp_path):
    if name == "claude":
        agent = _OneShot(ClaudeCodeAdapter, "claude_path", tmp_path)
    elif name == "codex":
        agent = _OneShot(CodexAdapter, "codex_path", tmp_path)
    elif name.startswith("dsh-headless"):
        agent = _DshHeadless(tmp_path, holds_pipes=name.endswith("pipes"))
    else:
        agent = _Pi(tmp_path)
    yield agent
    for pid in agent.pids():
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, 9)


async def _run(adapter, path: str, prompt: str) -> None:
    if path == "invoke":
        await adapter.invoke(prompt, "ctx", context=CONTEXT)
    else:
        async for _ in adapter.stream(prompt, "ctx", context=CONTEXT):
            pass


@pytest.mark.parametrize(
    ("name", "path"),
    [
        ("claude", "invoke"),
        ("claude", "stream"),
        ("codex", "invoke"),  # it does not stream
        ("dsh-headless", "invoke"),  # nor does it
        ("dsh-headless-pipes", "invoke"),
        ("pi", "invoke"),
        ("pi", "stream"),
    ],
)
@pytest.mark.parametrize("stop", ["cancel", "caller-gone", "timeout", "close", "ctrl-c"])
async def test_a_stop_kills_a_command_in_its_own_session(agent, path, stop):
    adapter = agent.adapter(timeout=2 if stop == "timeout" else 60)
    run = asyncio.create_task(_run(adapter, path, agent.prompt))
    try:
        async with asyncio.timeout(10):
            while not (pids := agent.pids()):
                assert not run.done(), f"the agent ended early: {run}"
                await asyncio.sleep(0.02)
        cli, tool = pids[0], pids[-1]
        assert os.getsid(tool) == tool != os.getsid(cli), "test setup: the tool shares a session"

        if stop == "cancel":
            await adapter.cancel(context=CONTEXT)
            with pytest.raises(CancelledByAdapterError):
                await asyncio.wait_for(run, 5)
        elif stop == "caller-gone":
            await cancel_and_wait(run)
        elif stop == "timeout":
            with pytest.raises((AgentTimeoutError, PiTurnTimeoutError)):
                await asyncio.wait_for(run, 10)
        elif stop == "close":
            await asyncio.wait_for(adapter.close(), 5)
        else:
            adapter.kill_children_now()

        assert await wait_dead(tool), f"the agent's command survived {stop}"
        for pid in pids:
            assert await wait_dead(pid), f"{pid} of {pids} survived {stop}"
        ended, _ = await asyncio.wait({run}, timeout=5)
        assert ended, f"the turn went on after {stop}"
    finally:
        await cancel_and_wait(run)
        await asyncio.wait_for(adapter.close(), 5)
