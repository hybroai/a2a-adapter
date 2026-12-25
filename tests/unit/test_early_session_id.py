"""claude and codex keep a conversation whose first message was stopped.

Both name their session in one of their first lines; the runtime saves it then,
not only after a run that finished.
"""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from a2a_adapter import ClaudeCodeAdapter, CodexAdapter, base_adapter
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError
from tests.process_helpers import TreeCliAdapter

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the fake CLI needs a shebang")

# The prompt is the behaviour; "<behaviour> <session>" names another session id.
FAKE = """#!{python}
import json, os, sys, time
args = sys.argv[1:]
codex = args[0] == "exec"
prompt = sys.stdin.read().split()
flag = "resume" if codex else "--resume"
resume = args[args.index(flag) + 1] if flag in args else None
with open({log!r}, "a") as f:
    f.write(json.dumps([prompt[0], resume]) + "\\n")

def emit(**event):
    line = json.dumps(event) + "\\n"
    # In two pieces, as a pipe may deliver it.
    for piece in (line[:9], line[9:]):
        sys.stdout.write(piece)
        sys.stdout.flush()
        time.sleep(0.01)

if resume == "gone":
    # What claude 2.1.336 and codex 0.162.1 print.
    if codex:
        print("ERROR rmcp::transport::worker: worker quit", file=sys.stderr)
        print("Error: thread/resume: thread/resume failed: no rollout found for "
              "thread id gone (code -32600)", file=sys.stderr)
    else:
        message = "No conversation found with session ID: gone"
        print(message, file=sys.stderr)
        emit(type="result", subtype="error_during_execution", is_error=True,
             session_id="gone", errors=[message])
    sys.exit(1)
session = prompt[1] if len(prompt) > 1 else resume or "s1"
if prompt[0] != "unnamed":
    if codex:
        emit(type="thread.started", thread_id=session)
    else:
        emit(type="system", subtype="hook_started", session_id="too-early")
        emit(type="system", subtype="init", session_id=session)
open({log!r} + ".ready", "w").close()
if prompt[0] in ("hang", "unnamed"):
    time.sleep(60)
if prompt[0] == "crash":
    sys.exit(3)
text = "x" * 3_000_000 if prompt[0] == "long" else "ok"
if codex:
    emit(type="item.completed", item=dict(type="agent_message", text=text))
    emit(type="turn.completed")
else:
    emit(type="assistant", message=dict(content=[dict(type="text", text=text)]))
    emit(type="result", is_error=False, session_id=session)
"""


class Agent:
    def __init__(self, tmp_path: Path, kind: str) -> None:
        self.log = tmp_path / "log"
        self.ready = tmp_path / "log.ready"
        self.store = tmp_path / "sessions.json"
        fake = tmp_path / "fake"
        fake.write_text(FAKE.format(python=sys.executable, log=str(self.log)))
        fake.chmod(0o755)
        cls, path = (
            (CodexAdapter, "codex_path") if kind == "codex" else (ClaudeCodeAdapter, "claude_path")
        )
        self.adapter = cls(str(tmp_path), session_store_path=str(self.store), **{path: str(fake)})
        self.streams = kind == "claude-stream"

    async def send(self, text: str, context_id: str | None = "ctx", task_id: str = "task") -> str:
        options = {"context_id": context_id, "context": MagicMock(task_id=task_id, message=None)}
        if self.streams:
            return "".join([c async for c in self.adapter.stream(text, **options)])
        return await self.adapter.invoke(text, **options)

    async def stop(self, how: str, text: str, context_id: str | None = "ctx") -> None:
        """Send *text* and end its run before it finished."""
        self.ready.unlink(missing_ok=True)
        if how == "crash":
            with pytest.raises(RuntimeError, match="exit code 3"):
                await self.send(text, context_id)
            return
        if how == "timeout":
            self.adapter.timeout = 3
            with pytest.raises(AgentTimeoutError):
                await self.send(text, context_id)
            self.adapter.timeout = 60
            return
        run = asyncio.create_task(self.send(text, context_id))
        async with asyncio.timeout(10):
            while not self.ready.exists():
                await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        if how == "cancel":
            await self.adapter.cancel(context=MagicMock(task_id="task"))
            with pytest.raises(CancelledByAdapterError):
                await run
        else:  # the caller goes away
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run

    def runs(self) -> list[list]:
        """[prompt, resumed session] of every run."""
        return [json.loads(line) for line in self.log.read_text().splitlines()]


@pytest.fixture(params=["claude-invoke", "claude-stream", "codex"])
async def agent(request, tmp_path):
    made = Agent(tmp_path, request.param)
    async with made.adapter:
        yield made


@pytest.mark.parametrize("how", ["cancel", "caller", "timeout", "crash"])
async def test_a_stopped_first_message_keeps_its_session(agent, how):
    stopped = "crash" if how == "crash" else "hang"
    await agent.stop(how, stopped)
    assert json.loads(agent.store.read_text()) == {"ctx": "s1"}
    assert await agent.send("next") == "ok"
    assert agent.runs() == [[stopped, None], ["next", "s1"]]


async def test_a_stopped_later_message_does_not_replace_the_session(agent):
    """A stopped run may name a session that was never written."""
    await agent.send("first")
    await agent.stop("cancel", "hang other")
    await agent.send("next")
    assert agent.runs()[-1] == ["next", "s1"]


async def test_a_finished_run_still_sets_the_session(agent):
    await agent.send("first")
    await agent.send("second other")
    await agent.send("third")
    assert agent.runs()[-1] == ["third", "other"]


async def test_a_run_stopped_before_it_named_a_session_leaves_none(agent):
    await agent.stop("cancel", "unnamed")
    await agent.send("next")
    assert agent.runs()[-1] == ["next", None]


async def test_a_session_the_agent_did_not_keep_is_started_anew(agent):
    await agent.stop("cancel", "hang gone")
    assert await agent.send("next") == "ok"
    await agent.send("last")
    assert agent.runs()[1:] == [["next", "gone"], ["next", None], ["last", "s1"]]


async def test_a_stopped_message_without_a_context_stores_nothing(agent):
    await agent.stop("cancel", "hang", context_id=None)
    assert agent.adapter._sessions == {}
    assert not agent.store.exists()


async def test_a_long_answer_arrives_whole(agent):
    assert len(await agent.send("long")) == 3_000_000


async def test_a_failing_line_hook_does_not_leave_the_agent_running(agent, monkeypatch):
    seen = []

    def fail(line):
        seen.extend(agent.adapter._active_processes.values())
        raise RecursionError("too deep")

    monkeypatch.setattr(agent.adapter, "_session_id_in", fail)
    with pytest.raises(RecursionError):
        await agent.send("hang")
    assert len(seen) == 1 and seen[0].returncode is not None


async def test_the_lines_after_the_session_are_not_looked_at(tmp_path):
    adapter = CodexAdapter(str(tmp_path), session_store_path=str(tmp_path / "sessions.json"))
    seen = []

    def see(line):
        seen.append(line)
        return adapter._see_session("ctx", line)

    stdout = asyncio.StreamReader()
    named = json.dumps({"type": "thread.started", "thread_id": "s1"})
    stdout.feed_data(f"first\n{named}\nin the same read\nno line end".encode())
    watched = base_adapter._WatchedStdout(stdout, see)
    first = asyncio.create_task(watched.read())
    await asyncio.sleep(0)
    stdout.feed_data(b", then a second read\n")
    stdout.feed_eof()
    output = (await first).decode()
    assert output.endswith("in the same read\nno line end, then a second read\n")
    assert seen == ["first", named]
    assert adapter._sessions == {"ctx": "s1"}


async def test_an_agent_that_names_no_session_early_is_read_directly(tmp_path, monkeypatch):
    monkeypatch.setattr(base_adapter, "_WatchedStdout", MagicMock(side_effect=AssertionError))
    async with TreeCliAdapter(tmp_path, script="echo hello") as adapter:
        assert await adapter.invoke("hi", context_id="new") == "hello"
