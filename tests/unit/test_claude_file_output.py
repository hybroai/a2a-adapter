"""Claude's outbox is published only after the stream and process both succeed."""

import asyncio
import json
import re
from unittest.mock import AsyncMock

import pytest
from a2a.types import Part

from a2a_adapter import ClaudeCodeAdapter, build_agent_card, load_adapter
from a2a_adapter._file_output import OUTPUT_TYPES
from a2a_adapter.base_adapter import AgentMessages
from a2a_adapter.exceptions import AgentTimeoutError, UserFacingError

from .test_claude_image_input import (
    DONE,
    REFUSED,
    STALE,
    assistant,
    document,
    picture,
    process,
    request,
)


@pytest.fixture
def agent(tmp_path):
    return ClaudeCodeAdapter(str(tmp_path), file_output=True, file_input=True, image_input=True)


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """Write the requested files only when Claude receives the instruction on stdin."""
    spawn = AsyncMock()
    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", spawn)
    attempts = []
    spawn.side_effect = lambda *args, **kw: attempts.pop(0)

    def enqueue(*events, files=None, **options):
        proc = process(*events, **options)

        def receive(data):
            match = re.search(rb"`(\.a2a-out-[^/`]+/files)`", data)
            if match:
                folder = tmp_path / match[1].decode()
                for name, content in (files or {}).items():
                    (folder / name).write_bytes(content)

        proc.stdin.write.side_effect = receive
        attempts.append(proc)
        return proc

    return spawn, enqueue


def test_output_is_independent_of_input_and_permissions(tmp_path):
    config = {"adapter": "claude-code", "working_dir": str(tmp_path), "skip_permissions": False}
    assert load_adapter(config).get_metadata().output_modes == ["text"]
    on = load_adapter(config | {"file_output": True})
    card = build_agent_card(on)
    assert list(card.default_output_modes) == ["text", *OUTPUT_TYPES]
    assert card.capabilities.streaming and list(card.default_input_modes) == ["text"]
    assert on._rejects_attachments and not on.skip_permissions
    for options in ({"working_dir": ""}, {"file_output": "false"}, {"file_output": 1}):
        with pytest.raises(ValueError, match="file_output"):
            load_adapter(config | {"file_output": True} | options)


@pytest.mark.parametrize("arg", ["--worktree=other", "-w", "--remote", "--input-format=json"])
def test_outbox_requires_local_stdin(tmp_path, arg):
    with pytest.raises(ValueError, match="file_output"):
        ClaudeCodeAdapter(str(tmp_path), file_output=True, cli_args=[arg])


@pytest.mark.parametrize("attached", [False, True])
async def test_invoke_preserves_progress_and_files(agent, runs, tmp_path, attached):
    spawn, enqueue = runs
    proc = enqueue(assistant("checking"), assistant("ready"), DONE, files={"data.csv": b"a,b\n"})
    ctx = request(document(), picture()) if attached else None
    answer = await agent.invoke("export", "c", context=ctx)
    assert answer.messages == ("checking", "ready") and answer == "checking\n\nready"
    assert answer.files == (Part(raw=b"a,b\n", filename="data.csv", media_type="text/csv"),)
    assert not list(tmp_path.glob(".a2a-out-*"))
    argv = spawn.await_args.args
    assert not any(".a2a-out-" in a for a in argv)
    payload = proc.stdin.write.call_args.args[0].decode()
    if attached:
        blocks = json.loads(payload)["message"]["content"]
        assert [b["type"] for b in blocks] == ["document", "image", "text"]
        assert ".a2a-out-" in blocks[-1]["text"]
    else:
        assert payload.startswith("export\n\n") and "--input-format" not in argv


async def test_blank_messages_do_not_add_separators_to_the_stream(agent, runs):
    _, enqueue = runs
    enqueue(assistant(" \n"), assistant("first"), assistant("\t"), assistant("last"), DONE)
    chunks = [chunk async for chunk in agent.stream("go")]
    assert "".join(chunks) == "first\n\nlast"


@pytest.mark.parametrize("attached", [False, True])
async def test_missing_binary_keeps_startup_diagnostic(agent, runs, tmp_path, attached):
    spawn, _ = runs
    spawn.side_effect = FileNotFoundError("not found")
    ctx = request(document()) if attached else None
    with pytest.raises(FileNotFoundError, match="Claude Code binary not found"):
        await agent.invoke("export", context=ctx)
    assert not list(tmp_path.glob(".a2a-out-*"))


async def test_stream_keeps_text_live_but_waits_for_exit_before_files(agent, runs, tmp_path):
    _, enqueue = runs
    proc = enqueue(assistant("first"), assistant("last"), DONE, files={"ok": b"ok"})
    waiting, release = asyncio.Event(), asyncio.Event()

    async def wait():
        waiting.set()
        await release.wait()

    proc.wait.side_effect = wait
    async with asyncio.timeout(5):
        stream = agent.stream("export")
        assert await anext(stream) == "first"
        last = await anext(stream)
        assert isinstance(last, AgentMessages) and last.messages[-1] == "last"
        file = asyncio.create_task(anext(stream))
        await waiting.wait()
        assert not file.done() and list(tmp_path.glob(".a2a-out-*"))
        release.set()
        assert (await file).raw == b"ok"
        assert not list(tmp_path.glob(".a2a-out-*"))
        assert [p async for p in stream] == []


async def test_files_only_skipped_and_empty(agent, runs, monkeypatch):
    _, enqueue = runs
    monkeypatch.setattr("a2a_adapter._file_output.MAX_FILE_BYTES", 2)
    enqueue(DONE, files={"ok": b"ok"})
    enqueue(assistant("ready"), DONE, files={"big": b"big", "ok": b"ok"})
    enqueue(DONE, files={"big": b"big"})
    enqueue(DONE)
    answer = await agent.invoke("file only")
    assert not answer and answer.files[0].raw == b"ok"
    mixed = await agent.invoke("both")
    note = "[Not sent: `big` (over 10 MiB)]"
    assert mixed == "ready\n\n" + note and mixed.files[0].raw == b"ok"
    assert await agent.invoke("too big") == note
    with pytest.raises(RuntimeError, match="no output"):
        await agent.invoke("empty")


@pytest.mark.parametrize("failure", ["exit", "result", "limit", "error", "truncated", "refused"])
async def test_no_file_after_a_failure(agent, runs, tmp_path, failure):
    spawn, enqueue = runs
    events = {
        "exit": [DONE],
        "result": [{"type": "result", "is_error": True}],
        "limit": [dict(DONE, subtype="error_max_turns")],
        "error": [{"type": "error", "error": "failed"}],
        "truncated": [],
        "refused": [REFUSED, assistant("answer without file"), DONE],
    }[failure]
    enqueue(
        assistant("working"), *events, files={"partial": b"secret"}, code=int(failure == "exit")
    )
    ctx = request(document()) if failure == "refused" else None
    seen = []
    with pytest.raises(UserFacingError if ctx else RuntimeError):
        async for chunk in agent.stream("export", context=ctx):
            seen.append(chunk)
    assert seen == ["working"] and spawn.await_count == 1
    assert not list(tmp_path.glob(".a2a-out-*"))


@pytest.mark.parametrize("attached", [False, True])
async def test_stale_thread_discards_previous_output(agent, runs, attached):
    spawn, enqueue = runs
    agent._sessions["ctx"] = "old"
    first = enqueue({"type": "result", "is_error": True, "errors": [STALE]}, files={"bad": b"x"})
    second = enqueue(DONE, files={"good": b"y"})
    answer = await agent.invoke("export", "ctx", context=request(document()) if attached else None)
    assert [p.filename for p in answer.files] == ["good"]
    assert first.stdin.write.call_args == second.stdin.write.call_args
    assert ["--resume" in c.args for c in spawn.await_args_list] == [True, False]


async def test_no_retry_after_tool_use(agent, runs):
    spawn, enqueue = runs
    agent._sessions["ctx"] = "old"
    enqueue({"type": "tool_progress"}, code=1, stderr=STALE, files={"partial": b"x"})
    with pytest.raises(RuntimeError):
        await agent.invoke("export", "ctx")
    assert spawn.await_count == 1


async def test_direct_calls_in_one_session_are_both_stopped(agent, runs, tmp_path):
    spawn, enqueue = runs
    proc = enqueue(assistant("working"), DONE, files={"partial": b"x"}, code=None)
    stream = agent.stream("one", "shared")
    async with asyncio.timeout(5):
        assert await anext(stream) == "working"
        second = asyncio.create_task(agent.invoke("two", "shared"))
        try:
            await asyncio.sleep(0)  # register the second owner behind the first
            await agent.close()
            assert not list(tmp_path.glob(".a2a-out-*"))
            proc.wait.assert_awaited_once()
            with pytest.raises(RuntimeError, match="closed"):
                await second
            spawn.assert_awaited_once()
        finally:
            await stream.aclose()
            await asyncio.gather(second, return_exceptions=True)


@pytest.mark.parametrize("stop", ["cancel", "close", "timeout", "disconnect"])
async def test_stop_during_progress_reaps_before_removing_outbox(agent, runs, tmp_path, stop):
    _, enqueue = runs
    ctx = request(Part(text="export"))
    proc = enqueue(assistant("first"), DONE, files={"partial": b"x"}, code=None)
    present = []

    async def reaped():
        present.append(bool(list(tmp_path.glob(".a2a-out-*/files/partial"))))

    proc.wait.side_effect = reaped
    if stop == "timeout":
        agent.timeout = 0.3
    async with asyncio.timeout(5):
        stream = agent.stream("export", "ctx", context=ctx)
        assert await anext(stream) == "first"
        if stop == "cancel":
            await agent.cancel(context=ctx)
        elif stop == "close":
            await agent.close()
        elif stop == "timeout":
            await asyncio.sleep(0.4)
            with pytest.raises(AgentTimeoutError):
                await anext(stream)
        await stream.aclose()
    assert present == [True] and proc.kill.call_count == 1
    assert not list(tmp_path.glob(".a2a-out-*"))
