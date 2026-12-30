"""Claude's stream-json input of images and PDFs, process ownership and replay boundaries."""

import asyncio
import base64
import json
import sys
import threading
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from a2a.types import Message, Part
from PIL import Image

from google.protobuf.struct_pb2 import Value

from a2a_adapter import build_agent_card, load_adapter
from a2a_adapter._file_input import FILE_SUFFIXES
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations.claude_code import ClaudeCodeAdapter


def _data():
    return Value(string_value="private-data")


def picture(color="red"):
    buf = BytesIO()
    Image.new("RGB", (2, 3), color).save(buf, format="PNG")
    return Part(raw=buf.getvalue(), media_type="image/png")


def document(body=b""):
    return Part(raw=b"%PDF-1.7\n" + body + b"\n%%EOF\n", media_type="application/pdf")


def request(*parts, task="task"):
    return SimpleNamespace(task_id=task, message=Message(parts=parts))


def assistant(text):
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


# What claude 2.1.358 prints when the API refuses a file (here a PDF with a password).
# It then goes on without the file and ends with a success.
REFUSED = {
    "type": "assistant",
    "message": {
        "model": "<synthetic>",
        "content": [
            {
                "type": "text",
                "text": "API Error: a document in the conversation could not be processed and "
                "was removed. Re-read the file with a different approach if you still need it.",
            }
        ],
    },
    "parent_tool_use_id": None,
    "error": "invalid_request",
}
INIT = {"type": "system", "subtype": "init", "session_id": "new"}
DONE = {"type": "result", "is_error": False, "session_id": "new"}

STALE = "No conversation found with session ID: old"


def process(*events, code: int | None = 0, stderr=""):
    proc = MagicMock(returncode=code)
    proc.stdin.drain = AsyncMock()
    proc.stdout = asyncio.StreamReader()
    for event in events:
        proc.stdout.feed_data((json.dumps(event) + "\n").encode())
    proc.stdout.feed_eof()
    proc.stderr = asyncio.StreamReader()
    proc.stderr.feed_data(stderr.encode())
    proc.stderr.feed_eof()
    proc.wait = AsyncMock(return_value=code)
    return proc


@pytest.fixture
def spawn(monkeypatch):
    fake = AsyncMock()
    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", fake)
    return fake


@pytest.fixture
def adapter(tmp_path):
    return ClaudeCodeAdapter(
        str(tmp_path), image_input=True, session_store_path=str(tmp_path / "sessions.json")
    )


@pytest.fixture(params=["image", "pdf"])
def attached(request, tmp_path):
    """An adapter with one kind of attachment on, and such an attachment."""
    options, part = {
        "image": ({"image_input": True}, picture()),
        "pdf": ({"file_input": True}, document()),
    }[request.param]
    store = str(tmp_path / "sessions.json")
    return ClaudeCodeAdapter(str(tmp_path), session_store_path=store, **options), part


def test_config_and_loader(tmp_path):
    config = {"adapter": "claude-code", "working_dir": str(tmp_path)}
    model = load_adapter(dict(config, image_input=True, image_mime_types=["image/png"]))
    assert list(build_agent_card(model).default_input_modes) == ["text", "image/png"]
    for value in ["false", 0, 1, None]:
        with pytest.raises((TypeError, ValueError)):
            load_adapter(dict(config, image_input=value))
    for args in [["--input-format", "text"], ["--input-format=text"], ["--replay-user-messages"]]:
        with pytest.raises(ValueError):
            load_adapter(dict(config, image_input=True, cli_args=args))
        text_only = load_adapter(dict(config, cli_args=args))
        assert isinstance(text_only, ClaudeCodeAdapter)
        assert text_only.cli_args == args


def test_file_config_and_loader(tmp_path):
    config = {"adapter": "claude-code", "working_dir": str(tmp_path)}
    for options, modes in [
        ({}, ["text"]),
        ({"file_input": True}, ["text", "application/pdf", *FILE_SUFFIXES]),
        (
            {
                "file_input": True,
                "file_mime_types": ["Application/PDF"],
                "image_input": True,
                "image_mime_types": ["image/png"],
            },
            ["text", "image/png", "application/pdf"],
        ),
    ]:
        assert list(build_agent_card(load_adapter(config | options)).default_input_modes) == modes
    for options in [
        {"file_input": "false"},
        {"file_mime_types": ["application/pdf"]},
        {"file_input": True, "file_mime_types": []},
        {"file_input": True, "file_mime_types": ["image/png"]},
    ]:
        with pytest.raises(ValueError, match="file_"):
            load_adapter(config | options)
    for args in [["--input-format", "text"], ["--replay-user-messages"]]:
        with pytest.raises(ValueError, match="file_input manages input format"):
            load_adapter(config | {"file_input": True, "cli_args": args})


@pytest.mark.parametrize("method", ["invoke", "stream"])
async def test_text_images_and_pdfs_go_to_stdin_in_order(tmp_path, spawn, method):
    adapter = ClaudeCodeAdapter(
        str(tmp_path),
        image_input=True,
        file_input=True,
        session_store_path=str(tmp_path / "sessions.json"),
    )
    proc = process(assistant("ok"), DONE)
    spawn.return_value = proc
    first, image, second = document(b"1"), picture(), document(b"2")
    ctx = request(first, Part(text="Compare\n中"), image, second)
    result = getattr(adapter, method)("not appended", "ctx", context=ctx)
    assert (await result if method == "invoke" else [s async for s in result]) in ("ok", ["ok"])

    def block(kind, part):
        source = {
            "type": "base64",
            "media_type": part.media_type,
            "data": base64.b64encode(part.raw).decode(),
        }
        return {"type": kind, "source": source}

    payload = proc.stdin.write.call_args.args[0]
    assert payload.count(b"\n") == 1 and payload.endswith(b"\n")
    assert json.loads(payload)["message"]["content"] == [
        block("document", first),
        {"type": "text", "text": "Compare\n中"},
        block("image", image),
        block("document", second),
    ]
    args = spawn.await_args.args
    assert args[args.index("--input-format") + 1] == "stream-json"
    assert not any(base64.b64encode(first.raw).decode() in arg for arg in args)


async def test_a_pdf_alone_works_without_pillow(tmp_path, spawn, monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    adapter = ClaudeCodeAdapter(str(tmp_path), file_input=True)
    proc = process(assistant("ok"), DONE)
    spawn.return_value = proc
    assert await adapter.invoke("", context=request(document())) == "ok"
    content = json.loads(proc.stdin.write.call_args.args[0])["message"]["content"]
    assert [block["type"] for block in content] == ["document"]


async def test_invalid_attachments_do_not_execute_text(adapter, tmp_path, spawn):
    for target, bad in [
        (ClaudeCodeAdapter(str(tmp_path)), picture()),
        (adapter, Part(raw=b"bad", media_type="image/png")),
        (adapter, Part(url="https://invalid.example/secret")),
        (adapter, Part(raw=b"", media_type="image/png")),
        (adapter, Part(data=_data())),
        (adapter, document()),
        (ClaudeCodeAdapter(str(tmp_path), file_input=True), picture()),
    ]:
        ctx = request(Part(text="do not run"), picture(), bad)
        with pytest.raises(UserFacingError) as error:
            await target.invoke("do not run", "ctx", context=ctx)
        assert "secret" not in str(error.value)
    spawn.assert_not_called()


async def test_a_stale_session_is_retried_once_with_the_same_file(attached, spawn):
    adapter, part = attached
    adapter._sessions["ctx"] = "old"
    first, second = process(code=1, stderr=STALE), process(assistant("ok"), DONE)
    spawn.side_effect = [first, second]
    assert await adapter.invoke("", "ctx", context=request(part)) == "ok"
    assert spawn.await_count == 2 and adapter._sessions["ctx"] == "new"
    assert first.stdin.write.call_args == second.stdin.write.call_args


@pytest.mark.parametrize("method", ["invoke", "stream"])
@pytest.mark.parametrize("stale", ["stderr", "result", "errors"])
async def test_ordered_stdin_survives_one_explicit_retry(adapter, spawn, method, stale):
    adapter._sessions["ctx"] = "old"
    first = {
        "stderr": process(code=1, stderr=STALE),
        "result": process({"type": "result", "is_error": True, "result": STALE}),
        # What claude 2.1.336 prints.
        "errors": process(
            {"type": "result", "is_error": True, "errors": [STALE]}, code=1, stderr=STALE
        ),
    }[stale]
    second = process(assistant("one"), assistant("two"), {"type": "result", "session_id": "new"})
    spawn.side_effect = [first, second]
    a, b = picture(), picture("blue")
    ctx = request(Part(text="A\n中"), a, Part(text="B"), b)
    result = getattr(adapter, method)("not appended", "ctx", context=ctx)
    answer = await result if method == "invoke" else "".join([s async for s in result])
    assert answer == "one\n\ntwo"
    assert adapter._sessions["ctx"] == "new"
    assert spawn.await_count == 2
    assert "--resume" in spawn.await_args_list[0].args
    assert "--resume" not in spawn.await_args_list[1].args
    for call in spawn.await_args_list:
        assert call.args[call.args.index("--input-format") + 1] == "stream-json"
        assert not any(base64.b64encode(a.raw).decode() in arg for arg in call.args)
    payload = first.stdin.write.call_args.args[0]
    assert second.stdin.write.call_args.args[0] == payload
    assert payload.count(b"\n") == 1 and payload.endswith(b"\n")
    data = json.loads(payload)
    assert data["type"] == data["message"]["role"] == "user"
    blocks = data["message"]["content"]
    assert blocks[::2] == [{"type": "text", "text": "A\n中"}, {"type": "text", "text": "B"}]
    for block, original in zip(blocks[1::2], (a, b), strict=True):
        assert block == {
            "type": "image",
            "source": {
                "type": "base64",
                "data": base64.b64encode(original.raw).decode(),
                "media_type": "image/png",
            },
        }


@pytest.mark.parametrize("failure", ["silent", "started", "accepted", "echo", "wrong-id"])
async def test_failure_does_not_replay_or_echo(attached, spawn, failure, caplog):
    adapter, raw = attached
    adapter._sessions["ctx"] = "old"
    encoded = base64.b64encode(raw.raw).decode()
    proc = {
        "silent": process(code=1),
        "started": process({"type": "tool_progress"}, code=1, stderr=STALE),
        "accepted": process({"type": "user", "message": {}}, code=1, stderr=STALE),
        "echo": process({"type": "error", "error": encoded}),
        "wrong-id": process(code=1, stderr=STALE + "-other"),
    }[failure]
    spawn.return_value = proc
    with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as error:
        await adapter.invoke("", "ctx", context=request(raw))
    assert encoded not in str(error.value) + caplog.text
    assert adapter._sessions["ctx"] == "old"
    spawn.assert_awaited_once()


@pytest.mark.parametrize("method", ["invoke", "stream"])
@pytest.mark.parametrize("ending", ["answer", "silent", "error", "crash"])
async def test_a_refused_file_fails_the_turn_once_claude_has_ended(attached, spawn, method, ending):
    adapter, part = attached
    adapter._sessions["ctx"] = "new"
    refused = {
        "answer": process(INIT, REFUSED, assistant("I can't read it."), DONE),
        "silent": process(INIT, REFUSED, DONE),
        "error": process(INIT, REFUSED, {"type": "result", "is_error": True, "result": "x"}),
        "crash": process(INIT, REFUSED, code=1),
    }[ending]
    spawn.side_effect = [refused, process(assistant("next"), DONE)]
    ctx = request(Part(text="What does it say?"), part)
    said = []
    with pytest.raises(UserFacingError, match="^Claude Code could not process an attached file.$"):
        if method == "invoke":
            await adapter.invoke("", "ctx", context=ctx)
        else:
            async for chunk in adapter.stream("", "ctx", context=ctx):
                said.append(chunk)
    assert said == []
    if ending != "error":
        # Read to the end: only then has Claude taken the file out of its session.
        assert refused.stdout.at_eof()
        refused.kill.assert_not_called()

    assert [chunk async for chunk in adapter.stream("next", "ctx")] == ["next"]
    args = spawn.await_args_list[1].args
    assert spawn.await_count == 2 and args[args.index("--resume") + 1] == "new"


async def test_a_refused_file_elsewhere_does_not_fail_the_turn(adapter, spawn):
    # A subagent's own trouble, and a file from an earlier turn of the conversation.
    subagent = dict(REFUSED, parent_tool_use_id="toolu_1")
    spawn.side_effect = [
        process(INIT, subagent, assistant("ok"), DONE),
        process(INIT, REFUSED, assistant("ok"), DONE),
    ]
    assert await adapter.invoke("", context=request(picture())) == "ok"
    assert "".join([chunk async for chunk in adapter.stream("plain text")]).endswith("ok")


async def test_attachment_then_plain_text_no_leak(attached, spawn):
    adapter, part = attached
    first, second = process(assistant("ok")), process(assistant("text"))
    spawn.side_effect = [first, second]
    assert await adapter.invoke("", context=request(part)) == "ok"
    (block,) = json.loads(first.stdin.write.call_args.args[0])["message"]["content"]
    assert base64.b64decode(block["source"]["data"]) == part.raw
    assert [s async for s in adapter.stream("next")] == ["text"]
    assert "--input-format" not in spawn.await_args_list[-1].args
    second.stdin.write.assert_called_once_with(b"next")


@pytest.mark.parametrize("action", ["cancel", "close", "disconnect"])
async def test_stop_paused_consumer(attached, spawn, action):
    adapter, part = attached
    proc = process(assistant("first"), assistant("late"), code=None)
    spawn.return_value = proc
    ctx = request(part)
    stream = adapter.stream("", "ctx", context=ctx)
    async with asyncio.timeout(5):
        assert await anext(stream) == "first"
        if action == "cancel":
            await adapter.cancel(context=ctx)
        elif action == "close":
            await adapter.close()
        else:
            await stream.aclose()
        proc.kill.assert_called_once()
        proc.wait.assert_awaited()
        await stream.aclose()
        await adapter.close()
    assert not adapter._active_processes


@pytest.mark.parametrize("ticks", [0, 1])
@pytest.mark.parametrize("action", ["cancel", "close"])
async def test_stop_just_as_a_line_arrives_is_not_lost(adapter, spawn, action, ticks):
    # Python 3.11's asyncio.wait_for swallows a cancel that lands after its
    # inner read finished. The turn would then never stop, not even at its deadline.
    proc = process(code=None)
    proc.stdout = asyncio.StreamReader()
    line = (json.dumps(assistant("text")) + "\n").encode()
    proc.stdout.feed_data(line)
    spawn.return_value = proc
    ctx = request(picture())
    stream = adapter.stream("", "ctx", context=ctx)
    assert await anext(stream) == "text"
    waiting = asyncio.create_task(anext(stream))
    await asyncio.sleep(0.01)  # the turn is reading the next line
    proc.stdout.feed_data(line)
    for _ in range(ticks):
        await asyncio.sleep(0)
    stop = adapter.cancel(context=ctx) if action == "cancel" else adapter.close()
    stopping = asyncio.create_task(stop)
    done, _ = await asyncio.wait({stopping}, timeout=2)
    assert done, "the stop was lost"
    proc.kill.assert_called_once()
    assert not adapter._owned_turns and not adapter._active_processes
    # The line may still be delivered; what matters is that the turn has ended.
    await asyncio.gather(waiting, return_exceptions=True)
    await stream.aclose()


@pytest.mark.parametrize("ticks", [0, 1])
@pytest.mark.parametrize("action", ["cancel", "close"])
async def test_stop_just_as_a_stale_run_exits_prevents_the_retry(adapter, spawn, action, ticks):
    # The same Python 3.11 fault, in the wait for the process to exit.
    adapter._sessions["ctx"] = "old"
    exited = asyncio.Event()
    stale = process(code=1, stderr=STALE)
    stale.wait = AsyncMock(side_effect=exited.wait)
    spawn.side_effect = [stale, process(assistant("must not run"))]
    ctx = request(picture())
    job = asyncio.create_task(adapter.invoke("", "ctx", context=ctx))
    async with asyncio.timeout(5):
        while not stale.wait.await_count:
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)  # stderr is read; only the exit is missing
        exited.set()
        for _ in range(ticks):
            await asyncio.sleep(0)
        if action == "cancel":
            await adapter.cancel(context=ctx)
        else:
            await adapter.close()
        with pytest.raises(CancelledByAdapterError if action == "cancel" else RuntimeError):
            await job
    spawn.assert_awaited_once()


@pytest.mark.parametrize("action", ["cancel", "close"])
async def test_stop_just_as_a_failed_run_is_reaped_is_reported(adapter, spawn, action):
    # The same Python 3.11 fault, in the reap after the CLI reported an error.
    reaped = asyncio.Event()
    proc = process({"type": "result", "is_error": True, "result": "private"}, code=None)
    proc.wait = AsyncMock(side_effect=reaped.wait)
    spawn.return_value = proc
    ctx = request(picture())
    job = asyncio.create_task(adapter.invoke("", "ctx", context=ctx))
    async with asyncio.timeout(5):
        while not proc.wait.await_count:
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        reaped.set()
        if action == "cancel":
            await adapter.cancel(context=ctx)
        else:
            await adapter.close()
        error = CancelledByAdapterError if action == "cancel" else RuntimeError
        with pytest.raises(error, match="cancelled" if action == "cancel" else "closed"):
            await job


@pytest.mark.parametrize("action", ["cancel", "close"])
async def test_stop_during_spawn_reaps_late_process_before_stdin(attached, spawn, action):
    adapter, part = attached
    entered, release = asyncio.Event(), asyncio.Event()
    proc = process(code=None)

    async def delayed(*args, **kwargs):
        entered.set()
        await release.wait()
        return proc

    spawn.side_effect = delayed
    ctx = request(part)
    async with asyncio.timeout(5):
        task = asyncio.create_task(adapter.invoke("", context=ctx))
        await entered.wait()
        asyncio.get_running_loop().call_soon(release.set)
        if action == "cancel":
            await adapter.cancel(context=ctx)
        else:
            await adapter.close()
        with pytest.raises(CancelledByAdapterError if action == "cancel" else RuntimeError):
            await task
    proc.stdin.write.assert_not_called()
    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()


async def test_close_waits_for_decoder_without_spawning(attached, spawn, monkeypatch):
    adapter, part = attached
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    original = adapter._read_message

    def decode(ctx):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return original(ctx)

    monkeypatch.setattr(adapter, "_read_message", decode)
    async with asyncio.timeout(5):
        task = asyncio.create_task(adapter.invoke("", context=request(part)))
        await entered.wait()
        loop.call_soon(release.set)
        await adapter.close()
        with pytest.raises(RuntimeError, match="closed"):
            await task
    spawn.assert_not_called()


async def test_independent_contexts_and_queued_cancel(adapter, spawn):
    first, second = process(assistant("one")), process(assistant("two"))
    spawn.side_effect = [first, second]
    a, b = picture(), picture("blue")
    outer = adapter.stream("", "a", context=request(a, task="a"))
    async with asyncio.timeout(5):
        assert await anext(outer) == "one"
        queued = request(b, task="queued")
        waiting = asyncio.create_task(adapter.invoke("", "a", context=queued))
        try:
            assert await adapter.invoke("", "b", context=request(b, task="b")) == "two"
            await adapter.cancel(context=queued)
            with pytest.raises(CancelledByAdapterError):
                await waiting
        finally:
            await outer.aclose()
            await asyncio.gather(waiting, return_exceptions=True)
    assert spawn.await_count == 2
    for proc, source in ((first, a), (second, b)):
        payload = json.loads(proc.stdin.write.call_args.args[0])
        assert base64.b64decode(payload["message"]["content"][0]["source"]["data"]) == source.raw


async def test_stale_retry_has_no_fresh_budget(adapter, spawn, monkeypatch):
    loop = asyncio.get_running_loop()
    clock = loop.time
    offset = 0
    monkeypatch.setattr(loop, "time", lambda: clock() + offset)
    adapter._sessions["ctx"] = "old"
    first = process(code=1, stderr=STALE)
    second = process(assistant("too late"))
    spawn.side_effect = [first, second]
    original = adapter._forget_stale_session

    def forget(context):
        nonlocal offset
        original(context)
        offset += adapter.timeout + 1

    monkeypatch.setattr(adapter, "_forget_stale_session", forget)
    with pytest.raises(AgentTimeoutError):
        await adapter.invoke("", "ctx", context=request(picture()))
    spawn.assert_awaited_once()


async def test_paused_image_timeout_cannot_cancel_consumer(adapter, spawn):
    adapter.timeout = 0.5
    stopped = asyncio.Event()
    proc = process(assistant("first"), assistant("late"), code=None)
    proc.kill.side_effect = stopped.set
    spawn.return_value = proc
    stream = adapter.stream("", context=request(picture()))
    async with asyncio.timeout(5):
        assert await anext(stream) == "first"
        await stopped.wait()
        with pytest.raises(AgentTimeoutError):
            await anext(stream)
    proc.wait.assert_awaited_once()
