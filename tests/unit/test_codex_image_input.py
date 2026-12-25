"""Image-only Codex boundaries. The loopback suite also opens files in a real child."""

import asyncio
import base64
import json
import os
import stat
import tempfile
import threading
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from a2a.types import Message, Part
from PIL import Image

from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations.codex import CodexAdapter
from a2a_adapter.loader import load_adapter
from a2a_adapter.server import build_agent_card


def _picture(fmt="PNG", color="red"):
    buf = BytesIO()
    Image.new("RGB", (2, 2), color).save(buf, format=fmt)
    return Part(raw=buf.getvalue(), media_type=f"image/{fmt.lower()}", filename="../../same.png")


def _ctx(task_id="task", *parts):
    return SimpleNamespace(
        task_id=task_id,
        message=Message(parts=parts or [Part(text="before"), _picture(), Part(text="after")]),
    )


def _process(stdout=b"", stderr=b"", code: int | None = 0):
    proc = MagicMock(returncode=code)
    proc.communicate = AsyncMock(return_value=(stdout, stderr))
    proc.wait = AsyncMock()
    return proc


def _record(kind, **values):
    return json.dumps({"type": kind, **values}).encode() + b"\n"


_REPLY = _record("thread.started", thread_id="new") + _record(
    "item.completed", item={"type": "agent_message", "text": "done"}
)
_STALE = "thread not found: old"
# What codex 0.162.1 prints, after an unrelated line of an MCP client.
_REAL_STALE = (
    b"ERROR rmcp::transport::worker: worker quit\n"
    b"Error: thread/resume: thread/resume failed: no rollout found for thread id old (code -32600)\n"
)


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    root = tmp_path / "temp with spaces"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return CodexAdapter(
        str(tmp_path), session_store_path=str(tmp_path / "sessions.json"), image_input=True
    )


@pytest.fixture
def spawn(monkeypatch):
    fake = AsyncMock()
    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", fake)
    return fake


def _paths(argv):
    return [Path(argv[i + 1]) for i, value in enumerate(argv) if value == "--image"]


def test_loader_modes_and_managed_options(tmp_path):
    config = dict(adapter="codex", working_dir=str(tmp_path), image_input=True)
    instance = load_adapter(dict(config, image_mime_types=["image/jpeg"]))
    assert list(build_agent_card(instance).default_input_modes) == ["text", "image/jpeg"]
    assert not instance.supports_streaming()
    for arg in ("--image=file", "-ifile", "-i", "--remote=ws://private.invalid", "fork"):
        with pytest.raises(ValueError, match="local"):
            load_adapter(dict(config, cli_args=[arg]))


@pytest.mark.parametrize("fields", [{}, {"message": ""}])
async def test_empty_error_after_text_does_not_save_session(adapter, spawn, fields):
    spawn.return_value = _process(_REPLY + _record("error", **fields))
    with pytest.raises(UserFacingError):
        await adapter.invoke("", "ctx", context=_ctx())
    spawn.assert_awaited_once()
    assert "ctx" not in adapter._sessions
    assert not _paths(spawn.await_args.args)[0].parent.exists()


async def test_duck_typed_image_only_message_cannot_borrow_a_prompt(adapter, spawn):
    ctx = SimpleNamespace(task_id="image", message=SimpleNamespace(parts=[_picture()]))
    with pytest.raises(UserFacingError, match="text prompt"):
        await adapter.invoke("unrelated caller text", context=ctx)
    spawn.assert_not_called()


async def test_rejection_before_staging(adapter, spawn, tmp_path):
    disabled = CodexAdapter(str(tmp_path), session_store_path=str(tmp_path / "session.json"))
    with pytest.raises(UserFacingError, match="not enabled"):
        await disabled.invoke("text", context=_ctx())
    for parts in [
        [_picture()],
        [Part(text=" \n"), _picture()],
        [Part(text="text"), Part(url="https://private.invalid")],
        [Part(text="text"), _picture(), Part(raw=b"bad", media_type="image/png")],
    ]:
        with pytest.raises(UserFacingError):
            await adapter.invoke("not a substitute", context=_ctx("a", *parts))
    assert not list(Path(tempfile.gettempdir()).iterdir())
    spawn.assert_not_called()


@pytest.mark.parametrize("channel", ["stderr", "real", "zero", "error"])
async def test_retry_keeps_same_private_files_and_stdin(adapter, spawn, channel, caplog):
    adapter._sessions["ctx"] = "old"
    first = {
        "stderr": _process(stderr=_STALE.encode(), code=1),
        "real": _process(stderr=_REAL_STALE, code=1),
        "zero": _process(_record("turn.failed", error={"message": _STALE})),
        "error": _process(_record("error", message=_STALE), code=1),
    }[channel]
    second = _process(_REPLY)
    images = [_picture(), _picture("JPEG", "blue"), _picture("GIF"), _picture("WEBP")]
    ctx = _ctx("a", Part(text="A"), images[0], Part(text="中"), *images[1:])
    attempts = []

    async def start(*argv, **kwargs):
        paths = _paths(argv)
        attempts.append(paths)
        assert argv[-1] == "-"
        assert [p.suffix for p in paths] == [".png", ".jpg", ".gif", ".webp"]
        assert [p.read_bytes() for p in paths] == [img.raw for img in images]
        assert len({p.parent for p in paths}) == 1
        assert all(p.is_absolute() and "same" not in p.name for p in paths)
        if os.name == "posix":
            assert stat.S_IMODE(paths[0].parent.stat().st_mode) == 0o700
            assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in paths)
        if len(attempts) == 1:
            assert argv[1:4] == ("exec", "resume", "old")
            return first
        assert "resume" not in argv
        return second

    spawn.side_effect = start
    with caplog.at_level("DEBUG"):
        assert await adapter.invoke("ignored", "ctx", context=ctx) == "done"
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert not attempts[0][0].parent.exists()
    assert str(attempts[0][0].parent) not in caplog.text
    assert adapter._sessions["ctx"] == "new"
    for proc in (first, second):
        proc.communicate.assert_awaited_once_with(input="A\n中".encode())
    spawn.side_effect = None
    spawn.return_value = _process(_REPLY)
    assert await adapter.invoke("ordinary", "ctx") == "done"
    assert not _paths(spawn.await_args.args)


@pytest.mark.parametrize(
    "failure",
    ["spawn", "parse", "silent", "wrong", "longer", "mixed", "started", "error", "signal", "pipe"],
)
async def test_cleanup_without_replay_or_diagnostics(adapter, spawn, failure, caplog):
    adapter._sessions["ctx"] = "old"
    ctx = _ctx()
    secret = base64.b64encode(ctx.message.parts[1].raw).decode()

    async def start(*argv, **kwargs):
        (path,) = _paths(argv)
        detail = f"{path}: {secret}"
        if failure == "spawn":
            raise OSError(detail)
        if failure == "pipe":
            proc = _process(code=None)
            proc.communicate.side_effect = OSError(detail)
            return proc
        return {
            "parse": _process(b"not-json"),
            "silent": _process(code=1),
            "wrong": _process(stderr=b"thread not found: other", code=1),
            "longer": _process(stderr=_REAL_STALE.replace(b"id old", b"id old-2"), code=1),
            "mixed": _process(_record("error", message="busy"), _REAL_STALE, 1),
            "started": _process(_record("turn.started"), _REAL_STALE, 1),
            "error": _process(_REPLY + _record("error", message=detail)),
            "signal": _process(stderr=_STALE.encode(), code=-9),
        }[failure]

    spawn.side_effect = start
    with caplog.at_level("DEBUG"), pytest.raises(UserFacingError) as exc:
        await adapter.invoke("", "ctx", context=ctx)
    spawn.assert_awaited_once()
    folder = _paths(spawn.await_args.args)[0].parent
    assert not folder.exists()
    assert adapter._sessions["ctx"] == "old"
    assert secret not in caplog.text + str(exc.value)
    assert str(folder) not in caplog.text + str(exc.value)


async def test_staging_rejects_comma_and_cleans_partial_write(
    adapter, spawn, monkeypatch, tmp_path
):
    root = tmp_path / "private,storage"
    root.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "tempdir", str(root))
        with pytest.raises(UserFacingError, match="comma"):
            await adapter.invoke("", context=_ctx())
        assert not list(root.iterdir())
    real_open = os.open
    failed = []

    def fail_second(path, *args, **kwargs):
        if str(path).endswith("1.png"):
            failed.append(Path(path).parent)
            raise OSError("private storage failure")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", fail_second)
    with pytest.raises(UserFacingError):
        await adapter.invoke("", context=_ctx("a", Part(text="text"), _picture(), _picture()))
    assert len(failed) == 1 and not failed[0].exists()
    spawn.assert_not_called()


@pytest.mark.parametrize("when", ["write", "spawn", "retry", "running"])
@pytest.mark.parametrize("action", ["cancel", "close"])
async def test_stop_owns_cleanup_through_late_completion(adapter, spawn, monkeypatch, when, action):
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), asyncio.Event()
    release_writer = threading.Event()
    paths = []
    ctx = _ctx()
    if when == "retry":
        adapter._sessions["ctx"] = "old"
    if when == "write":
        original = adapter._stage_images

        def stage(*args):
            paths.extend(map(Path, original(*args)))
            loop.call_soon_threadsafe(entered.set)
            assert release_writer.wait(4)
            assert paths[0].exists()
            return [str(p) for p in paths]

        monkeypatch.setattr(adapter, "_stage_images", stage)
    proc = _process(code=None)

    async def running(**kwargs):
        entered.set()
        await asyncio.Future()

    async def start(*argv, **kwargs):
        paths.extend(_paths(argv))
        if "resume" in argv:
            return _process(stderr=_STALE.encode(), code=1)
        if when == "running":
            proc.communicate.side_effect = running
        else:
            entered.set()
            await release.wait()
        return proc

    spawn.side_effect = start
    async with asyncio.timeout(6):
        job = asyncio.create_task(adapter.invoke("", "ctx", context=ctx))
        await entered.wait()
        assert paths[0].exists()
        loop.call_soon(release.set)
        loop.call_soon(release_writer.set)
        if action == "close":
            await adapter.close()
        else:
            await adapter.cancel(context=ctx)
        assert not paths[0].parent.exists()
        with pytest.raises(RuntimeError if action == "close" else CancelledByAdapterError):
            await job
    if when == "write":
        spawn.assert_not_called()
    else:
        proc.kill.assert_called_once()
        proc.wait.assert_awaited_once()
        if when != "running":
            proc.communicate.assert_not_called()


async def test_concurrent_cancel_isolation(adapter, spawn):
    entered, resume = asyncio.Event(), asyncio.Event()
    paths = []

    async def start(*argv, **kwargs):
        paths.extend(_paths(argv))
        p = _process(code=None)

        async def run(**kwargs):
            if len(paths) == 2:
                entered.set()
            await resume.wait()
            p.returncode = 0
            return _REPLY, b""

        p.communicate.side_effect = run
        return p

    spawn.side_effect = start
    a, b = _ctx("a"), _ctx("b", _picture(color="blue"), Part(text="B"))
    async with asyncio.timeout(5):
        left = asyncio.create_task(adapter.invoke("", "first", context=a))
        right = asyncio.create_task(adapter.invoke("", "second", context=b))
        await entered.wait()
        assert paths[0].parent != paths[1].parent
        await adapter.cancel(context=a)
        with pytest.raises(CancelledByAdapterError):
            await left
        assert [p.read_bytes() for p in paths if p.exists()] == [b.message.parts[0].raw]
        resume.set()
        assert await right == "done"
    assert all(not p.parent.exists() for p in paths)


async def test_retry_does_not_reset_deadline(adapter, spawn, monkeypatch):
    loop = asyncio.get_running_loop()
    clock = loop.time
    offset = 0
    monkeypatch.setattr(loop, "time", lambda: clock() + offset)
    adapter._sessions["ctx"] = "old"
    original = adapter._forget_stale_session

    def forget(key):
        nonlocal offset
        original(key)
        offset += adapter.timeout + 1

    monkeypatch.setattr(adapter, "_forget_stale_session", forget)
    spawn.return_value = _process(stderr=_STALE.encode(), code=1)
    with pytest.raises(AgentTimeoutError):
        await adapter.invoke("", "ctx", context=_ctx())
    spawn.assert_awaited_once()
    assert not _paths(spawn.await_args.args)[0].parent.exists()
