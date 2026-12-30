"""Text files for Claude Code: prompt, private storage, cleanup order and privacy."""

import asyncio
import json
import re
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from a2a.types import Part

from a2a_adapter import ClaudeCodeAdapter, build_agent_card, load_adapter
from a2a_adapter._file_input import FILE_SUFFIXES
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError

from .test_claude_image_input import (
    DONE,
    INIT,
    REFUSED,
    STALE,
    assistant,
    document,
    picture,
    process,
    request,
)

SECRET = "private-content-3e52"
CSV = Part(raw=f"a,b\n{SECRET},2\n".encode(), media_type="text/csv", filename="../name.csv")
LOG = Part(raw=b"line\n", media_type="text/x-log; charset=utf-8")
READ = Part(text="Read it")
LISTED = re.compile(r"^- (.*\.a2a-files-.*)$", re.M)


@pytest.fixture
def workdir(tmp_path):
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def make(tmp_path, workdir):
    def build(**options):
        store = str(tmp_path / "sessions.json")
        options = {"file_input": True, **options}
        return ClaudeCodeAdapter(str(workdir), session_store_path=store, **options)

    return build


@pytest.fixture
def claude(monkeypatch):
    """Record each run's content blocks and the files it could read when they arrived."""
    spawn = AsyncMock()
    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", spawn)
    spawn.runs = []
    spawn.seen = []

    def enqueue(*events, **options):
        proc = process(*events, **options)

        def receive(data):
            blocks = json.loads(data)["message"]["content"]
            texts = [block["text"] for block in blocks if block["type"] == "text"]
            paths = [Path(p) for text in texts for p in LISTED.findall(text)]
            assert all(path.is_absolute() for path in paths)
            spawn.seen.append((blocks, [(p.name, p.read_bytes()) for p in paths]))

        proc.stdin.write.side_effect = receive
        spawn.runs.append(proc)
        return proc

    spawn.side_effect = lambda *args, **kw: spawn.runs.pop(0)
    spawn.enqueue = enqueue
    return spawn


def test_options_and_card(workdir):
    config = {"adapter": "claude-code", "working_dir": str(workdir), "file_input": True}
    card = build_agent_card(load_adapter(config))
    assert list(card.default_input_modes) == ["text", "application/pdf", *FILE_SUFFIXES]
    some = load_adapter(config | {"file_mime_types": ["TEXT/CSV", "application/pdf"]})
    assert some.get_metadata().input_modes == ["text", "application/pdf", "text/csv"]
    with pytest.raises(ValueError, match="working_dir"):
        load_adapter(config | {"working_dir": ""})
    for arg in ("--worktree=other", "-w", "--remote"):
        with pytest.raises(ValueError, match="locally in working_dir"):
            load_adapter(config | {"cli_args": [arg]})
        only_pdf = {"file_mime_types": ["application/pdf"], "cli_args": [arg]}
        assert load_adapter(config | only_pdf).cli_args == [arg]  # nothing is saved for a PDF


@pytest.mark.parametrize("method", ["invoke", "stream"])
async def test_files_are_lent_for_one_turn(make, claude, workdir, method):
    adapter = make()
    claude.enqueue(assistant("ok"), DONE)
    ctx = request(Part(text="First"), CSV, READ, LOG)
    result = getattr(adapter, method)("not used", "ctx", context=ctx)
    assert (await result if method == "invoke" else [s async for s in result]) in ("ok", ["ok"])
    ((blocks, files),) = claude.seen
    assert files == [("0.csv", CSV.raw), ("1.log", LOG.raw)]
    assert [block["type"] for block in blocks] == ["text", "text"]
    assert blocks[0]["text"] == "First"
    assert blocks[1]["text"].startswith("Read it\n\nThe user attached these files, in this order.")
    assert "name.csv" not in json.dumps(blocks) and SECRET not in json.dumps(blocks)
    assert not any(".a2a-files-" in arg for arg in claude.await_args.args)
    assert not list(workdir.iterdir())


async def test_a_relative_working_dir_still_gives_absolute_paths(claude, workdir, monkeypatch):
    monkeypatch.chdir(workdir)
    adapter = ClaudeCodeAdapter(".", session_store_path="../s.json", file_input=True)
    claude.enqueue(assistant("ok"), DONE)  # the fixture refuses a relative path
    assert await adapter.invoke("", "ctx", context=request(READ, CSV)) == "ok"
    assert claude.seen[0][1] == [("0.csv", CSV.raw)]
    assert not list(workdir.iterdir())


async def test_text_files_images_and_pdfs_in_one_message(make, claude, workdir):
    adapter = make(image_input=True, file_output=True)
    claude.enqueue(assistant("ok"), DONE)
    ctx = request(document(), READ, CSV, picture())
    assert await adapter.invoke("", "ctx", context=ctx) == "ok"
    ((blocks, files),) = claude.seen
    assert files == [("0.csv", CSV.raw)]
    assert [block["type"] for block in blocks] == ["document", "text", "image", "text"]
    assert ".a2a-files-" in blocks[1]["text"] and ".a2a-out-" in blocks[3]["text"]
    assert not list(workdir.iterdir())


@pytest.mark.parametrize(
    ("parts", "reason"),
    [
        ([CSV], "text prompt alongside text files"),
        ([Part(text=" \n"), document(), CSV], "text prompt alongside text files"),
        ([READ, CSV, Part(raw=b"\xff", media_type="text/csv")], "UTF-8"),
        ([READ, Part(raw=b"PK", media_type="application/zip")], "unsupported file MIME"),
        ([READ, Part(url="https://example.com/a.csv", media_type="text/csv")], "URL"),
    ],
)
async def test_a_refused_message_never_reaches_claude(make, claude, workdir, parts, reason):
    with pytest.raises(UserFacingError, match=reason):
        await make().invoke("Read it", "ctx", context=request(*parts))
    claude.assert_not_awaited()
    assert not list(workdir.iterdir())


async def test_a_failed_write_stops_before_claude(make, claude, workdir, monkeypatch, caplog):
    def refuse(*_):
        raise OSError(f"{workdir}: {SECRET}")

    monkeypatch.setattr("a2a_adapter._file_input._write_private", refuse)
    with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as caught:
        await make().invoke("", "ctx", context=request(READ, CSV))
    claude.assert_not_awaited()
    assert not list(workdir.iterdir())
    assert SECRET not in caplog.text + str(caught.value)


async def test_a_stale_session_is_retried_with_the_same_files(make, claude, workdir):
    adapter = make()
    adapter._sessions["ctx"] = "old"
    claude.enqueue(code=1, stderr=STALE)
    claude.enqueue(assistant("ok"), DONE)
    assert await adapter.invoke("", "ctx", context=request(READ, CSV)) == "ok"
    first, second = claude.seen
    assert first == second and adapter._sessions["ctx"] == "new"
    assert not list(workdir.iterdir())


async def test_a_failure_stays_private(make, claude, workdir, caplog):
    claude.enqueue(INIT, assistant("partial"), code=1, stderr=f"{workdir}/.a2a-files-x {SECRET}")
    with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as caught:
        await make().invoke("", "ctx", context=request(READ, CSV))
    for private in (SECRET, ".a2a-files-"):
        assert private not in caplog.text + str(caught.value)
    assert not list(workdir.iterdir())


@pytest.mark.parametrize("media", [False, True])
async def test_only_a_turn_with_a_pdf_or_image_fails_for_a_refused_one(make, claude, media):
    """Claude refuses blocks, not files it reads: here it can only mean an earlier message."""
    claude.enqueue(REFUSED, assistant("answer"), DONE)
    ctx = request(READ, CSV, *([document()] if media else []))
    turn = make().invoke("", "ctx", context=ctx)
    if media:
        with pytest.raises(UserFacingError, match="could not process an attached file"):
            await turn
    else:
        assert (await turn).endswith("answer")


@pytest.mark.parametrize("stop", ["cancel", "close", "timeout", "disconnect"])
async def test_stop_while_paused_reaps_claude_before_cleanup(make, claude, workdir, stop):
    adapter = make(timeout=0.3 if stop == "timeout" else 30)
    proc = claude.enqueue(assistant("first"), assistant("late"), code=None)
    there = []

    async def reaped():
        there.append(bool(list(workdir.glob(".a2a-files-*/0.csv"))))
        return -9

    proc.wait.side_effect = reaped
    ctx = request(READ, CSV)
    stream = adapter.stream("", "ctx", context=ctx)
    async with asyncio.timeout(5):
        assert await anext(stream) == "first"
        assert list(workdir.glob(".a2a-files-*/0.csv"))
        if stop == "cancel":
            await adapter.cancel(context=ctx)
            with pytest.raises(CancelledByAdapterError):
                await anext(stream)
        elif stop == "close":
            await adapter.close()
        elif stop == "timeout":
            await asyncio.sleep(0.5)
            with pytest.raises(AgentTimeoutError):
                await anext(stream)
        await stream.aclose()
    proc.kill.assert_called_once()
    assert there and all(there)
    assert not list(workdir.iterdir())
