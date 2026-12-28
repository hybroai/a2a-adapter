"""Text files for Codex: prompt, private storage, cleanup order and privacy."""

import asyncio
import json
import os
import re
import tempfile
import threading
import traceback
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from a2a.types import Message, Part
from PIL import Image

from a2a_adapter import CodexAdapter, build_agent_card, load_adapter
from a2a_adapter._file_input import FILE_SUFFIXES
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError

SECRET = "private-content-91ab"
FOLDER = re.compile(r"\.a2a-files-[^/\s]+")
FAILED = "Codex could not process the attached files."
STALE = b"Error: thread/resume failed: no rollout found for thread id old (code -32600)\n"


def _record(kind, **values):
    return json.dumps({"type": kind, **values}).encode() + b"\n"


REPLY = _record("thread.started", thread_id="new") + _record(
    "item.completed", item={"type": "agent_message", "text": "done"}
)


def _file(data=SECRET.encode(), media_type="text/plain"):
    return Part(raw=data, media_type=media_type, filename="../private-name.txt")


def _picture():
    buffer = BytesIO()
    Image.new("RGB", (2, 2), "red").save(buffer, format="PNG")
    return Part(raw=buffer.getvalue(), media_type="image/png")


def _ctx(*parts, task="task"):
    parts = parts or (Part(text="Read it"), _file())
    return SimpleNamespace(task_id=task, message=Message(parts=parts))


class FakeCodex:
    """Stands in for create_subprocess_exec.

    ``log`` holds ``(event, files still exist)``. Tests check it in their own
    body: an assert raised in here would be swallowed by the code under test.
    """

    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.results = [(REPLY, b"", 0)]  # one per run; the last one repeats
        self.spawn_error = False
        self.gate = asyncio.Event()  # a run ends once this is set
        self.gate.set()
        self.running = asyncio.Event()
        self.argvs: list[tuple[str, ...]] = []
        self.prompts: list[str] = []
        self.contents: list[list[bytes]] = []
        self.log: list[tuple[str, bool]] = []

    def files(self) -> list[Path]:
        return sorted(self.workdir.glob(".a2a-files-*/[0-9]*"))

    def note(self, event: str) -> None:
        self.log.append((event, bool(self.files())))

    async def __call__(self, *argv, **kwargs):
        assert kwargs["cwd"] == str(self.workdir)
        self.argvs.append(argv)
        self.note("spawn")
        if self.spawn_error:
            raise OSError(f"{self.files()[0]}: {SECRET}")
        result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        proc = MagicMock(returncode=None, pid=4444)

        async def communicate(input):
            prompt = input.decode()
            self.prompts.append(prompt)
            listed = [line[2:] for line in prompt.splitlines() if FOLDER.search(line)]
            self.contents.append([(self.workdir / path).read_bytes() for path in listed])
            self.running.set()
            await self.gate.wait()
            proc.returncode = result[2]
            return result[:2]

        async def wait():
            await asyncio.sleep(0.01)
            self.note("reaped")

        proc.communicate, proc.wait = communicate, wait
        proc.kill = lambda: self.note("kill")
        return proc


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
        return CodexAdapter(str(workdir), session_store_path=store, **options)

    return build


@pytest.fixture
async def codex(workdir, monkeypatch):
    fake = FakeCodex(workdir)
    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", fake)
    return fake


def _expect_private(error: BaseException, caplog, workdir: Path) -> None:
    shown = "".join(traceback.format_exception(error)) + caplog.text
    for private in (SECRET, ".a2a-files-", str(workdir), "Read it"):
        assert private not in shown


def test_options_and_card(workdir):
    config = {"adapter": "codex", "working_dir": str(workdir)}
    off = load_adapter(config)
    assert off._rejects_attachments and off.get_metadata().input_modes == ["text"]
    on = load_adapter(config | {"file_input": True})
    assert not on._rejects_attachments
    assert list(build_agent_card(on).default_input_modes) == ["text", *FILE_SUFFIXES]
    both = load_adapter(
        config
        | {"image_input": True, "image_mime_types": ["image/png"]}
        | {"file_input": True, "file_mime_types": ["TEXT/csv"]}
    )
    assert both.get_metadata().input_modes == ["text", "image/png", "text/csv"]
    for options, error in [
        ({"file_input": "yes"}, "file_input must be a boolean."),
        ({"file_mime_types": ["text/csv"]}, "requires file_input=True."),
        ({"file_input": True, "file_mime_types": ["application/pdf"]}, "supported file types."),
        ({"file_input": True, "working_dir": ""}, "file_input requires a working_dir."),
    ]:
        with pytest.raises(ValueError, match=re.escape(error)):
            load_adapter(config | options)


@pytest.mark.parametrize(
    "args",
    [
        ["--cd", "x"],
        ["--cd=x"],
        ["-C", "x"],
        ["-Cx"],
        ["--worktree"],
        ["--remote=ws://x"],
        ["fork"],
    ],
)
def test_codex_must_run_where_the_files_are(make, args):
    with pytest.raises(ValueError, match="local exec in working_dir"):
        make(cli_args=args)
    assert make(file_input=False, cli_args=args).cli_args == args
    # Options that only look similar are fine.
    make(cli_args=["-c", "model=x", "--color", "never", "--image", "local.png"])


@pytest.mark.parametrize("resumed", [False, True])
async def test_prompt_files_and_reply(make, codex, workdir, resumed):
    adapter = make()
    if resumed:
        adapter._sessions["ctx"] = "new"
    parts = [Part(text="Compare"), _file(b"# x", "text/markdown"), Part(text="now"), _file()]
    assert await adapter.invoke("ignored", "ctx", context=_ctx(*parts)) == "done"

    folder = FOLDER.search(codex.prompts[0]).group()
    assert codex.prompts == [
        "Compare\nnow\n\n"
        "The user attached these files, in this order. They exist only for this message. "
        "Read them before answering. If you cannot read one, say so instead of guessing:\n"
        f"- {folder}/0.md\n- {folder}/1.txt"
    ]
    assert codex.contents == [[b"# x", SECRET.encode()]]
    expected = make(file_input=False)._build_command("", "ctx" if resumed else None)
    assert codex.argvs == [tuple(expected.args)]
    assert ("resume" in codex.argvs[0]) is resumed
    assert list(workdir.iterdir()) == []
    assert adapter._sessions["ctx"] == "new"


async def test_text_only_turn_is_unchanged(make, codex):
    assert await make().invoke("hello", "ctx", context=_ctx(Part(text="hello"))) == "done"
    assert codex.prompts == ["hello"] and codex.log == [("spawn", False)]


async def test_images_and_text_files_in_one_message(make, codex, workdir, tmp_path, monkeypatch):
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    image = _picture()
    seen = []
    original = codex.__call__

    async def spawn(*argv, **kwargs):
        seen.extend(Path(argv[i + 1]).read_bytes() for i, a in enumerate(argv) if a == "--image")
        return await original(*argv, **kwargs)

    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", spawn)
    adapter = make(image_input=True)
    parts = [_file(b"a,b", "text/csv"), Part(text="Match?"), image]
    assert await adapter.invoke("", context=_ctx(*parts)) == "done"
    assert seen == [image.raw] and codex.contents == [[b"a,b"]]
    assert codex.prompts[0].startswith("Match?\n\n") and "0.csv" in codex.prompts[0]
    # Only an image: the prompt gets no file list.
    assert await adapter.invoke("", context=_ctx(Part(text="Look"), image)) == "done"
    assert codex.prompts[1] == "Look"
    assert not list(temp.iterdir()) and not list(workdir.iterdir())


@pytest.mark.parametrize(
    ("parts", "error"),
    [
        ([_file()], "Codex requires a text prompt alongside files."),
        ([Part(text=" \n"), _file()], "Codex requires a text prompt alongside files."),
        ([Part(text="hi"), _file(), _file(b"\0")], "Files must be valid UTF-8 text"),
        ([Part(text="hi"), Part(url="https://x.invalid")], "URL attachments are not supported."),
        ([Part(text="hi"), _file(media_type="text/csv")], "unsupported file MIME type."),
        ([Part(text="hi"), _file(), _picture()], "unsupported file MIME type."),
    ],
)
async def test_bad_message_never_starts_codex(make, codex, workdir, parts, error):
    adapter = make(file_mime_types=["text/plain"])
    with pytest.raises(UserFacingError, match=re.escape(error)):
        await adapter.invoke("not a substitute", context=_ctx(*parts))
    assert codex.argvs == [] and list(workdir.iterdir()) == []


async def test_missing_thread_is_retried_once_with_the_same_files(make, codex, workdir):
    adapter = make()
    adapter._sessions["ctx"] = "old"
    codex.results = [(b"", STALE, 1), (REPLY, b"", 0)]
    assert await adapter.invoke("", "ctx", context=_ctx()) == "done"
    assert ["resume" in argv for argv in codex.argvs] == [True, False]
    assert codex.prompts[0] == codex.prompts[1]
    assert codex.contents == [[SECRET.encode()]] * 2
    assert list(workdir.iterdir()) == [] and adapter._sessions["ctx"] == "new"


@pytest.mark.parametrize("failure", ["spawn", "exit", "silent", "error", "timeout"])
async def test_failures_clean_up_and_stay_private(make, codex, workdir, failure, caplog):
    adapter = make(timeout=0.2 if failure == "timeout" else 30)
    adapter._sessions["ctx"] = "old"
    detail = f"{workdir}/.a2a-files-x/0.txt: {SECRET}"
    codex.results = [
        {
            "exit": (b"", detail.encode(), 3),
            "silent": (b"", b"", 1),
            "error": (_record("turn.failed", error={"message": detail}), b"", 0),
        }.get(failure, (REPLY, b"", 0))
    ]
    codex.spawn_error = failure == "spawn"
    if failure == "timeout":
        codex.gate.clear()
    error = AgentTimeoutError if failure == "timeout" else UserFacingError
    with caplog.at_level("DEBUG"), pytest.raises(error) as caught:
        await adapter.invoke("", "ctx", context=_ctx())
    if failure != "timeout":
        assert str(caught.value) == FAILED
    assert len(codex.argvs) == 1 and adapter._sessions["ctx"] == "old"
    if failure == "timeout":
        assert codex.log == [("spawn", True), ("kill", True), ("reaped", True)]
    assert list(workdir.iterdir()) == []
    _expect_private(caught.value, caplog, workdir)


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file modes")
async def test_unwritable_working_directory(make, codex, workdir, caplog):
    workdir.chmod(0o500)
    try:
        with caplog.at_level("DEBUG"), pytest.raises(UserFacingError) as caught:
            await make().invoke("", context=_ctx())
    finally:
        workdir.chmod(0o700)
    assert str(caught.value) == FAILED and codex.argvs == []
    _expect_private(caught.value, caplog, workdir)


@pytest.mark.parametrize("action", ["cancel", "close"])
@pytest.mark.parametrize("when", ["write", "run"])
async def test_stop_removes_the_files_after_codex_is_reaped(
    make, codex, workdir, monkeypatch, when, action
):
    adapter, ctx = make(), _ctx()
    loop, entered, release = asyncio.get_running_loop(), codex.running, threading.Event()
    if when == "run":
        codex.gate.clear()
    else:
        entered, real_open = asyncio.Event(), os.open

        def slow_open(path, *args, **kwargs):
            if str(path).endswith("0.txt"):
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(os, "open", slow_open)
    async with asyncio.timeout(10):
        job = asyncio.create_task(adapter.invoke("", "ctx", context=ctx))
        await entered.wait()
        loop.call_later(0.05, release.set)
        await (adapter.cancel(context=ctx) if action == "cancel" else adapter.close())
        assert list(workdir.iterdir()) == []
        with pytest.raises(CancelledByAdapterError if action == "cancel" else RuntimeError):
            await job
    expected = [("spawn", True), ("kill", True), ("reaped", True)] if when == "run" else []
    assert codex.log == expected


async def test_cancel_leaves_another_conversations_files(make, codex, workdir):
    codex.gate.clear()
    adapter = make()
    a, b = _ctx(task="a"), _ctx(Part(text="B"), _file(b"b"), task="b")
    async with asyncio.timeout(5):
        left = asyncio.create_task(adapter.invoke("", "a", context=a))
        right = asyncio.create_task(adapter.invoke("", "b", context=b))
        while len(codex.contents) < 2:
            await asyncio.sleep(0.01)
        await adapter.cancel(context=a)
        with pytest.raises(CancelledByAdapterError):
            await left
        assert [path.read_bytes() for path in codex.files()] == [b"b"]
        codex.gate.set()
        assert await right == "done"
    assert list(workdir.iterdir()) == []
