"""Files from Codex: prompt, reply, retries, stop order and privacy."""

import asyncio
import json
import os
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from a2a.types import Message, Part

from a2a_adapter import CodexAdapter, build_agent_card, load_adapter
from a2a_adapter._file_output import OUTPUT_TYPES
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError

SECRET = "private-content-5b0e"
FOLDER = re.compile(r"\.a2a-out-[^/`\s]+/files")
NOTHING = "Codex returned no visible output"
STALE = "Error: thread/resume failed: no rollout found for thread id old (code -32600)"


def _record(kind, **values):
    return json.dumps({"type": kind, **values}).encode() + b"\n"


def _said(*texts):
    return _record("thread.started", thread_id="new") + b"".join(
        _record("item.completed", item={"type": "agent_message", "text": text}) for text in texts
    )


def _run(stdout=None, *, err="", code=0, **files):
    """One run of the fake: what it prints and the files it leaves in the outbox."""
    return (_said("done") if stdout is None else stdout, err.encode(), code), files


class FakeCodex:
    """Stands in for create_subprocess_exec; ``log`` holds ``(event, outbox exists)``."""

    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.runs = [_run()]  # one per run; the last one repeats
        self.argvs: list[tuple[str, ...]] = []
        self.prompts: list[str] = []
        self.log: list[tuple[str, bool]] = []
        self.spawning, self.running = asyncio.Event(), asyncio.Event()
        self.spawn_gate, self.run_gate = asyncio.Event(), asyncio.Event()
        self.spawn_gate.set()
        self.run_gate.set()

    def folders(self) -> list[Path]:
        return sorted(self.workdir.glob(".a2a-out-*"))

    def note(self, event: str) -> None:
        self.log.append((event, bool(self.folders())))

    async def __call__(self, *argv, **kwargs):
        self.argvs.append(argv)
        self.note("spawn")
        self.spawning.set()
        await self.spawn_gate.wait()
        result, files = self.runs.pop(0) if len(self.runs) > 1 else self.runs[0]
        proc = MagicMock(returncode=None, pid=4444)

        async def communicate(input):
            prompt = input.decode()
            self.prompts.append(prompt)
            for name, data in files.items():
                (self.workdir / FOLDER.search(prompt).group() / name).write_bytes(data)
            self.running.set()
            await self.run_gate.wait()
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
        options = {"file_output": True, "cli_args": ["--sandbox", "workspace-write"], **options}
        return CodexAdapter(str(workdir), session_store_path=store, **options)

    return build


@pytest.fixture
async def codex(workdir, monkeypatch):
    fake = FakeCodex(workdir)
    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", fake)
    return fake


def _ctx(*parts, task="task"):
    parts = parts or (Part(text="Export it"),)
    return SimpleNamespace(task_id=task, message=Message(parts=parts))


def _files(reply):
    return [(part.filename, part.raw) for part in reply.files]


def test_option_and_card(workdir):
    config = {"adapter": "codex", "working_dir": str(workdir)}
    assert load_adapter(config).get_metadata().output_modes == ["text"]
    on = load_adapter(config | {"file_output": True})
    assert list(build_agent_card(on).default_output_modes) == ["text", *OUTPUT_TYPES]
    assert on._rejects_attachments  # files go out, not in
    with pytest.raises(ValueError, match="file_output must be a boolean."):
        load_adapter(config | {"file_output": "yes"})
    with pytest.raises(ValueError, match="file_output requires a working_dir."):
        load_adapter(config | {"file_output": True, "working_dir": ""})


@pytest.mark.parametrize("args", [["--cd=x"], ["-Cx"], ["--worktree"], ["--remote=ws://x"]])
def test_codex_must_run_where_the_folder_is(make, args):
    with pytest.raises(ValueError, match="Codex file output requires local exec in working_dir"):
        make(cli_args=args)
    assert make(file_output=False, cli_args=args).cli_args == args


@pytest.mark.parametrize(
    ("options", "warned"),
    [
        ({"cli_args": []}, True),
        ({"cli_args": ["--model", "x", "-c", "model=y"]}, True),
        ({"cli_args": [], "file_output": False}, False),
        ({"cli_args": [], "bypass_approvals": True}, False),
        ({"cli_args": ["--sandbox=workspace-write"]}, False),
        ({"cli_args": ["-s", "workspace-write"]}, False),
        ({"cli_args": ["-sworkspace-write"]}, False),
        ({"cli_args": ["--approve-for-me"]}, False),
        ({"cli_args": ["--dangerously-bypass-approvals-and-sandbox"]}, False),
        ({"cli_args": ["-c", 'sandbox_mode="workspace-write"']}, False),
        ({"cli_args": ["--config=sandbox_mode=workspace-write"]}, False),
    ],
)
def test_warns_when_no_option_lets_codex_write(make, caplog, monkeypatch, options, warned):
    monkeypatch.delenv("A2A_CODEX_BYPASS_APPROVALS", raising=False)
    make(**options)
    assert ("--sandbox workspace-write" in caplog.text) is warned


@pytest.mark.parametrize("resumed", [False, True])
async def test_prompt_and_files(make, codex, workdir, resumed):
    adapter = make()
    if resumed:
        adapter._sessions["ctx"] = "new"
    codex.runs = [_run(**{"b.csv": b"1,2", "a.pdf": b"%PDF"})]
    reply = await adapter.invoke("Export it", "ctx", context=_ctx())
    assert reply == "done" and _files(reply) == [("a.pdf", b"%PDF"), ("b.csv", b"1,2")]
    folder = FOLDER.search(codex.prompts[0]).group()
    assert codex.prompts == [
        "Export it\n\n"
        f"If the user should get a file from you, save the finished file in `{folder}`. "
        "Everything in that folder is sent to the user when you finish, and the folder exists "
        "only for this message. Leave it empty if no file is needed. "
        "If you cannot write there, say so."
    ]
    plain = make(file_output=False)._build_command("", "ctx" if resumed else None)
    assert codex.argvs == [tuple(plain.args)] and ("resume" in plain.args) is resumed
    assert list(workdir.iterdir()) == [] and adapter._sessions["ctx"] == "new"


async def test_nothing_changes_without_the_option(make, codex):
    assert await make(file_output=False).invoke("hello", "ctx", context=_ctx()) == "done"
    assert codex.prompts == ["hello"] and codex.log == [("spawn", False)]


async def test_no_file_gives_a_plain_reply(make, codex):
    reply = await make().invoke("hello", "ctx", context=_ctx())
    assert reply.messages == ("done",) and reply.files == ()


@pytest.mark.parametrize("said", [("one", "two"), ("one", "two", " \n")])
async def test_progress_stays_and_the_note_goes_into_the_last_message(
    make, codex, monkeypatch, said
):
    monkeypatch.setattr("a2a_adapter._file_output.MAX_FILE_BYTES", 3)
    codex.runs = [_run(_said(*said), **{"big.sql": b"1234", "ok.csv": b"123"})]
    reply = await make().invoke("", "ctx", context=_ctx())
    assert reply.messages == ("one", "two\n\n[Not sent: `big.sql` (over 10 MiB)]")
    assert _files(reply) == [("ok.csv", b"123")]


async def test_reply_without_text(make, codex, workdir, monkeypatch):
    monkeypatch.setattr("a2a_adapter._file_output.MAX_FILE_BYTES", 3)
    adapter = make()
    finished = _said() + _record("turn.completed")
    codex.runs = [_run(finished, a=b"1"), _run(finished, b=b"1234"), _run(finished)]
    reply = await adapter.invoke("", "ctx", context=_ctx())
    assert reply.messages == () and _files(reply) == [("a", b"1")]
    reply = await adapter.invoke("", "ctx", context=_ctx())
    assert reply.messages == ("[Not sent: `b` (over 10 MiB)]",) and reply.files == ()
    with pytest.raises(RuntimeError, match=NOTHING):
        await adapter.invoke("", "ctx", context=_ctx())
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize("attached", [False, True])
@pytest.mark.parametrize("reply", ["done", None])
async def test_completed_turn_after_reconnect_keeps_files(make, codex, attached, reply):
    adapter = make(file_input=True)
    parts = [Part(text="Export it")]
    if attached:
        parts.append(Part(raw=b"x", media_type="text/plain"))
    records = _record("error", message="Reconnecting... 1/5")
    records += _said(reply) if reply else _said()
    codex.runs = [_run(records + _record("turn.completed"), report=b"ok")]
    answer = await adapter.invoke("Export it", "ctx", context=_ctx(*parts))
    assert answer == (reply or "") and _files(answer) == [("report", b"ok")]
    assert len(codex.argvs) == 1 and adapter._sessions["ctx"] == "new"


@pytest.mark.parametrize("attached", [False, True])
@pytest.mark.parametrize(
    "result",
    [
        _run(_said() + _record("error", message="boom"), a=b"1"),
        _run(_said("half") + _record("error", message="boom"), a=b"1"),
        _run(_said("done") + _record("turn.completed") + _record("error"), a=b"1"),
        _run(_said(), a=b"1"),
        _run(_said("half") + _record("turn.failed", error={"message": "boom"}), a=b"1"),
        _run(_said("half"), code=1, err="boom", a=b"1"),
        _run(b"", a=b"1"),
    ],
    ids=["error", "error-after-text", "late-error", "interrupted", "turn-failed", "exit", "silent"],
)
async def test_a_failed_run_sends_no_file(make, codex, workdir, result, attached):
    codex.runs = [result]
    parts = [Part(text="Export it")]
    if attached:
        parts.append(Part(raw=b"x", media_type="text/plain"))
    adapter = make(file_input=True)
    with pytest.raises(UserFacingError if attached else RuntimeError):
        await adapter.invoke("Export it", "ctx", context=_ctx(*parts))
    assert "ctx" not in adapter._sessions
    assert len(codex.argvs) == 1 and list(workdir.iterdir()) == []


@pytest.mark.parametrize(
    "stale",
    [
        _run(b"", err=STALE, code=1),
        _run(b"", code=1),
        _run(_record("error", message=STALE), a=b"left behind"),
    ],
    ids=["stderr", "silent", "exit-0"],
)
@pytest.mark.parametrize("file_output", [False, True])
async def test_text_only_retries_are_the_same_with_and_without_the_option(
    make, codex, stale, file_output
):
    if not file_output:
        stale = (stale[0], {})
    adapter = make(file_output=file_output)
    adapter._sessions["ctx"] = "old"
    codex.runs = [stale, _run()]
    reply = await adapter.invoke("hello", "ctx", context=_ctx())
    assert reply == "done" and not reply.files
    assert ["resume" in argv for argv in codex.argvs] == [True, False]
    assert codex.prompts[0] == codex.prompts[1]
    assert adapter._sessions["ctx"] == "new"


@pytest.mark.parametrize("attached", [False, True])
async def test_retry_collects_only_the_successful_attempt(make, codex, attached):
    adapter = make(file_input=True)
    adapter._sessions["ctx"] = "old"
    parts = [Part(text="Export it")]
    if attached:
        parts.append(Part(raw=b"x", media_type="text/plain"))
    codex.runs = [
        _run(_record("error", message=STALE), old=b"discard"),
        _run(new=b"keep"),
    ]
    reply = await adapter.invoke("Export it", "ctx", context=_ctx(*parts))
    assert codex.prompts[0] == codex.prompts[1]
    assert reply == "done" and _files(reply) == [("new", b"keep")]


async def test_text_only_errors_are_the_same_with_and_without_the_option(make, codex, caplog):
    codex.runs = [_run(b"", err="disk full", code=3)]
    shown = []
    for file_output in (False, True):
        caplog.clear()
        with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as caught:
            await make(file_output=file_output).invoke("hello", "ctx", context=_ctx())
        commands = [r.getMessage() for r in caplog.records if "Executing command" in r.getMessage()]
        shown.append((type(caught.value), str(caught.value), commands))
    assert shown[0] == shown[1]
    assert "exit code 3: disk full" in shown[0][1] and len(shown[0][2]) == 1


async def test_attached_files_and_output_together(make, codex, workdir):
    codex.runs = [_run(**{"out.csv": b"1"})]
    parts = [Part(text="Convert"), Part(raw=b"x", media_type="text/plain")]
    reply = await make(file_input=True).invoke("", "ctx", context=_ctx(*parts))
    assert _files(reply) == [("out.csv", b"1")]
    prompt = codex.prompts[0]
    assert prompt.index("Convert") < prompt.index(".a2a-files-") < prompt.index(".a2a-out-")
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize("action", ["cancel", "close", "caller", "timeout"])
@pytest.mark.parametrize("when", ["lock", "create", "spawn", "run", "read"])
@pytest.mark.parametrize("attached", [False, True])
async def test_a_stop_ends_codex_before_the_folder_goes(
    make, codex, workdir, monkeypatch, when, action, attached
):
    adapter = make(file_input=True, timeout=0.3 if action == "timeout" else 30)
    parts = [Part(text="x")] + [Part(raw=b"x", media_type="text/plain")] * attached
    ctx = _ctx(*parts)
    codex.runs = [_run(**{"out.csv": b"1"})]
    loop, entered, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    lock = adapter._get_context_lock("ctx")
    if when == "lock":
        await lock.acquire()
        loop.call_later(0.05, entered.set)
    elif when in ("create", "read"):
        name = {"create": "mkdir", "read": "listdir"}[when]
        real = getattr(os, name)

        def slow(path, *args, **kwargs):
            if (when == "read" and isinstance(path, int)) or str(path).endswith("files"):
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(f"a2a_adapter._file_output.os.{name}", slow)
    elif when == "spawn":
        entered = codex.spawning
        codex.spawn_gate.clear()
    else:
        entered = codex.running
        codex.run_gate.clear()

    async with asyncio.timeout(10):
        job = asyncio.create_task(adapter.invoke("x", "ctx", context=ctx))
        await entered.wait()
        # What was blocked goes on only after the stop.
        delay = 0.5 if action == "timeout" else 0.05
        loop.call_later(delay, release.set)
        loop.call_later(delay, codex.spawn_gate.set)
        if action == "cancel":
            await adapter.cancel(context=ctx)
        elif action == "close":
            await adapter.close()
        elif action == "caller":
            job.cancel()
        error = {
            "cancel": CancelledByAdapterError,
            "close": RuntimeError,
            "caller": asyncio.CancelledError,
            "timeout": AgentTimeoutError,
        }[action]
        with pytest.raises(error):
            await job
    assert list(workdir.iterdir()) == []
    stopped = [("spawn", True), ("kill", True), ("reaped", True)]
    assert codex.log == {"spawn": stopped, "run": stopped, "read": [("spawn", True)]}.get(when, [])
    if when == "lock":
        lock.release()
    assert not lock.locked()


async def test_a_timeout_during_the_retry_starts_no_second_process(make, codex, monkeypatch):
    adapter = make(timeout=0.2)
    adapter._sessions["ctx"] = "old"
    codex.runs = [_run(b"", err=STALE, code=1), _run()]
    forget = adapter._forget_stale_session

    def slow(key):
        # Blocks the event loop, so the timer cannot fire before the next start.
        threading.Event().wait(0.3)
        forget(key)

    monkeypatch.setattr(adapter, "_forget_stale_session", slow)
    with pytest.raises(AgentTimeoutError):
        await adapter.invoke("x", "ctx", context=_ctx())
    assert len(codex.argvs) == 1


@pytest.mark.parametrize("close_during", ["first", "second"])
async def test_close_owns_both_direct_calls_in_one_conversation(
    make, codex, workdir, monkeypatch, close_during
):
    adapter = make()
    queued = asyncio.Event()
    get_lock = adapter._get_context_lock

    def track_waiter(key):
        lock = get_lock(key)
        if lock.locked():
            queued.set()
        return lock

    monkeypatch.setattr(adapter, "_get_context_lock", track_waiter)
    codex.run_gate.clear()
    if close_during == "first":
        codex.spawn_gate.clear()
    async with asyncio.timeout(5):
        first = asyncio.create_task(adapter.invoke("first", "ctx"))
        await codex.spawning.wait()
        second = asyncio.create_task(adapter.invoke("second", "ctx"))
        try:
            await queued.wait()
            if close_during == "second":
                await codex.running.wait()
                codex.spawning.clear()
                codex.spawn_gate.clear()
                codex.run_gate.set()
                assert await first == "done"
                await codex.spawning.wait()
            # The OS hands back the child only after close() has started.
            asyncio.get_running_loop().call_soon(codex.spawn_gate.set)
            await adapter.close()
            assert codex.log[-2:] == [("kill", True), ("reaped", True)]
            assert list(workdir.iterdir()) == []
            for job in (first, second) if close_during == "first" else (second,):
                with pytest.raises(RuntimeError, match="Adapter is closed"):
                    await job
        finally:
            codex.spawn_gate.set()
            codex.run_gate.set()
            await asyncio.gather(first, second, return_exceptions=True)


async def test_conversations_have_folders_of_their_own(make, codex, workdir):
    codex.run_gate.clear()
    codex.runs = [_run(a=b"1"), _run(b=b"2")]
    adapter = make()
    async with asyncio.timeout(5):
        first = asyncio.create_task(adapter.invoke("A", "a", context=_ctx(task="a")))
        await codex.running.wait()
        second = asyncio.create_task(adapter.invoke("B", "b", context=_ctx(task="b")))
        while len(codex.prompts) < 2:
            await asyncio.sleep(0.01)
        assert len(codex.folders()) == 2
        codex.run_gate.set()
        assert [_files(r) for r in await asyncio.gather(first, second)] == [
            [("a", b"1")],
            [("b", b"2")],
        ]
    assert list(workdir.iterdir()) == []


async def test_the_debug_log_holds_no_file_content_or_path(make, codex, workdir, caplog):
    codex.runs = [_run(**{"out.csv": SECRET.encode()})]
    with caplog.at_level("DEBUG"):
        await make().invoke("Export it", "ctx", context=_ctx())
    for private in (SECRET, ".a2a-out-", "out.csv"):
        assert private not in caplog.text
