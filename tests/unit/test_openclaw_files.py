"""Files sent to OpenClaw: a real process stands in for the CLI."""

import asyncio
import contextlib
import json
import os
import re
import sys
import threading
import traceback
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from a2a.types import Message, Part
from PIL import Image

from a2a_adapter import OpenClawAdapter, build_agent_card, load_adapter
from a2a_adapter import _file_input, _image_input, base_adapter
from a2a_adapter._file_input import FILE_SUFFIXES
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations import openclaw as openclaw_module
from tests.process_helpers import cancel_and_wait, is_alive, wait_dead

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the fake CLI needs a shebang line")

SECRET = "private-content-91d4"
FAILED = "OpenClaw file request failed (RuntimeError)"

# Answers as told in replies.json, by the prompt's first line. Each run saves what it saw,
# and "events" lists in order when the runs started, were asked to stop, stopped and ended.
FAKE_OPENCLAW = r"""
import json, os, re, signal, subprocess, sys, time

here = os.path.dirname(os.path.abspath(__file__))

def note(event):
    with open(f"{here}/events", "a") as f:
        f.write(event + "\n")

def events():
    with open(f"{here}/events") as f:
        return f.read().split("\n")

prompt = sys.stdin.read()
name = prompt.split("\n")[0]
with open(f"{here}/replies.json") as f:
    replies = json.load(f)
reply = replies.get(name) or replies["*"]
stop = reply.get("stop", 0)

def on_term(*_):
    signal.signal(signal.SIGTERM, signal.SIG_DFL)  # a second one ends it at once
    note(f"term {name}")
    time.sleep(stop)
    note(f"stopped {name}")
    os._exit(143)

signal.signal(signal.SIGTERM, on_term if stop >= 0 else signal.SIG_IGN)
seen = {"argv": sys.argv[1:], "prompt": prompt, "cwd": os.getcwd(), "pids": [os.getpid()]}
seen["files"] = [open(p, "rb").read().hex() for p in re.findall(r"^- (.+)$", prompt, re.M)]
if reply.get("hang"):
    null = subprocess.DEVNULL
    tool = subprocess.Popen(["sleep", "30"], stdout=null, stderr=null, start_new_session=True)
    seen["pids"].append(tool.pid)
note(f"start {name}")
with open(f"{here}/{os.getpid()}.tmp", "w") as f:
    json.dump(seen, f)
os.rename(f"{here}/{os.getpid()}.tmp", f"{here}/{time.time_ns()}.run")
if reply.get("hang"):
    time.sleep(30)
deadline = time.time() + 10
wanted = reply.get("until", "")  # an event, or a file the test creates
while wanted and wanted not in events() and not os.path.exists(f"{here}/{wanted}"):
    if time.time() > deadline:
        sys.exit("never came: " + wanted)
    time.sleep(0.01)
note(f"end {name}")
print(reply.get("out", json.dumps({"payloads": [{"text": "done"}]})))
print(reply.get("err", ""), file=sys.stderr)
sys.exit(reply.get("code", 0))
"""


class FakeOpenClaw:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir()
        self.spawned: list[int] = []  # PIDs a test noted, of runs that may not get to save theirs
        self.path = root / "openclaw"
        self.path.write_text(f"#!{sys.executable}\n{FAKE_OPENCLAW}")
        self.path.chmod(0o755)
        self.reply()

    def reply(self, _by_prompt=None, **reply) -> None:
        (self.root / "replies.json").write_text(json.dumps({"*": reply, **(_by_prompt or {})}))

    @property
    def runs(self) -> list[dict]:
        return [json.loads(path.read_text()) for path in sorted(self.root.glob("*.run"))]

    @property
    def pids(self) -> list[int]:
        return self.spawned + [pid for run in self.runs for pid in run["pids"]]

    @property
    def events(self) -> list[str]:
        path = self.root / "events"
        return path.read_text().splitlines() if path.exists() else []

    async def started(self, count: int = 1) -> dict:
        while len(runs := self.runs) < count:
            await asyncio.sleep(0.01)
        for pid in runs[count - 1]["pids"][1:]:
            os.killpg(pid, 0)  # conftest's guard has to see it before it is an orphan
        return runs[count - 1]


@pytest.fixture
def cli(tmp_path):
    return FakeOpenClaw(tmp_path / "cli")


@pytest.fixture
def workdir(tmp_path):
    path = tmp_path / "workspace"
    path.mkdir()
    return path


@pytest.fixture
def make(workdir, cli):
    def build(cls=OpenClawAdapter, **options):
        options = {"working_directory": str(workdir), "file_input": True, **options}
        return cls(session_id="s", openclaw_path=str(cli.path), **options)

    return build


def _file(data=SECRET.encode(), media_type="text/plain"):
    return Part(raw=data, media_type=media_type, filename="../private-name.txt")


def _picture(fmt="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (2, 2), "red").save(buffer, format=fmt)
    return Part(raw=buffer.getvalue(), media_type=f"image/{fmt.lower()}", filename="../x.png")


def _ctx(*parts, task="task"):
    return SimpleNamespace(task_id=task, message=Message(parts=parts))


ATTACHED = (Part(text="Read it"), _file())


def _send(adapter, text, context_id="ctx", *, file=True):
    """One message as a task. Its text is also its task ID."""
    context = _ctx(Part(text=text), *[_file()] * file, task=text)
    return asyncio.create_task(adapter.invoke(text, context_id, context=context))


def _lock(adapter, context_id="ctx"):
    key = "" if adapter.local else adapter._context_id_to_session_id(context_id)
    return adapter._get_context_lock(key)


# ──── Options and card ────


def test_options_and_card(workdir):
    config = {"adapter": "openclaw", "working_directory": str(workdir)}
    off = load_adapter(config)
    assert off._rejects_attachments
    assert off.get_metadata().input_modes == ["text"]
    on = load_adapter(config | {"file_input": True})
    assert not on._rejects_attachments
    card = build_agent_card(on)
    assert list(card.default_input_modes) == ["text", *FILE_SUFFIXES]
    assert list(card.default_output_modes) == ["text"]
    some = load_adapter(config | {"file_input": True, "file_mime_types": ["TEXT/csv"]})
    assert some.get_metadata().input_modes == ["text", "text/csv"]
    images = load_adapter(config | {"image_input": True})
    assert not images._rejects_attachments
    static = ["image/png", "image/jpeg", "image/webp", "image/gif"]
    assert list(build_agent_card(images).default_input_modes) == ["text", *static]
    both = load_adapter(
        config
        | {"image_input": True, "image_mime_types": ["image/webp", "IMAGE/png"]}
        | {"file_input": True, "file_mime_types": ["text/csv"]}
    )
    assert both.get_metadata().input_modes == ["text", "image/png", "image/webp", "text/csv"]
    for options, error in [
        ({"image_input": 1}, "image_input must be a boolean."),
        ({"image_mime_types": ["image/png"]}, "requires image_input=True."),
        ({"image_input": True, "image_mime_types": ["image/bmp"]}, "supported image types."),
        ({"file_input": "yes"}, "file_input must be a boolean."),
        ({"file_mime_types": ["text/csv"]}, "requires file_input=True."),
        ({"file_input": True, "file_mime_types": ["application/pdf"]}, "supported file types."),
    ]:
        with pytest.raises(ValueError, match=re.escape(error)):
            load_adapter(config | options)


def test_new_options_are_keyword_only():
    with pytest.raises(TypeError):
        OpenClawAdapter(None, None, "low", 600, "openclaw", *([None] * 9), False, False, True)


class ReadsFilesItself(OpenClawAdapter):
    _rejects_attachments = False

    async def invoke(self, user_input, context_id=None, **kwargs):
        raw = kwargs["context"].message.parts[-1].raw.decode()
        return await super().invoke(f"{user_input}: {raw}", context_id, **kwargs)

    def get_metadata(self):
        metadata = super().get_metadata()
        metadata.input_modes = ["text", "image/png"]
        return metadata


async def test_a_subclass_that_reads_files_itself_keeps_working(cli, workdir):
    adapter = ReadsFilesItself(openclaw_path=str(cli.path), working_directory=str(workdir))
    assert list(build_agent_card(adapter).default_input_modes) == ["text", "image/png"]
    assert await adapter.invoke("Read it", "ctx", context=_ctx(*ATTACHED)) == "done"
    assert [run["prompt"] for run in cli.runs] == [f"Read it: {SECRET}"]
    assert list(workdir.iterdir()) == []


# ──── Input ────

ARGV = ["agent", "--message-file", "-", "--json", "--session-id", "s-ctx", "--thinking", "low"]


@pytest.mark.parametrize("relative", [False, True])
async def test_prompt_and_files(make, cli, workdir, monkeypatch, relative):
    if relative:
        monkeypatch.chdir(workdir.parent)
    adapter = make(**({"working_directory": "workspace"} if relative else {}))
    parts = [Part(text="Compare"), _file(b"# x", "text/markdown"), Part(text="now"), _file()]
    assert await adapter.invoke("ignored", "ctx", context=_ctx(*parts)) == "done"
    (run,) = cli.runs
    folder = re.search(r"- (.*)/0\.md", run["prompt"])[1]
    assert os.path.dirname(folder) == str(workdir)
    assert run["prompt"] == (
        "Compare\nnow\n\n"
        "The user attached these files, in this order. They exist only for this message. "
        "Read them before answering. If you cannot read one, say so instead of guessing:\n"
        f"- {folder}/0.md\n- {folder}/1.txt"
    )
    assert run["files"] == [b"# x".hex(), SECRET.encode().hex()]
    assert run["argv"] == ARGV
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize("file_input", [False, True])
async def test_a_text_message_is_unchanged(make, cli, file_input):
    adapter = make(file_input=file_input)
    assert await adapter.invoke("hello", "ctx", context=_ctx(Part(text="hello"))) == "done"
    (run,) = cli.runs
    assert (run["argv"], run["prompt"]) == (ARGV, "hello")


@pytest.mark.parametrize(
    ("parts", "error"),
    [
        ([_file()], "OpenClaw requires a text prompt alongside files."),
        ([Part(text=" \n"), _file()], "OpenClaw requires a text prompt alongside files."),
        (
            [Part(text="hi"), _file(), _file(b"%PDF-1.7\n%%EOF", "application/pdf")],
            "Missing or unsupported file MIME type.",
        ),
    ],
)
async def test_a_bad_message_never_starts_openclaw(make, cli, workdir, parts, error):
    with pytest.raises(UserFacingError, match=re.escape(error)):
        await make().invoke("not a substitute", "ctx", context=_ctx(*parts))
    assert cli.runs == [] and list(workdir.iterdir()) == []


async def test_images_and_text_files_keep_their_order(make, cli, workdir):
    pictures = [_picture(fmt) for fmt in ("PNG", "JPEG", "WEBP", "GIF")]
    csv = _file(b"a,b", "text/csv")
    parts = [pictures[0], Part(text="Match?"), csv, *pictures[1:]]
    assert await make(image_input=True).invoke("", "ctx", context=_ctx(*parts)) == "done"
    (run,) = cli.runs
    paths = re.findall(r"^- (.+)$", run["prompt"], re.MULTILINE)
    assert [os.path.basename(p) for p in paths] == ["0.png", "1.csv", "2.jpg", "3.webp", "4.gif"]
    assert all(p.startswith(f"{workdir}/.a2a-files-") for p in paths)
    assert run["files"] == [part.raw.hex() for part in parts if part.HasField("raw")]
    assert run["prompt"].startswith("Match?\n\nThe user attached these files")
    assert run["argv"] == ARGV
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize(
    ("parts", "error"),
    [
        ([_picture()], "OpenClaw requires a text prompt alongside images."),
        ([Part(text="hi"), _picture(), _file()], "Missing or unsupported image MIME type."),
        ([Part(text="hi"), _picture("GIF")], "Missing or unsupported image MIME type."),
        ([Part(text="hi"), _picture(), Part(raw=b"bad", media_type="image/png")], "Invalid"),
        (
            [Part(text="hi"), Part(raw=_picture().raw[:-20], media_type="image/png"), _picture()],
            "Invalid, truncated, or incorrectly labeled image.",
        ),
    ],
    ids=["no text", "text file", "other type", "broken", "truncated"],
)
async def test_a_bad_image_message_never_starts_openclaw(make, cli, workdir, parts, error):
    adapter = make(file_input=False, image_input=True, image_mime_types=["image/png"])
    with pytest.raises(UserFacingError, match=error):
        await adapter.invoke("", "ctx", context=_ctx(*parts))
    assert cli.runs == [] and list(workdir.iterdir()) == []


async def test_images_are_decoded_one_message_at_a_time_off_the_event_loop(make, monkeypatch):
    adapter = make(image_input=True)
    loop, entered, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    decoding, most = [], []
    real = _image_input._decode_error

    def slow(*args):
        decoding.append(args)
        most.append(len(decoding))
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        error = real(*args)
        decoding.pop()
        return error

    monkeypatch.setattr(_image_input, "_decode_error", slow)
    async with asyncio.timeout(15):
        turns = [
            asyncio.create_task(
                adapter.invoke("", name, context=_ctx(Part(text=name), _picture(), task=name))
            )
            for name in ("one", "two")
        ]
        await entered.wait()
        # A text message of another conversation is not held up.
        assert await _send(adapter, "hello", "three", file=False) == "done"
        assert most == [1]
        release.set()
        assert await asyncio.gather(*turns) == ["done", "done"]
    assert most == [1, 1]


async def test_media_output_with_a_file(make, cli):
    url = "https://cdn.example.com/x.png"
    payloads = [{"text": "see"}, {"mediaUrl": url}, {"text": "done"}]
    cli.reply(out=json.dumps({"payloads": payloads}))
    reply = await make(media_output=True).invoke("", "ctx", context=_ctx(*ATTACHED))
    assert [(part.text, part.url) for part in reply] == [("see", ""), ("", url), ("done", "")]


# ──── Failures ────


async def test_a_reply_without_payloads_completes_empty(make, cli):
    cli.reply(out='{"payloads": []}')
    assert await make().invoke("", "ctx", context=_ctx(*ATTACHED)) == ""


@pytest.mark.parametrize(
    "reply",
    [
        {"out": "", "err": f"openclaw: cannot read {SECRET}", "code": 1},
        {"out": json.dumps({"error": SECRET}), "code": 1},
        {"out": json.dumps({"error": SECRET, "payloads": [{"text": "partial"}]})},
        {"out": json.dumps([SECRET])},
        {"out": f"no JSON, {SECRET}"},
        {"out": " \n", "err": " "},
    ],
    ids=["stderr", "exit 1", "error in exit 0", "wrong JSON", "no JSON", "blank"],
)
async def test_a_failed_file_message_stays_private(make, cli, workdir, caplog, reply):
    cli.reply(**reply)
    with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as caught:
        await make().invoke("", "ctx", context=_ctx(*ATTACHED))
    assert type(caught.value) is RuntimeError and str(caught.value) == FAILED
    # An error reporter would find the original there.
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    shown = "".join(traceback.format_exception(caught.value)) + caplog.text
    for private in (SECRET, ".a2a-", str(workdir), "Read it", "no JSON", "exit code"):
        assert private not in shown
    assert len(cli.runs) == 1 and list(workdir.iterdir()) == []


@pytest.mark.parametrize(
    ("local", "message", "advice"),
    [
        (False, "Gateway not reachable at ws://x", "Could not reach OpenClaw's Gateway."),
        (True, "Cannot admit agent --local for x", "OpenClaw refused a --local run"),
    ],
)
async def test_a_turn_openclaw_did_not_start_keeps_its_advice(
    make, cli, workdir, local, message, advice
):
    cli.reply(out=json.dumps({"ok": False, "error": {"message": message}}), code=1)
    with pytest.raises(UserFacingError, match=re.escape(advice)):
        await make(local=local).invoke("", "ctx", context=_ctx(*ATTACHED))
    assert list(workdir.iterdir()) == []


async def test_a_missing_executable_is_named_as_for_text(make, cli, workdir):
    cli.path.unlink()
    adapter, shown = make(), []
    for parts in (ATTACHED[:1], ATTACHED):
        with pytest.raises(FileNotFoundError) as caught:
            await adapter.invoke("Read it", "ctx", context=_ctx(*parts))
        shown.append(str(caught.value))
    assert shown[0] == shown[1] and f"not found at '{cli.path}'" in shown[0]
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize("problem", ["missing", "read-only"])
async def test_a_working_directory_that_cannot_hold_files(make, cli, workdir, problem):
    if problem == "missing":
        workdir.rmdir()
    elif os.geteuid() == 0:
        pytest.skip("root can write anywhere")
    else:
        workdir.chmod(0o500)
    error = {"missing": "FileNotFoundError", "read-only": "PermissionError"}[problem]
    try:
        with pytest.raises(RuntimeError) as caught:
            await make().invoke("", "ctx", context=_ctx(*ATTACHED))
    finally:
        if problem == "read-only":
            workdir.chmod(0o700)
    assert str(caught.value) == f"Could not save the files ({error})"
    assert cli.runs == []


# ──── Order ────


@pytest.mark.parametrize(
    ("first_file", "second_file"),
    [(True, True), (True, False), (False, True)],
    ids=["files", "text after file", "file after text"],
)
@pytest.mark.parametrize(
    ("local", "contexts"),
    [(False, ("a", "a")), (False, (None, None)), (True, ("a", "b"))],
    ids=["same conversation", "no conversation", "local"],
)
async def test_messages_wait_for_each_other(
    make, cli, workdir, first_file, second_file, local, contexts
):
    cli.reply({"one": {"until": "go"}})
    adapter = make(local=local)
    async with asyncio.timeout(15):
        first = _send(adapter, "one", contexts[0], file=first_file)
        await cli.started()
        second = _send(adapter, "two", contexts[1], file=second_file)
        await asyncio.sleep(0.3)
        assert cli.events == ["start one"]
        # The files of a message that waits are not on disk yet.
        assert len(list(workdir.iterdir())) == first_file
        (cli.root / "go").touch()
        assert await asyncio.gather(first, second) == ["done", "done"]
    assert cli.events == ["start one", "end one", "start two", "end two"]
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize("second_file", [True, False])
async def test_conversations_run_at_the_same_time(make, cli, workdir, second_file):
    # Each run ends only once the other one has started.
    cli.reply({"one": {"until": "start two"}, "two": {"until": "start one"}})
    adapter = make()
    async with asyncio.timeout(15):
        turns = [_send(adapter, "one", "a"), _send(adapter, "two", "b", file=second_file)]
        assert await asyncio.gather(*turns) == ["done", "done"]
    files = {run["prompt"].split("\n")[0]: len(run["files"]) for run in cli.runs}
    assert files == {"one": 1, "two": int(second_file)}
    assert list(workdir.iterdir()) == []


async def test_waiting_counts_towards_the_timeout_only_with_files(make, cli, workdir):
    adapter = make(timeout=0.3)
    async with asyncio.timeout(15):
        async with _lock(adapter):
            text = _send(adapter, "text", file=False)
            with pytest.raises(AgentTimeoutError):
                await _send(adapter, "file")
            await asyncio.sleep(0.3)
            assert not text.done()
            adapter.timeout = 30  # for the run itself
        assert await text == "done"
    assert cli.events == ["start text", "end text"] and list(workdir.iterdir()) == []


# ──── Stops ────

STOPS = {
    "cancel": CancelledByAdapterError,
    "timeout": AgentTimeoutError,
    "close": RuntimeError,
    "ctrl-c": RuntimeError,
    "caller-gone-twice": asyncio.CancelledError,
}


async def _stop(adapter, turn, stop):
    if stop == "cancel":
        await adapter.cancel(context=SimpleNamespace(task_id="stop me"))
    elif stop == "close":
        await adapter.close()
    elif stop == "ctrl-c":
        adapter.kill_children_now()
    elif stop == "caller-gone-twice":
        turn.cancel()
        await asyncio.sleep(0.05)
        turn.cancel()


@pytest.fixture
def removals(cli, monkeypatch):
    """What was still there each time a folder was removed: live processes, or a free lock."""
    found = []
    remove = _file_input._remove_files

    def check_first(cleanup):
        # wait_dead(), since a killed process takes a moment to go.
        alive = [pid for pid in cli.pids if not asyncio.run(wait_dead(pid, timeout=1))]
        found.append((alive, found_lock().locked()))
        remove(cleanup)

    def found_lock():
        return _lock(check_first.adapter)

    monkeypatch.setattr(_file_input, "_remove_files", check_first)

    def watch(adapter):
        check_first.adapter = adapter
        return found

    return watch


@pytest.mark.parametrize("stop", STOPS)
@pytest.mark.parametrize("cli_does", ["stops", "ignores", "local"])
async def test_the_folder_and_the_lock_go_after_the_last_process(
    make, cli, workdir, removals, stop, cli_does
):
    cli.reply(hang=True, stop=-1 if cli_does == "ignores" else 0.4)
    adapter = make(local=cli_does == "local", timeout=2 if stop == "timeout" else 30)
    if cli_does == "ignores":
        adapter._stop_grace = 0.3
    found = removals(adapter)
    async with asyncio.timeout(20):
        turn = _send(adapter, "stop me")
        try:
            pids = (await cli.started())["pids"]
            assert len(list(workdir.iterdir())) == 1
            await _stop(adapter, turn, stop)
            with pytest.raises(STOPS[stop]):
                await turn
            async with _lock(adapter):  # what the conversation's next message waits for
                assert not any(is_alive(pid) for pid in pids)
                assert list(workdir.iterdir()) == []
        finally:
            await cancel_and_wait(turn)
    assert found == [([], True)]
    asked = ["term stop me", "stopped stop me"] if cli_does == "stops" else []
    assert cli.events == ["start stop me", *asked]


@pytest.fixture
def file_work(monkeypatch):
    """The steps of handling files that began, in order."""
    begun = []

    def note(owner, name):
        real = getattr(owner, name)

        def noted(*args):
            begun.append(name)
            return real(*args)

        monkeypatch.setattr(owner, name, noted)

    note(openclaw_module, "read_files")
    note(_file_input, "_write_files")
    return begun


@pytest.mark.parametrize("stop", ["cancel", "ctrl-c"])
@pytest.mark.parametrize("behind", ["text", "file"])
async def test_a_stop_while_waiting_for_the_conversation(
    make, cli, workdir, file_work, stop, behind
):
    cli.reply({"first": {"until": "go", "stop": 0.2}})
    adapter = make()
    async with asyncio.timeout(15):
        first = _send(adapter, "first", file=behind == "file")
        await cli.started()
        waiting = _send(adapter, "stop me")
        await asyncio.sleep(0.05)
        await _stop(adapter, waiting, stop)
        with pytest.raises(STOPS[stop], match="is closed" if stop == "ctrl-c" else None):
            await waiting
        if stop == "cancel":  # the running one goes on
            (cli.root / "go").touch()
            assert await first == "done"
        else:
            with pytest.raises(RuntimeError):
                await first
    assert len(cli.runs) == 1 and list(workdir.iterdir()) == []
    assert file_work == (["read_files", "_write_files"] if behind == "file" else [])  # first's


@pytest.mark.parametrize("stop", STOPS)
async def test_a_stop_while_waiting_for_another_messages_check(make, cli, workdir, file_work, stop):
    adapter = make(timeout=0.3 if stop == "timeout" else 30)
    async with asyncio.timeout(15):
        async with adapter._decode_lock:
            turn = _send(adapter, "stop me")
            await asyncio.sleep(0.05)
            assert _lock(adapter).locked()
            await _stop(adapter, turn, stop)
            if stop != "ctrl-c":
                with pytest.raises(STOPS[stop]):
                    await turn
        if stop == "ctrl-c":
            with pytest.raises(RuntimeError, match="is closed"):
                await turn
        async with _lock(adapter):
            assert file_work == [] and cli.runs == [] and list(workdir.iterdir()) == []


@pytest.mark.parametrize("stop", STOPS)
@pytest.mark.parametrize("during", ["check", "decode", "save"])
async def test_a_stop_waits_for_file_work(make, cli, workdir, file_work, monkeypatch, stop, during):
    loop, entered, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    owner, name = {
        "check": (openclaw_module, "read_files"),
        "decode": (_image_input, "_decode_error"),
        "save": (_file_input, "_write_files"),
    }[during]
    real = getattr(owner, name)

    def slow(*args):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(10)
        return real(*args)

    monkeypatch.setattr(owner, name, slow)
    adapter = make(image_input=True, timeout=0.3 if stop == "timeout" else 30)
    context = _ctx(Part(text="stop me"), _file(), _picture(), task="stop me")
    async with asyncio.timeout(15):
        turn = asyncio.create_task(adapter.invoke("", "ctx", context=context))
        await entered.wait()
        stopping = asyncio.create_task(_stop(adapter, turn, stop))
        await asyncio.sleep(0.5)
        # The next message has to wait until the worker is done, whatever the caller does.
        assert _lock(adapter).locked()
        release.set()
        await stopping
        with pytest.raises(STOPS[stop]):
            await turn
        async with _lock(adapter):
            assert cli.runs == [] and list(workdir.iterdir()) == []
    assert ("_write_files" in file_work) == (during == "save")


@pytest.mark.parametrize("stop", STOPS)
async def test_a_stop_while_openclaw_is_starting(make, cli, workdir, removals, monkeypatch, stop):
    """The process exists, but its spawn has not returned yet."""
    cli.reply(hang=True, stop=0.2)
    spawned, release = asyncio.Event(), asyncio.Event()
    real = base_adapter.create_subprocess_exec

    async def late(*args, **kwargs):
        proc = await real(*args, **kwargs)
        cli.spawned.append(proc.pid)
        spawned.set()
        await release.wait()
        return proc

    monkeypatch.setattr(base_adapter, "create_subprocess_exec", late)
    adapter = make(timeout=0.5 if stop == "timeout" else 30)
    found = removals(adapter)
    async with asyncio.timeout(15):
        turn = _send(adapter, "stop me")
        try:
            await spawned.wait()
            stopping = asyncio.create_task(_stop(adapter, turn, stop))
            await asyncio.sleep(0.8)
            assert _lock(adapter).locked() and len(list(workdir.iterdir())) == 1
            release.set()
            await stopping
            with pytest.raises(STOPS[stop]):
                await turn
            async with _lock(adapter):
                assert cli.spawned and not any(is_alive(pid) for pid in cli.pids)
                assert list(workdir.iterdir()) == []
        finally:
            release.set()
            await cancel_and_wait(turn)
    assert found == [([], True)]


async def test_a_message_goes_through_after_a_canceled_one(make, cli, workdir):
    cli.reply({"stop me": {"hang": True, "stop": 0.2}})
    adapter = make()
    async with asyncio.timeout(15):
        turn = _send(adapter, "stop me")
        await cli.started()
        after = _send(adapter, "next")
        await _stop(adapter, turn, "cancel")
        with contextlib.suppress(CancelledByAdapterError):
            await turn
        assert await after == "done"
    assert cli.events == [
        "start stop me",
        "term stop me",
        "stopped stop me",
        "start next",
        "end next",
    ]
    assert list(workdir.iterdir()) == []
