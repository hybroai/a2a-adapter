"""Files in and out of headless dsh: a real process stands in for the CLI."""

import asyncio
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

from a2a_adapter import DeepSeekHarnessHeadlessAdapter, build_agent_card, load_adapter
from a2a_adapter import _file_input, _file_output
from a2a_adapter._file_input import FILE_SUFFIXES
from a2a_adapter._file_output import OUTPUT_TYPES
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations import deepseek_harness_headless
from tests.process_helpers import cancel_and_wait, wait_dead

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the fake CLI needs a shebang line")

SECRET = "private-content-6c02"
FAILED = "DeepSeek Harness could not process the attached files."
NOTHING = "DeepSeek Harness returned no visible output"

# Answers as told in replies.json, by the prompt's first line. Each run saves what it saw.
FAKE_DSH = r"""
import json, os, re, subprocess, sys, time

here = os.path.dirname(os.path.abspath(__file__))
prompt = sys.stdin.read()
with open(f"{here}/replies.json") as f:
    replies = json.load(f)
reply = replies.get(prompt.split("\n")[0]) or replies["*"]
seen = {"argv": sys.argv[1:], "prompt": prompt, "home": os.path.isdir(os.environ["DSH_HOME"])}
seen["files"] = [open(p, "rb").read().hex() for p in re.findall(r"^- (.+)$", prompt, re.M)]
seen["pids"] = [os.getpid()]
if reply.get("hang"):
    null = subprocess.DEVNULL
    tool = subprocess.Popen(["sleep", "30"], stdout=null, stderr=null, start_new_session=True)
    seen["pids"].append(tool.pid)
for name, data in reply.get("files", {}).items():
    with open(os.path.join(re.search("in `(.+)`", prompt)[1], name), "w") as f:
        f.write(data)
with open(f"{here}/{os.getpid()}.tmp", "w") as f:
    json.dump(seen, f)
os.rename(f"{here}/{os.getpid()}.tmp", f"{here}/{time.time_ns()}.run")
if reply.get("hang"):
    time.sleep(30)
print(reply.get("out", "done"))
print(reply.get("err", "dsh: reasoning:"), file=sys.stderr)
sys.exit(reply.get("code", 0))
"""


class FakeDsh:
    def __init__(self, root: Path) -> None:
        self._root = root
        root.mkdir()
        self.path = root / "dsh"
        self.path.write_text(f"#!{sys.executable}\n{FAKE_DSH}")
        self.path.chmod(0o755)
        self.reply()

    def reply(self, _by_prompt=None, **reply) -> None:
        (self._root / "replies.json").write_text(json.dumps({"*": reply, **(_by_prompt or {})}))

    @property
    def runs(self) -> list[dict]:
        return [json.loads(path.read_text()) for path in sorted(self._root.glob("*.run"))]

    async def started(self) -> dict:
        while not self.runs:
            await asyncio.sleep(0.01)
        return self.runs[0]


@pytest.fixture
def dsh(tmp_path):
    return FakeDsh(tmp_path / "cli")


@pytest.fixture
def workdir(tmp_path):
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def make(tmp_path, workdir, dsh):
    def build(cls=DeepSeekHarnessHeadlessAdapter, **options):
        options = {"working_dir": str(workdir), "dsh_home": str(tmp_path / "home"), **options}
        return cls(dsh_path=str(dsh.path), **options)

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


def _sent(reply):
    return [(part.filename, part.raw) for part in reply.files]


# ──── Options and card ────


def test_options_and_card(workdir):
    config = {"adapter": "deepseek-harness-headless", "working_dir": str(workdir)}
    off = load_adapter(config)
    assert off._rejects_attachments
    assert off.get_metadata().input_modes == off.get_metadata().output_modes == ["text"]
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
    out = load_adapter(config | {"file_output": True})
    assert out._rejects_attachments  # files go out, not in
    assert list(build_agent_card(out).default_output_modes) == ["text", *OUTPUT_TYPES]
    for options, error in [
        ({"file_input": "yes"}, "file_input must be a boolean."),
        ({"file_mime_types": ["text/csv"]}, "requires file_input=True."),
        ({"file_input": True, "file_mime_types": ["application/pdf"]}, "supported file types."),
        ({"file_input": True, "working_dir": ""}, "file_input requires a working_dir."),
        ({"image_input": 1}, "image_input must be a boolean."),
        ({"image_mime_types": ["image/png"]}, "requires image_input=True."),
        ({"image_input": True, "image_mime_types": ["image/bmp"]}, "supported image types."),
        ({"image_input": True, "working_dir": ""}, "image_input requires a working_dir."),
        ({"file_output": 1}, "file_output must be a boolean."),
        ({"file_output": True, "working_dir": ""}, "file_output requires a working_dir."),
    ]:
        with pytest.raises(ValueError, match=re.escape(error)):
            load_adapter(config | options)


def test_new_options_are_keyword_only(workdir):
    with pytest.raises(TypeError):
        DeepSeekHarnessHeadlessAdapter(str(workdir), *([None] * 11), True)


class ReadsFilesItself(DeepSeekHarnessHeadlessAdapter):
    _rejects_attachments = False

    async def invoke(self, user_input, context_id=None, **kwargs):
        raw = kwargs["context"].message.parts[-1].raw.decode()
        return await super().invoke(f"{user_input}: {raw}", context_id, **kwargs)

    def get_metadata(self):
        metadata = super().get_metadata()
        metadata.input_modes = ["text", "image/png"]
        return metadata


async def test_a_subclass_that_reads_files_itself_keeps_working(make, dsh, workdir):
    adapter = make(ReadsFilesItself)
    assert list(build_agent_card(adapter).default_input_modes) == ["text", "image/png"]
    assert await adapter.invoke("Read it", "ctx", context=_ctx(*ATTACHED)) == "done"
    assert [run["prompt"] for run in dsh.runs] == [f"Read it: {SECRET}"]
    assert list(workdir.iterdir()) == []


# ──── Input ────


@pytest.mark.parametrize("relative", [False, True])
async def test_prompt_and_files(make, dsh, workdir, monkeypatch, relative):
    if relative:
        monkeypatch.chdir(workdir.parent)
    adapter = make(file_input=True, **({"working_dir": "project"} if relative else {}))
    parts = [Part(text="Compare"), _file(b"# x", "text/markdown"), Part(text="now"), _file()]
    assert await adapter.invoke("ignored", "ctx", context=_ctx(*parts)) == "done"
    (run,) = dsh.runs
    folder = re.search(r"- (.*)/0\.md", run["prompt"])[1]
    assert os.path.dirname(folder) == str(workdir)
    assert run["prompt"] == (
        "Compare\nnow\n\n"
        "The user attached these files, in this order. They exist only for this message. "
        "Read them before answering. If you cannot read one, say so instead of guessing:\n"
        f"- {folder}/0.md\n- {folder}/1.txt"
    )
    assert run["files"] == [b"# x".hex(), SECRET.encode().hex()]
    assert run["argv"] == ["--profile", "headless"]
    assert run["home"]  # created for the first turn
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize("options", [{}, {"file_input": True}])
async def test_a_text_turn_is_unchanged(make, dsh, options):
    adapter = make(**options)
    assert await adapter.invoke("hello", "ctx", context=_ctx(Part(text="hello"))) == "done"
    (run,) = dsh.runs
    assert (run["argv"], run["prompt"]) == (["--profile", "headless"], "hello")


@pytest.mark.parametrize(
    ("parts", "error"),
    [
        ([_file()], "DeepSeek Harness requires a text prompt alongside files."),
        ([Part(text=" \n"), _file()], "DeepSeek Harness requires a text prompt alongside files."),
        (
            [Part(text="hi"), _file(b"%PDF-1.7\n%%EOF", "application/pdf")],
            "Missing or unsupported file MIME type.",
        ),
    ],
)
async def test_a_bad_message_leaves_nothing_behind(make, dsh, workdir, tmp_path, parts, error):
    adapter = make(file_input=True, file_output=True)
    with pytest.raises(UserFacingError, match=re.escape(error)):
        await adapter.invoke("not a substitute", "ctx", context=_ctx(*parts))
    assert dsh.runs == [] and list(workdir.iterdir()) == []
    assert not (tmp_path / "home").exists()


async def test_an_empty_task_is_refused_with_file_output_too(make, dsh):
    with pytest.raises(ValueError, match="non-empty task"):
        await make(file_output=True).invoke(" \n", "ctx", context=_ctx(Part(text=" \n")))
    assert dsh.runs == []


async def test_images_and_text_files_keep_their_order(make, dsh, workdir):
    pictures = [_picture(fmt) for fmt in ("PNG", "JPEG", "WEBP", "GIF")]
    csv = _file(b"a,b", "text/csv")
    parts = [pictures[0], Part(text="Match?"), csv, *pictures[1:]]
    adapter = make(image_input=True, file_input=True)
    assert await adapter.invoke("", "ctx", context=_ctx(*parts)) == "done"
    (run,) = dsh.runs
    names = re.findall(r"^- .*/\.a2a-files-[^/]+/(.+)$", run["prompt"], re.MULTILINE)
    assert names == ["0.png", "1.csv", "2.jpg", "3.webp", "4.gif"]
    assert run["files"] == [part.raw.hex() for part in parts if part.HasField("raw")]
    assert run["prompt"].startswith("Match?\n\nThe user attached these files")
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize(
    ("parts", "error"),
    [
        ([_picture()], "DeepSeek Harness requires a text prompt alongside images."),
        ([Part(text="hi"), _picture(), _file()], "Missing or unsupported image MIME type."),
        ([Part(text="hi"), _picture("GIF")], "Missing or unsupported image MIME type."),
        ([Part(text="hi"), _picture(), Part(raw=b"bad", media_type="image/png")], "Invalid"),
    ],
    ids=["no text", "text file", "other type", "broken"],
)
async def test_a_bad_image_message_never_starts_dsh(make, dsh, workdir, parts, error):
    adapter = make(image_input=True, image_mime_types=["image/png"])
    with pytest.raises(UserFacingError, match=error):
        await adapter.invoke("", "ctx", context=_ctx(*parts))
    assert dsh.runs == [] and list(workdir.iterdir()) == []


async def test_images_are_decoded_one_message_at_a_time_off_the_event_loop(make, dsh, monkeypatch):
    adapter = make(image_input=True)
    loop, entered, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    decoding, most = [], []
    real = deepseek_harness_headless.read_files

    def slow(context, *args):
        decoding.append(context)
        most.append(len(decoding))
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        files = real(context, *args)
        decoding.remove(context)
        return files

    monkeypatch.setattr(deepseek_harness_headless, "read_files", slow)
    async with asyncio.timeout(10):
        turns = [
            asyncio.create_task(
                adapter.invoke("", "ctx", context=_ctx(Part(text=task), _picture(), task=task))
            )
            for task in ("one", "two")
        ]
        await entered.wait()
        # A text turn is not held up.
        assert await adapter.invoke("hello", "ctx", context=_ctx(Part(text="hello"))) == "done"
        assert most == [1]
        release.set()
        assert await asyncio.gather(*turns) == ["done", "done"]
    assert most == [1, 1]


# ──── Output ────


@pytest.mark.parametrize("relative", [False, True])
async def test_text_and_files(make, dsh, workdir, monkeypatch, relative):
    if relative:
        monkeypatch.chdir(workdir.parent)
    adapter = make(file_output=True, **({"working_dir": "project"} if relative else {}))
    dsh.reply(files={"b.csv": "1,2", "a.sql": "x"})
    reply = await adapter.invoke("Export it", "ctx", context=_ctx(Part(text="Export it")))
    assert reply == "done" and _sent(reply) == [("a.sql", b"x"), ("b.csv", b"1,2")]
    (run,) = dsh.runs
    folder = re.search("in `(.+)`", run["prompt"])[1]
    assert re.fullmatch(re.escape(str(workdir)) + r"/\.a2a-out-[^/]+/files", folder)
    assert run["prompt"] == (
        "Export it\n\n"
        f"If the user should get a file from you, save the finished file in `{folder}`. "
        "Everything in that folder is sent to the user when you finish, and the folder exists "
        "only for this message. Leave it empty if no file is needed. "
        "If you cannot write there, say so."
    )
    assert run["argv"] == ["--profile", "headless"] and run["home"]
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize("attached", [False, True])
async def test_a_reply_without_text(make, dsh, workdir, monkeypatch, attached):
    monkeypatch.setattr(_file_output, "MAX_FILE_BYTES", 3)
    adapter = make(file_input=True, file_output=True)
    context = _ctx(Part(text="Export it"), *[_file()] * attached)
    # A completed run in which the agent wrote no text prints an empty line.
    dsh.reply(out="", files={"a": "1"})
    reply = await adapter.invoke("Export it", "ctx", context=context)
    assert reply.messages == () and _sent(reply) == [("a", b"1")]
    dsh.reply(out="", files={"b": "1234"})
    reply = await adapter.invoke("Export it", "ctx", context=context)
    assert reply.messages == ("[Not sent: `b` (over 10 MiB)]",) and reply.files == ()
    dsh.reply(out="")
    with pytest.raises(RuntimeError, match=FAILED if attached else NOTHING):
        await adapter.invoke("Export it", "ctx", context=context)
    assert list(workdir.iterdir()) == []


async def test_a_note_follows_the_text(make, dsh, monkeypatch):
    monkeypatch.setattr(_file_output, "MAX_FILE_BYTES", 3)
    dsh.reply(files={"big.sql": "1234", "ok.csv": "123"})
    reply = await make(file_output=True).invoke("Export it", context=None)
    assert reply == "done\n\n[Not sent: `big.sql` (over 10 MiB)]"
    assert _sent(reply) == [("ok.csv", b"123")]


async def test_an_empty_run_fails_without_file_output(make, dsh):
    dsh.reply(out="")
    adapter = make(file_input=True)
    with pytest.raises(RuntimeError, match="empty output"):
        await adapter.invoke("hello", "ctx", context=_ctx(Part(text="hello")))
    with pytest.raises(UserFacingError, match=re.escape(FAILED)):
        await adapter.invoke("Read it", "ctx", context=_ctx(*ATTACHED))


async def test_files_in_and_out(make, dsh, workdir):
    dsh.reply(files={"out.csv": "1"})
    adapter = make(file_input=True, file_output=True)
    reply = await adapter.invoke("Read it", "ctx", context=_ctx(*ATTACHED))
    assert reply == "done" and _sent(reply) == [("out.csv", b"1")]
    (run,) = dsh.runs
    assert run["files"] == [SECRET.encode().hex()]
    assert run["prompt"].index(".a2a-files-") < run["prompt"].index(".a2a-out-")
    assert list(workdir.iterdir()) == []


async def test_parallel_turns_of_one_conversation_keep_their_files_apart(make, dsh, workdir):
    dsh.reply({name: {"out": name, "files": {name: name}} for name in ("one", "two")})
    adapter = make(file_input=True, file_output=True)
    started = asyncio.Barrier(2)
    run_subprocess = adapter._run_subprocess

    async def together(*args, **kwargs):
        await started.wait()  # neither turn waits for the other one to end
        return await run_subprocess(*args, **kwargs)

    adapter._run_subprocess = together
    async with asyncio.timeout(10):
        replies = await asyncio.gather(
            *(
                adapter.invoke("", "ctx", context=_ctx(Part(text=n), _file(n.encode()), task=n))
                for n in ("one", "two")
            )
        )
    assert [(str(r), _sent(r)) for r in replies] == [
        ("one", [("one", b"one")]),
        ("two", [("two", b"two")]),
    ]
    runs = {run["prompt"].split("\n")[0]: run["files"] for run in dsh.runs}
    assert runs == {"one": [b"one".hex()], "two": [b"two".hex()]}
    assert list(workdir.iterdir()) == []


# ──── Failures ────


@pytest.mark.parametrize("file_output", [False, True])
async def test_a_failed_turn_with_attachments_stays_private(
    make, dsh, workdir, caplog, file_output
):
    leak = f"dsh: reasoning:\n{workdir}/.a2a-files-x/0.txt says {SECRET}"
    dsh.reply(out=f"half {SECRET}", err=leak, code=1, files={"a": SECRET} if file_output else {})
    adapter = make(file_input=True, file_output=file_output)
    with caplog.at_level("DEBUG"), pytest.raises(UserFacingError) as caught:
        await adapter.invoke("", "ctx", context=_ctx(*ATTACHED))
    assert str(caught.value) == FAILED and len(dsh.runs) == 1
    shown = "".join(traceback.format_exception(caught.value)) + caplog.text
    # An error reporter can read the hidden cause as well.
    shown += repr(caught.value.__context__)
    for private in (SECRET, ".a2a-", str(workdir), "Read it", "reasoning"):
        assert private not in shown
    assert list(workdir.iterdir()) == []


async def test_a_missing_cli_with_attachments_names_no_path(make, workdir, dsh):
    dsh.path.unlink()
    with pytest.raises(UserFacingError, match=re.escape(FAILED)):
        await make(file_input=True).invoke("Read it", "ctx", context=_ctx(*ATTACHED))
    assert list(workdir.iterdir()) == []


async def test_file_output_alone_keeps_the_usual_errors(make, dsh, workdir):
    context = _ctx(Part(text="Export it"))
    shown = []
    for file_output in (False, True):
        adapter = make(file_output=file_output)
        files = {"a": "1"} if file_output else {}
        dsh.reply(out="half", err="dsh: MISSING_CREDENTIAL: no API key", code=1, files=files)
        with pytest.raises(RuntimeError) as failed:
            await adapter.invoke("Export it", "ctx", context=context)
        dsh.path.rename(f"{dsh.path}.gone")
        with pytest.raises(FileNotFoundError) as missing:
            await adapter.invoke("Export it", "ctx", context=context)
        os.rename(f"{dsh.path}.gone", dsh.path)
        shown.append([(type(e.value), str(e.value)) for e in (failed, missing)])
    assert shown[0] == shown[1]
    assert "exit code 1: dsh: MISSING_CREDENTIAL: no API key" in shown[0][0][1]
    assert list(workdir.iterdir()) == []


# ──── Stops ────

STOPS = {
    "cancel": CancelledByAdapterError,
    "close": RuntimeError,
    "caller-gone": asyncio.CancelledError,
    "timeout": AgentTimeoutError,
}


async def _stop(adapter, turn, stop, context):
    if stop == "cancel":
        await adapter.cancel(context=context)
    elif stop == "close":
        await adapter.close()
    elif stop == "caller-gone":
        turn.cancel()
    with pytest.raises(STOPS[stop]):
        await turn


@pytest.mark.parametrize("stop", STOPS)
async def test_the_folders_go_after_the_last_process(make, dsh, workdir, monkeypatch, stop):
    """Also a command that dsh runs in a session of its own could still use them."""
    dsh.reply(hang=True, files={"a": "1"})
    left = []
    remove = _file_input._remove_files

    def check_first(cleanup):
        pids = dsh.runs[0]["pids"]
        # wait_dead(), since a killed process takes a moment to go.
        left.extend(pid for pid in pids if not asyncio.run(wait_dead(pid, timeout=1)))
        left.append("checked")
        remove(cleanup)

    for module in (_file_input, _file_output):
        monkeypatch.setattr(module, "_remove_files", check_first)
    adapter = make(file_input=True, file_output=True, timeout=2 if stop == "timeout" else 30)
    context = _ctx(*ATTACHED)
    async with asyncio.timeout(15):
        turn = asyncio.create_task(adapter.invoke("Read it", "ctx", context=context))
        try:
            await dsh.started()
            assert len(list(workdir.iterdir())) == 2
            await _stop(adapter, turn, stop, context)
        finally:
            await cancel_and_wait(turn)
    assert left == ["checked", "checked"]
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize(
    ("stop", "when"), [("cancel", "check"), ("close", "collect")], ids=lambda value: value
)
async def test_a_stop_waits_for_file_work(make, dsh, workdir, monkeypatch, stop, when):
    dsh.reply(files={"a": "1"})
    loop, entered, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    owner, name = {
        "check": (deepseek_harness_headless, "read_files"),
        "collect": (_file_output.Outbox, "_collect"),
    }[when]
    real = getattr(owner, name)

    def slow(*args):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return real(*args)

    monkeypatch.setattr(owner, name, slow)
    adapter = make(file_input=True, file_output=True)
    context = _ctx(*ATTACHED)
    async with asyncio.timeout(10):
        turn = asyncio.create_task(adapter.invoke("Read it", "ctx", context=context))
        await entered.wait()
        loop.call_later(0.05, release.set)
        await _stop(adapter, turn, stop, context)
    assert release.is_set()
    assert len(dsh.runs) == (when == "collect") and list(workdir.iterdir()) == []
