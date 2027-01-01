"""Files sent to Hermes: fake Hermes modules, and agents that run in the real thread pool."""

import asyncio
import base64
import contextlib
import os
import re
import sys
import threading
import time
import traceback
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from a2a.types import Message, Part
from PIL import Image

from a2a_adapter import HermesAdapter, build_agent_card, load_adapter
from a2a_adapter import _file_input, _image_input
from a2a_adapter._file_input import FILE_SUFFIXES
from a2a_adapter.exceptions import AgentTimeoutError, UserFacingError
from a2a_adapter.integrations import hermes as hermes_module

SECRET = "private-content-91d4"
SANDBOX_HOME = "/root/.hermes"  # what Hermes's Docker backend calls its home
BOTH = pytest.mark.parametrize("how", ["invoke", "stream"])


class FakeAgent:
    """Reads the files its prompt lists, then answers as told."""

    def __init__(self, hermes, session_id):
        self.hermes = hermes
        self.session_id = session_id
        self.calls = []
        self.files = []
        self.modes = []
        self.interrupts = 0
        self.started = threading.Event()
        self.release = threading.Event()
        self.result = {"final_response": "done", "completed": True}
        self.hang = False
        self.chunk = None
        self.on_interrupt = lambda: None

    @property
    def text(self):
        message = self.calls[0]["user_message"]
        return message if isinstance(message, str) else message[0]["text"]

    def run_conversation(self, **call):
        self.calls.append(call)
        for path in self.hermes.paths(self.text):
            self.files.append(path.read_bytes())
            self.modes.append((path.parent.stat().st_mode & 0o777, path.stat().st_mode & 0o777))
        if self.chunk and "stream_callback" in call:
            call["stream_callback"](self.chunk)
        self.started.set()
        if self.hang:
            assert self.release.wait(10)
        if isinstance(self.result, Exception):
            raise self.result
        if self.interrupts:
            return {"final_response": "Operation interrupted.", "interrupted": True}
        return self.result

    def interrupt(self):
        self.interrupts += 1
        self.on_interrupt()


class FakeHermes:
    def __init__(self, home: Path):
        self.home = home
        self.agents = []
        self.next = {}  # attributes of the agents made from now on
        self.visible = lambda path, *, task_id: path.replace(str(home), SANDBOX_HOME)

    def make_agent(self, session_id):
        agent = FakeAgent(self, session_id)
        vars(agent).update(self.next)
        self.agents.append(agent)
        return agent

    def paths(self, text):
        """The listed files, where they are on this machine."""
        listed = re.findall(r"^- (.+)$", text, re.MULTILINE)
        return [Path(path.replace(SANDBOX_HOME, str(self.home))) for path in listed]

    @property
    def folders(self):
        return list(self.home.rglob(".a2a-files-*"))

    @property
    def ran(self):
        return [agent for agent in self.agents if agent.calls]


@pytest.fixture
def hermes(tmp_path, monkeypatch):
    fake = FakeHermes(tmp_path / "home")
    fake.home.mkdir()
    constants = ModuleType("hermes_constants")
    constants.get_hermes_dir = lambda new, old: fake.home / new
    backends = ModuleType("terminal_backends")
    files = ModuleType("terminal_backends.credential_files")
    files.to_agent_visible_cache_path = lambda path, **kwargs: fake.visible(path, **kwargs)
    monkeypatch.setitem(sys.modules, "hermes_constants", constants)
    monkeypatch.setitem(sys.modules, "terminal_backends", backends)
    monkeypatch.setitem(sys.modules, "terminal_backends.credential_files", files)
    yield fake
    for agent in fake.agents:
        agent.release.set()  # no thread may outlive a failed test


@pytest.fixture
def make(hermes, monkeypatch):
    def build(cls=HermesAdapter, **options):
        adapter = cls(**{"file_input": True, **options})
        adapter._session_db = SimpleNamespace(get_messages_as_conversation=lambda session: ["old"])
        monkeypatch.setattr(adapter, "_make_agent", hermes.make_agent)
        return adapter

    return build


def _file(data=SECRET.encode(), media_type="text/plain"):
    return Part(raw=data, media_type=media_type, filename="../private-name.txt")


def _picture(fmt="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (2, 2), "red").save(buffer, format=fmt)
    return Part(raw=buffer.getvalue(), media_type=f"image/{fmt.lower()}", filename="../x.png")


def _ctx(*parts, task="task"):
    return SimpleNamespace(task_id=task, message=Message(parts=parts))


async def _answer(adapter, how, *parts, context_id="ctx", task="task"):
    """One message as the executor passes it on; the text of the reply."""
    text = "\n".join(part.text for part in parts if part.HasField("text"))
    context = _ctx(*parts, task=task)
    if how == "invoke":
        return await adapter.invoke(text, context_id, context=context)
    return "".join([chunk async for chunk in adapter.stream(text, context_id, context=context)])


ATTACHED = (Part(text="Read it"), _file())


def _send(adapter, how, *parts, **ids):
    return asyncio.create_task(_answer(adapter, how, *(parts or ATTACHED), **ids))


def _lock(adapter, context_id="ctx"):
    return adapter._session_lock(adapter._session_key(context_id))


async def _until(predicate):
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0.01)


async def _started(hermes, count=1):
    await _until(lambda: len(hermes.agents) >= count and hermes.agents[count - 1].started.is_set())
    return hermes.agents[count - 1]


# ──── Options and card ────


def test_options_and_card():
    off = load_adapter({"adapter": "hermes"})
    assert off._rejects_attachments
    assert off.get_metadata().input_modes == ["text"]
    on = load_adapter({"adapter": "hermes", "file_input": True})
    assert not on._rejects_attachments
    assert list(build_agent_card(on).default_input_modes) == ["text", *FILE_SUFFIXES]
    some = load_adapter(
        {"adapter": "hermes", "file_input": True, "file_mime_types": ["TEXT/csv"]},
    )
    assert some.get_metadata().input_modes == ["text", "text/csv"]
    static = ["image/png", "image/jpeg", "image/webp", "image/gif"]
    images = load_adapter({"adapter": "hermes", "image_input": True})
    assert not images._rejects_attachments
    assert list(build_agent_card(images).default_input_modes) == ["text", *static]
    both = load_adapter(
        {"adapter": "hermes", "image_input": True, "image_mime_types": ["image/webp", "IMAGE/png"]}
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
            load_adapter({"adapter": "hermes"} | options)


def test_new_options_are_keyword_only():
    with pytest.raises(TypeError):
        HermesAdapter(None, None, None, 4, True)


class ReadsFilesItself(HermesAdapter):
    _rejects_attachments = False

    async def invoke(self, user_input, context_id=None, **kwargs):
        raw = kwargs["context"].message.parts[-1].raw.decode()
        return await super().invoke(f"{user_input}: {raw}", context_id, **kwargs)

    def get_metadata(self):
        metadata = super().get_metadata()
        metadata.input_modes = ["text", "image/png"]
        return metadata


async def test_a_subclass_that_reads_files_itself_keeps_working(make, hermes):
    adapter = make(ReadsFilesItself, file_input=False)
    assert list(build_agent_card(adapter).default_input_modes) == ["text", "image/png"]
    assert await _answer(adapter, "invoke", *ATTACHED) == "done"
    assert [agent.text for agent in hermes.agents] == [f"Read it: {SECRET}"]
    assert list(hermes.home.iterdir()) == []


# ──── Input ────


@BOTH
async def test_prompt_and_files(make, hermes, monkeypatch, how):
    adapter = make()
    lock, held = _lock(adapter), []
    remove = _file_input._remove_files

    def note_lock(cleanup):
        held.append(lock.locked())
        remove(cleanup)

    monkeypatch.setattr(hermes_module, "_remove_files", note_lock)
    seen_task_ids = []
    visible = hermes.visible
    hermes.visible = lambda path, *, task_id: (
        seen_task_ids.append(task_id) or visible(path, task_id=task_id)
    )
    parts = [Part(text="Compare"), _file(b"# x", "text/markdown"), Part(text="now"), _file()]
    assert await _answer(adapter, how, *parts) == "done"
    (agent,) = hermes.agents
    folder = re.search(r"- (.*)/0\.md", agent.text)[1]
    assert re.fullmatch(rf"{SANDBOX_HOME}/cache/documents/\.a2a-files-\w+", folder)
    assert agent.text == (
        "Compare\nnow\n\n"
        "The user attached these files, in this order. They exist only for this message. "
        "Read them before answering. If you cannot read one, say so instead of guessing:\n"
        f"- {folder}/0.md\n- {folder}/1.txt"
    )
    assert agent.files == [b"# x", SECRET.encode()]
    if os.name == "posix":
        assert agent.modes == [(0o700, 0o600)] * 2
        assert (hermes.home / "cache/documents").stat().st_mode & 0o777 == 0o700
    assert seen_task_ids == ["a2a-ctx"] * 2
    (call,) = agent.calls
    assert (call["task_id"], call["conversation_history"]) == ("a2a-ctx", ["old"])
    assert ("stream_callback" in call) == (how == "stream")
    assert hermes.folders == []
    assert held == [True]


@BOTH
@pytest.mark.parametrize("user_input", ["", "something else"])
async def test_the_text_comes_from_the_message_with_the_file(make, hermes, how, user_input):
    """As with the other adapters, for a call that passes the two separately."""
    call = getattr(make(), how)(user_input, "ctx", context=_ctx(*ATTACHED))
    assert (await call if how == "invoke" else [chunk async for chunk in call]) in (
        "done",
        ["done"],
    )
    (agent,) = hermes.agents
    assert agent.text.startswith("Read it\n\nThe user attached")
    assert agent.files == [SECRET.encode()]


@BOTH
@pytest.mark.parametrize("file_input", [False, True])
async def test_a_text_message_is_unchanged(make, hermes, how, file_input):
    assert await _answer(make(file_input=file_input), how, Part(text="hello")) == "done"
    (call,) = hermes.agents[0].calls
    callback = call.pop("stream_callback", None)
    assert callable(callback) == (how == "stream")
    assert call == {
        "user_message": "hello",
        "conversation_history": ["old"],
        "task_id": "a2a-ctx",
    }
    assert list(hermes.home.iterdir()) == []


@BOTH
@pytest.mark.parametrize(
    ("parts", "error"),
    [
        ([_file()], "Hermes requires a text prompt alongside files."),
        ([Part(text=" \n"), _file()], "Hermes requires a text prompt alongside files."),
        (
            [Part(text="hi"), _file(), _file(b"%PDF-1.7\n%%EOF", "application/pdf")],
            "Missing or unsupported file MIME type.",
        ),
        ([Part(text="hi"), _file(b"a\0b")], "Files must be valid UTF-8 text without NUL bytes."),
    ],
    ids=["no text", "blank text", "pdf", "binary"],
)
async def test_a_bad_message_never_starts_the_agent(make, hermes, how, parts, error):
    with pytest.raises(UserFacingError, match=re.escape(error)):
        await _answer(make(), how, *parts)
    assert hermes.ran == [] and list(hermes.home.iterdir()) == []


@BOTH
async def test_a_sandbox_without_the_files_refuses_the_message(make, hermes, how):
    hermes.visible = lambda path, *, task_id: None
    error = "Hermes cannot read files in its current sandbox."
    with pytest.raises(UserFacingError, match=re.escape(error)):
        await _answer(make(), how, *ATTACHED)
    assert hermes.ran == [] and hermes.folders == []


# ──── Images ────


def _native(picture):
    data = base64.b64encode(picture.raw).decode()
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{picture.media_type};base64,{data}"},
    }


def _note(count):
    return (
        f"\n\nThe user attached {count} image(s). If you have neither an image nor a "
        "description of it, say so instead of guessing."
    )


@BOTH
async def test_images_go_to_hermes_natively(make, hermes, how):
    pictures = [_picture(fmt) for fmt in ("PNG", "JPEG", "WEBP", "GIF")]
    parts = [pictures[0], Part(text="Same?"), pictures[1], Part(text="Why?"), *pictures[2:]]
    assert await _answer(make(file_input=False, image_input=True), how, *parts) == "done"
    (call,) = hermes.agents[0].calls
    assert call["user_message"] == [
        {"type": "text", "text": f"Same?\nWhy?{_note(4)}"},
        *map(_native, pictures),
    ]
    assert call["task_id"] == "a2a-ctx"
    assert list(hermes.home.iterdir()) == []


@BOTH
@pytest.mark.parametrize("text", [[], [Part(text=" \n")]], ids=["no text", "blank text"])
async def test_an_image_alone_gets_hermess_own_question(make, hermes, how, text):
    picture = _picture()
    assert await _answer(make(image_input=True), how, *text, picture) == "done"
    assert hermes.agents[0].calls[0]["user_message"] == [
        {"type": "text", "text": f"What do you see in this image?{_note(1)}"},
        _native(picture),
    ]
    assert list(hermes.home.iterdir()) == []


@BOTH
async def test_images_and_a_text_file_in_one_message(make, hermes, how):
    png, jpeg, csv = _picture(), _picture("JPEG"), _file(b"a,b", "text/csv")
    parts = [png, Part(text="Match?"), csv, jpeg]
    assert await _answer(make(image_input=True), how, *parts) == "done"
    (agent,) = hermes.agents
    text, *images = agent.calls[0]["user_message"]
    assert images == [_native(png), _native(jpeg)]
    assert text["text"].startswith("Match?\n\nThe user attached these files")
    assert re.search(rf"\n- {SANDBOX_HOME}/\S+/0\.csv\n\n", text["text"])
    assert text["text"].endswith(_note(2))
    assert agent.files == [b"a,b"] and hermes.folders == []


@BOTH
@pytest.mark.parametrize(
    ("parts", "error"),
    [
        ([Part(text="hi"), _picture(), _file()], "Missing or unsupported image MIME type."),
        ([Part(text="hi"), _picture("GIF")], "Missing or unsupported image MIME type."),
        ([Part(text="hi"), Part(raw=b"bad", media_type="image/png"), _picture()], "Invalid"),
        (
            [Part(text="hi"), _picture(), Part(raw=_picture().raw[:-20], media_type="image/png")],
            "Invalid, truncated, or incorrectly labeled image.",
        ),
    ],
    ids=["text file", "other type", "broken", "truncated"],
)
async def test_a_bad_image_message_never_starts_the_agent(make, hermes, how, parts, error):
    adapter = make(file_input=False, image_input=True, image_mime_types=["image/png"])
    with pytest.raises(UserFacingError, match=error):
        await _answer(adapter, how, *parts)
    assert hermes.ran == [] and list(hermes.home.iterdir()) == []


async def test_an_image_next_to_a_file_does_not_replace_the_text(make, hermes):
    error = "Hermes requires a text prompt alongside files."
    with pytest.raises(UserFacingError, match=re.escape(error)):
        await _answer(make(image_input=True), "invoke", _picture(), _file())
    assert hermes.ran == [] and list(hermes.home.iterdir()) == []


@BOTH
async def test_decoding_does_not_block_other_messages(make, monkeypatch, how):
    entered, release, real = threading.Event(), threading.Event(), _image_input._decode_error

    def slow(*args):
        entered.set()
        assert release.wait(5)
        return real(*args)

    monkeypatch.setattr(_image_input, "_decode_error", slow)
    adapter = make(image_input=True)
    async with asyncio.timeout(10):
        turn = _send(adapter, how, Part(text="look"), _picture())
        try:
            await _until(entered.is_set)
            other = _answer(adapter, how, Part(text="hi"), context_id="other", task="other")
            assert await other == "done"
            assert not turn.done()
        finally:
            release.set()
        assert await turn == "done"


@BOTH
async def test_a_failed_image_message_stays_private(make, hermes, caplog, how):
    hermes.next = {"result": {"failed": True, "final_response": f"Error: {SECRET}"}}
    adapter, picture = make(image_input=True), _picture()
    with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as caught:
        await _answer(adapter, how, Part(text=SECRET), picture)
    assert str(caught.value) == REPORTED and caught.value.__context__ is None
    shown = "".join(traceback.format_exception(caught.value)) + caplog.text
    for private in (SECRET, base64.b64encode(picture.raw).decode()[:40]):
        assert private not in shown


# ──── Failures ────

REPORTED = "Hermes file request failed while running (reported by Hermes)"


async def _fails_privately(adapter, how, hermes, caplog, error):
    with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as caught:
        await _answer(adapter, how, *ATTACHED)
    assert type(caught.value) is RuntimeError and str(caught.value) == error
    # An error reporter would find the original there.
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    shown = "".join(traceback.format_exception(caught.value)) + caplog.text
    for private in (SECRET, ".a2a-", str(hermes.home), SANDBOX_HOME, "Read it"):
        assert private not in shown
    assert hermes.folders == []


@BOTH
@pytest.mark.parametrize(
    "result",
    [
        {"error": SECRET, "failed": True},
        {"error": SECRET, "final_response": f"I could not: {SECRET}", "completed": True},
        {"failure_reason": SECRET, "final_response": f"Error: {SECRET}"},
        {"failed": True, "final_response": f"Error: {SECRET}"},
        {"interrupted": True, "final_response": f"Error: {SECRET}"},
    ],
    ids=["error", "error and answer", "only failure_reason", "only failed", "only interrupted"],
)
async def test_a_failure_hermes_reports_stays_private(make, hermes, caplog, how, result):
    hermes.next = {"result": result}
    await _fails_privately(make(), how, hermes, caplog, REPORTED)


@BOTH
async def test_an_exception_of_the_agent_stays_private(make, hermes, caplog, how):
    hermes.next = {"result": ValueError(f"{hermes.home}: {SECRET}")}
    error = "Hermes file request failed while running (ValueError)"
    await _fails_privately(make(), how, hermes, caplog, error)


@BOTH
async def test_a_folder_that_cannot_be_written_stays_private(make, hermes, caplog, how):
    if os.name != "posix" or os.geteuid() == 0:
        pytest.skip("this user can write anywhere")
    documents = hermes.home / "cache/documents"
    documents.mkdir(parents=True)
    documents.chmod(0o500)
    error = "Hermes file request failed while saving (RuntimeError)"
    try:
        await _fails_privately(make(), how, hermes, caplog, error)
    finally:
        documents.chmod(0o700)
    assert hermes.ran == []


@BOTH
async def test_a_hermes_that_is_too_old_stays_private(make, hermes, caplog, how):
    hermes.visible = lambda path: path  # no task_id before 1.0.8
    error = "Hermes file request failed while saving (TypeError)"
    await _fails_privately(make(), how, hermes, caplog, error)
    assert hermes.ran == []


@BOTH
async def test_a_text_message_still_returns_hermess_own_error(make, hermes, how):
    hermes.next = {"result": {"error": "quota", "final_response": "Error: quota"}}
    assert await _answer(make(), how, Part(text="hello")) == "Error: quota"


# ──── Stops ────

STOPS = {
    "cancel": asyncio.CancelledError,
    "timeout": AgentTimeoutError,
    "close": RuntimeError,
    "caller gone": asyncio.CancelledError,
}


async def _stop(adapter, turn, stop):
    if stop == "cancel":  # as the executor does it
        await adapter.cancel(context=SimpleNamespace(task_id="task"))
        turn.cancel()
    elif stop == "caller gone":
        turn.cancel()
    elif stop == "close":
        await adapter.close()


@BOTH
@pytest.mark.parametrize("stop", STOPS)
@pytest.mark.parametrize("during", ["checking", "saving"])
async def test_a_stop_before_the_run_starts_no_agent(make, hermes, monkeypatch, how, stop, during):
    name = {"checking": "extract_image_input", "saving": "_write_files"}[during]
    real, entered, release = getattr(hermes_module, name), threading.Event(), threading.Event()
    begun = []

    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(hermes_module, name, slow)
    if during == "checking":
        monkeypatch.setattr(hermes_module, "_write_files", lambda *args: begun.append(args))
    adapter = make(timeout=0.3 if stop == "timeout" else 30)
    async with asyncio.timeout(15):
        turn = _send(adapter, how)
        await _until(entered.is_set)
        stopping = asyncio.create_task(_stop(adapter, turn, stop))
        await asyncio.sleep(0.5)
        # The next message has to wait until the thread is done, whatever the caller does.
        lock = _lock(adapter)
        assert lock.locked()
        release.set()
        await stopping
        with pytest.raises(STOPS[stop]) as caught:
            await turn
        if stop == "close":
            assert str(caught.value) == "Hermes turn stopped before the agent started"
        async with lock:
            assert hermes.ran == [] and hermes.folders == [] and begun == []


@BOTH
@pytest.mark.parametrize("stop", STOPS)
@pytest.mark.parametrize("broken_interrupt", [False, True])
async def test_the_files_stay_until_the_agent_has_stopped(
    make, hermes, how, stop, broken_interrupt
):
    def interrupt():
        if broken_interrupt:
            raise OSError("interrupt broke")

    hermes.next = {"hang": True, "on_interrupt": interrupt}
    adapter = make(timeout=0.5 if stop == "timeout" else 30)
    lock = _lock(adapter)
    async with asyncio.timeout(15):
        turn = _send(adapter, how)
        agent = await _started(hermes)
        stopping = asyncio.create_task(_stop(adapter, turn, stop))
        await _until(lambda: agent.interrupts)
        await asyncio.sleep(0.1)
        assert lock.locked() and len(hermes.folders) == 1
        hermes.next = {}
        adapter.timeout = 30
        following = _send(adapter, how, Part(text="next"), _file(), task="next")
        await asyncio.sleep(0.05)
        # After close() it fails at once; after another stop it waits for the thread.
        assert following.done() == (stop == "close") and len(hermes.ran) == 1
        agent.release.set()
        await stopping
        with pytest.raises(STOPS[stop]):
            await turn
        if stop == "close":
            with pytest.raises(RuntimeError):
                await following
        else:
            assert await following == "done"
        async with lock:
            assert hermes.folders == []
    assert len(hermes.ran) == (1 if stop == "close" else 2)


async def test_a_consumer_that_closes_the_stream(make, hermes):
    hermes.next = {"hang": True, "chunk": "one"}
    adapter = make()
    stream = adapter.stream("Read it", "ctx", context=_ctx(*ATTACHED))
    async with asyncio.timeout(15):
        assert await anext(stream) == "one"
        await stream.aclose()
        (agent,) = hermes.agents
        assert agent.interrupts == 1 and len(hermes.folders) == 1
        agent.release.set()
        async with _lock(adapter):
            assert hermes.folders == []


# ──── Shutdown ────


@BOTH
async def test_close_starts_none_of_the_waiting_messages(make, hermes, monkeypatch, how):
    saved = []
    write = _file_input._write_files
    monkeypatch.setattr(
        hermes_module, "_write_files", lambda *args: saved.append(1) or write(*args)
    )
    hermes.next = {"hang": True}
    adapter = make(max_workers=1)
    async with asyncio.timeout(15):
        running = _send(adapter, how, context_id="a", task="1")
        agent = await _started(hermes)
        agent.on_interrupt = agent.release.set
        hermes.next = {}
        for_lock = _send(adapter, how, context_id="a", task="2")
        for_worker = _send(adapter, how, context_id="b", task="3")
        await _until(lambda: len(hermes.agents) == 2)
        await adapter.close()
        for turn in (running, for_worker):
            with pytest.raises(RuntimeError):
                await turn
        with pytest.raises(RuntimeError, match="^HermesAdapter is closed$"):
            await for_lock
    assert hermes.ran == [agent] and saved == [1] and hermes.folders == []
    assert len(hermes.agents) == 2, "an agent was made for the message that waited for the lock"


@BOTH
@pytest.mark.parametrize("context_id", ["ctx", None])
async def test_a_message_after_close_reads_no_history(make, hermes, how, context_id):
    adapter = make()
    async with asyncio.timeout(5), _lock(adapter):  # a run that ignores close() can hold it
        await adapter.close()
        adapter._session_db = None  # opening one would need a real Hermes
        with pytest.raises(RuntimeError, match="^HermesAdapter is closed$"):
            await _answer(adapter, how, Part(text="hi"), context_id=context_id)
    assert hermes.agents == []


@BOTH
@pytest.mark.parametrize("also", ["nothing", "cancel", "timeout"])
async def test_a_message_that_gets_the_lock_after_close_gives_it_back(make, hermes, how, also):
    adapter = make(timeout=0.2 if also == "timeout" else 30)
    lock = _lock(adapter)
    await lock.acquire()
    turn = _send(adapter, how, Part(text="hi"))
    await _until(lambda: lock._waiters)
    await adapter.close()
    if also == "timeout":  # right after the release, before the turn has woken up
        time.sleep(0.3)
        asyncio.get_running_loop().call_soon(lock.release)
    else:
        lock.release()
    if also == "cancel":
        turn.cancel()
    errors = {"cancel": asyncio.CancelledError, "timeout": AgentTimeoutError}
    with pytest.raises(errors.get(also, RuntimeError)):
        await asyncio.wait_for(turn, 5)
    assert not lock.locked() and hermes.agents == []


def test_the_files_go_also_after_the_loop_has_closed(make, hermes):
    hermes.next = {"hang": True}
    adapter = make()

    async def leave():
        turn = _send(adapter, "stream")
        await _started(hermes)
        turn.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await turn

    asyncio.run(leave())
    assert len(hermes.folders) == 1
    hermes.agents[0].release.set()
    adapter._executor.shutdown(wait=True)
    assert hermes.folders == []


@BOTH
@pytest.mark.parametrize("before", ["running", "timed out"])
async def test_close_waits_until_an_interrupted_agent_let_go_of_its_files(
    make, hermes, how, before
):
    hermes.next = {"hang": True}
    adapter = make(timeout=0.3 if before == "timed out" else 30)
    async with asyncio.timeout(15):
        turn = _send(adapter, how)
        agent = await _started(hermes)
        if before == "timed out":
            with pytest.raises(AgentTimeoutError):
                await turn
        closing = asyncio.create_task(adapter.close())
        await asyncio.sleep(0.2)
        assert not closing.done() and len(hermes.folders) == 1
        agent.release.set()
        await closing
        assert hermes.folders == []
        with contextlib.suppress(RuntimeError):
            await turn
    assert adapter._file_turns == set()


async def test_close_gives_up_on_an_agent_that_ignores_the_interrupt(make, hermes, monkeypatch):
    monkeypatch.setattr(hermes_module, "_CLOSE_WAIT", 0.2)
    hermes.next = {"hang": True}
    adapter = make()
    async with asyncio.timeout(5):
        turn = _send(adapter, "invoke")
        agent = await _started(hermes)
        await adapter.close()
        assert len(hermes.folders) == 1
        agent.release.set()
        with pytest.raises(RuntimeError):
            await turn
    assert hermes.folders == []


@BOTH
async def test_close_does_not_wait_for_text_messages(make, hermes, how):
    hermes.next = {"hang": True}
    adapter = make()
    turn = _send(adapter, how, Part(text="hello"))
    agent = await _started(hermes)
    async with asyncio.timeout(1):
        await adapter.close()
    assert not turn.done()
    agent.release.set()
    assert await turn == "Operation interrupted."
