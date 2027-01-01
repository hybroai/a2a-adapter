"""After Ctrl+C or close(), a waiting turn reads no files, saves none and starts no agent."""

import asyncio
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from a2a.types import Message, Part
from PIL import Image

from a2a_adapter import (
    AntigravityAdapter,
    ClaudeCodeAdapter,
    CodexAdapter,
    DeepSeekHarnessHeadlessAdapter,
    OmpAdapter,
    OpenClawAdapter,
    PiAdapter,
    _file_input,
    _file_output,
    _image_input,
    base_adapter,
)
from a2a_adapter.integrations import claude_code, codex

ADAPTERS = {
    "codex": CodexAdapter,
    "claude": ClaudeCodeAdapter,
    "antigravity": AntigravityAdapter,
    "dsh": DeepSeekHarnessHeadlessAdapter,
    "openclaw": OpenClawAdapter,
    "pi": PiAdapter,
    "omp": OmpAdapter,
}
POOLS = {"pi", "omp"}
KINDS = {
    "file": lambda adapter: adapter.invoke("hi", "ctx", context=_ctx(_csv(), _png())),
    "text": lambda adapter: adapter.invoke("hi", "ctx", context=_ctx()),
    "text stream": lambda adapter: _drain(adapter.stream("hi", "ctx", context=_ctx())),
}
WAITS = [
    (name, kind)
    for name in ADAPTERS
    if name != "dsh"  # one process per message: no conversation to wait for
    for kind in KINDS
    if kind != "text stream" or ADAPTERS[name].stream is not base_adapter.BaseA2AAdapter.stream
]
STARTED = "the agent was started"


def _csv():
    return Part(raw=b"a,b\n", media_type="text/csv")


def _png():
    data = BytesIO()
    Image.new("RGB", (2, 2)).save(data, "PNG")
    return Part(raw=data.getvalue(), media_type="image/png")


def _ctx(*files):
    message = Message(parts=[Part(text="hi"), *files])
    return SimpleNamespace(task_id="t", message=message, get_user_input=lambda: "hi")


async def _drain(stream):
    return "".join([chunk async for chunk in stream])


async def _stop(adapter, how):
    if how == "close":
        await adapter.close()
    else:
        adapter.kill_children_now()


async def _waiter(lock):
    async with asyncio.timeout(5):
        while not lock._waiters:
            await asyncio.sleep(0.01)


def _conversation_lock(adapter):
    if isinstance(adapter, (PiAdapter, OmpAdapter)):
        return adapter._enter("ctx")._turn_gate._lock
    if isinstance(adapter, OpenClawAdapter):
        return adapter._get_context_lock(adapter._context_id_to_session_id("ctx"))
    return adapter._get_context_lock("ctx")


@pytest.fixture
def workdir(tmp_path):
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def make(tmp_path, workdir):
    def build(name, **more):
        options = {"image_input": True, "file_input": True, "timeout": 30, **more}
        if name in POOLS:
            options |= {"session_dir": str(tmp_path / "sessions"), "cli_args": ["--no-extensions"]}
        if name == "dsh":
            options["dsh_home"] = str(tmp_path / "dsh")
        where = "working_directory" if name == "openclaw" else "working_dir"
        return ADAPTERS[name](**{where: str(workdir)}, **options)

    return build


@pytest.fixture
def steps(monkeypatch):
    """The steps that began, in order. ``steps.during[name]`` runs at the end of that step."""
    steps = SimpleNamespace(begun=[], during={})

    def note(owner, name, step):
        real = getattr(owner, name)

        def noted(*args, **kwargs):
            steps.begun.append(step)
            result = real(*args, **kwargs)
            steps.during.get(step, lambda: None)()
            return result

        monkeypatch.setattr(owner, name, noted)

    for module in (_image_input, _file_input, codex, claude_code):
        note(module, "extract_image_input", "read")
    note(_file_input, "_write_files", "save")
    note(CodexAdapter, "_stage_images", "save")
    note(_file_output, "_create", "outbox")

    def start(*args, **kwargs):
        steps.begun.append("start")
        raise RuntimeError(STARTED)

    monkeypatch.setattr(base_adapter, "create_subprocess_exec", start)
    monkeypatch.setattr(PiAdapter, "_create_rpc", start)
    monkeypatch.setattr(OmpAdapter, "_create_rpc", start)
    return steps


@pytest.mark.parametrize("how", ["ctrl-c", "close"])
@pytest.mark.parametrize(("name", "kind"), WAITS)
async def test_a_turn_that_waits_for_the_conversation(make, workdir, steps, name, kind, how):
    adapter = make(name)
    lock = _conversation_lock(adapter)
    async with asyncio.timeout(10):
        async with lock:
            turn = asyncio.create_task(KINDS[kind](adapter))
            await _waiter(lock)
            await _stop(adapter, how)
        with pytest.raises(RuntimeError) as caught:
            await turn
    assert steps.begun == [] and list(workdir.iterdir()) == []
    # The turn gate of Pi and omp does not know the adapter's name: "Adapter is closed".
    assert "Adapter is closed" in str(caught.value)


@pytest.mark.parametrize("kind", ["file", "text"])
@pytest.mark.parametrize("name", ["codex", "claude", "antigravity", "pi", "omp"])
async def test_a_waiting_turn_makes_no_folder_for_output_files(make, steps, name, kind):
    adapter = make(name, file_output=True)
    lock = _conversation_lock(adapter)
    async with asyncio.timeout(10):
        async with lock:
            turn = asyncio.create_task(KINDS[kind](adapter))
            await _waiter(lock)
            adapter.kill_children_now()
        with pytest.raises(RuntimeError) as caught:
            await turn
    assert steps.begun == []
    assert str(caught.value) == f"{type(adapter).__name__} is closed"


@pytest.mark.parametrize("how", ["ctrl-c", "close"])
@pytest.mark.parametrize("name", [name for name in ADAPTERS if name not in POOLS])
async def test_a_turn_that_waits_for_another_messages_check(make, workdir, steps, name, how):
    adapter = make(name)
    lock = adapter._attachment_io if name == "codex" else adapter._decode_lock
    async with asyncio.timeout(10):
        async with lock:
            turn = asyncio.create_task(KINDS["file"](adapter))
            await _waiter(lock)
            await _stop(adapter, how)
        with pytest.raises(RuntimeError) as caught:
            await turn
    assert steps.begun == [] and list(workdir.iterdir()) == []
    assert str(caught.value) == f"{type(adapter).__name__} is closed"


@pytest.mark.parametrize("step", ["read", "save"])
@pytest.mark.parametrize("name", ADAPTERS)
async def test_ctrl_c_during_a_step_begins_no_other_step(make, workdir, steps, name, step):
    adapter = make(name)
    steps.during[step] = adapter.kill_children_now
    async with asyncio.timeout(10):
        with pytest.raises(RuntimeError) as caught:
            await KINDS["file"](adapter)
    assert steps.begun == (["read"] if step == "read" else ["read", "save"])
    assert list(workdir.iterdir()) == []
    assert str(caught.value) == f"{type(adapter).__name__} is closed"


@pytest.mark.parametrize("how", ["ctrl-c", "close"])
@pytest.mark.parametrize("name", ["codex", "claude", "antigravity"])
async def test_a_text_message_after_a_stop_still_runs(make, steps, name, how):
    """An adapter can be used again for text; only a stop that comes while it waits counts."""
    adapter = make(name)
    await _stop(adapter, how)
    lock = _conversation_lock(adapter)
    async with asyncio.timeout(10):
        async with lock:
            turn = asyncio.create_task(KINDS["text"](adapter))
            await _waiter(lock)
        with pytest.raises(RuntimeError, match=STARTED):
            await turn
        async with lock:
            turn = asyncio.create_task(KINDS["text"](adapter))
            await _waiter(lock)
            await _stop(adapter, how)
        with pytest.raises(RuntimeError) as caught:
            await turn
    assert steps.begun == ["start"]
    assert str(caught.value) == f"{type(adapter).__name__} is closed"


@pytest.mark.parametrize("name", ["antigravity", "dsh", "pi", "omp"])
async def test_ctrl_c_while_files_are_saved_makes_no_output_folder(make, workdir, steps, name):
    """Codex and Claude Code make the output folder first."""
    adapter = make(name, file_output=True)
    steps.during["save"] = adapter.kill_children_now
    async with asyncio.timeout(10):
        with pytest.raises(RuntimeError, match=f"^{type(adapter).__name__} is closed$"):
            await KINDS["file"](adapter)
    assert steps.begun == ["read", "save"] and list(workdir.iterdir()) == []


async def test_ctrl_c_while_claude_reads_an_image_encodes_no_message(make, steps, monkeypatch):
    adapter = make("claude")
    encode = Mock()
    monkeypatch.setattr(adapter, "_message_frame", encode)
    steps.during["read"] = adapter.kill_children_now
    async with asyncio.timeout(10):
        with pytest.raises(RuntimeError, match="^ClaudeCodeAdapter is closed$"):
            await adapter.invoke("hi", "ctx", context=_ctx(_png()))
    encode.assert_not_called()


@pytest.mark.parametrize(
    ("name", "kind", "stopped_before"),
    [
        (name, kind, stopped_before)
        for name, kind in [*WAITS, ("dsh", "text")]
        if name not in POOLS and kind != "file"
        for stopped_before in (False, True)
        if name != "openclaw" or not stopped_before  # it takes no message after a stop
    ],
)
async def test_ctrl_c_between_the_lock_and_the_runtime(
    make, steps, monkeypatch, name, kind, stopped_before
):
    """A signal handler can run there, although nothing is awaited."""
    adapter = make(name)
    if stopped_before:
        adapter.kill_children_now()
    for method in ("_run_subprocess", "_run_subprocess_streaming"):

        def run(*args, _real=getattr(adapter, method), **kwargs):
            adapter.kill_children_now()
            return _real(*args, **kwargs)

        monkeypatch.setattr(adapter, method, run)
    async with asyncio.timeout(10):
        with pytest.raises(RuntimeError, match=f"^{type(adapter).__name__} is closed$"):
            await KINDS[kind](adapter)
    assert steps.begun == []
