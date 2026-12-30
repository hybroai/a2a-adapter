"""Text files for Pi and omp: prompt, private storage, cleanup order and privacy."""

import asyncio
import base64
import hashlib
import os
from contextlib import aclosing
from io import BytesIO
from types import SimpleNamespace

import pytest
from a2a.types import Message, Part
from PIL import Image

from a2a_adapter import OmpAdapter, PiAdapter, build_agent_card, load_adapter
from a2a_adapter._file_input import FILE_SUFFIXES
from a2a_adapter.base_adapter import _FAILED_NOTE, _STOPPED_NOTE
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from tests.omp_fake import SETTLED, FakeOmp, ended
from tests.process_helpers import wait_dead

pytestmark = pytest.mark.skipif(os.name != "posix", reason="fake RPC processes require POSIX")
ACK = {"reply": {"data": {"disposition": "started"}}}
BEGUN = {"frame": {"type": "agent_start"}}
USER_IMAGE = {"role": "user", "content": [{"type": "image"}]}
SECRET = "private-content-77d0"
CSV = Part(raw=f"a,b\n{SECRET},2\n".encode(), media_type="text/csv", filename="../name.csv")
LOG = Part(raw=b"line\n", media_type="text/x-log; charset=utf-8")


def _read(*files):
    """What the fake agent says about files that arrived byte for byte."""
    suffixes = {CSV.media_type: ".csv", LOG.media_type: ".log"}
    return " ".join(
        f"{suffixes[f.media_type]}:{hashlib.sha256(f.raw).hexdigest()[:12]}" for f in files
    )


def _ctx(text, *files, task="t"):
    parts = [Part(text=text)] if text else []
    return SimpleNamespace(
        task_id=task,
        message=Message(parts=[*parts, *files]),
        get_user_input=lambda: text,
    )


def _send(adapter, text, *files, context_id="ctx", task="t"):
    return adapter.invoke(text, context_id, context=_ctx(text, *files, task=task))


@pytest.fixture(params=["pi", "omp"])
def agent(request):
    return request.param


@pytest.fixture
async def make(tmp_path, agent):
    ending = {"frame": SETTLED} if agent == "pi" else {"result": {}}
    failure = (
        {"frame": ended("error", SECRET)}
        if agent == "pi"
        else {"result": {"status": "error", "error": {"message": SECRET}}}
    )
    scenario = {
        "startup": {"no_ready": agent == "pi"},
        "prompts": {
            "*": [ACK, {"delta": "ok"}, ending],
            "read": [ACK, {"read_files": True}, ending],
            "look": [
                ACK,
                {"frame": {"type": "message_start", "message": USER_IMAGE}},
                {"read_files": True},
                ending,
            ],
            "convert": [ACK, {"read_files": True}, {"export": {"out.txt": "x"}}, ending],
            "hold": [ACK, {"delta": "started"}, {"until_abort": True}],
            "fail": [ACK, BEGUN, {"delta": "partial"}, {"stderr": SECRET}, failure, ending],
            "crash": [ACK, {"stderr": SECRET}, {"exit": 3}],
            "empty": [ACK, BEGUN, ending],
            "blank": [ACK, BEGUN, {"delta": " \n"}, ending],
            "handled": [{"reply": {"data": {"disposition": "handled"}}}],
        },
    }
    fake = FakeOmp(tmp_path / "fake", scenario)
    workdir = tmp_path / "project"
    workdir.mkdir()
    adapters = []

    def build(**options):
        cls = PiAdapter if agent == "pi" else OmpAdapter
        options = {"file_input": True, "timeout": 5, **options}
        options |= {f"{agent}_command": fake.command, "env_vars": fake.env}
        adapters.append(cls(str(workdir), session_dir=str(tmp_path / "sessions"), **options))
        return adapters[-1], fake, workdir

    try:
        yield build
    finally:
        for adapter in adapters:
            await adapter.close()
        fake.kill_all()


def test_options_and_card(agent, tmp_path):
    config = {"adapter": agent, "working_dir": str(tmp_path)}
    off = load_adapter(config)
    assert off._rejects_attachments and off.get_metadata().input_modes == ["text"]
    on = load_adapter(config | {"file_input": True})
    assert not on._rejects_attachments
    assert list(build_agent_card(on).default_input_modes) == ["text", *FILE_SUFFIXES]
    some = load_adapter(config | {"file_input": True, "file_mime_types": ["TEXT/CSV"]})
    assert some.get_metadata().input_modes == ["text", "text/csv"]
    for options, reason in (
        ({"file_input": "true"}, "file_input"),
        ({"file_mime_types": ["text/csv"]}, "requires file_input"),
        ({"file_input": True, "file_mime_types": ["application/pdf"]}, "supported"),
        ({"file_input": True, "working_dir": ""}, "working_dir"),
    ):
        with pytest.raises(ValueError, match=reason):
            load_adapter(config | options)


async def test_files_arrive_and_are_removed(make):
    adapter, fake, workdir = make()
    assert await _send(adapter, "read", CSV, LOG) == _read(CSV, LOG)
    (prompt,) = [frame["message"] for frame in fake.received("prompt")]
    assert prompt.startswith("read\n\nThe user attached these files, in this order.")
    assert "name.csv" not in prompt and "images" not in fake.received("prompt")[0]
    assert not list(workdir.iterdir())
    assert await _send(adapter, "again") == "ok"
    assert fake.received("prompt")[-1]["message"] == "again"
    assert len(fake.pids) == 1


async def test_a_relative_working_dir_still_gives_absolute_paths(make, tmp_path, monkeypatch):
    adapter, _, workdir = make()
    monkeypatch.chdir(tmp_path)
    adapter.working_dir = "project"  # the fake refuses a relative path
    assert await _send(adapter, "read", CSV) == _read(CSV)
    assert not list(workdir.iterdir())


async def test_images_and_files_in_one_message(make):
    adapter, fake, workdir = make(image_input=True, cli_args=["--no-extensions"])
    buffer = BytesIO()
    Image.new("RGB", (2, 3), "red").save(buffer, format="PNG")
    picture = Part(raw=buffer.getvalue(), media_type="image/png")
    assert await _send(adapter, "look", CSV, picture) == _read(CSV)
    (prompt,) = fake.received("prompt")
    assert [base64.b64decode(image["data"]) for image in prompt["images"]] == [picture.raw]
    assert not list(workdir.iterdir())


async def test_files_in_and_out(make):
    adapter, fake, workdir = make(file_output=True)
    answer = await _send(adapter, "convert", CSV)
    assert answer == _read(CSV) and [f.filename for f in answer.files] == ["out.txt"]
    message = fake.received("prompt")[0]["message"]
    assert message.index(".a2a-files-") < message.index(".a2a-out-")
    assert not list(workdir.iterdir())


@pytest.mark.parametrize(
    ("text", "files", "reason"),
    [
        ("", [CSV], "text prompt alongside files"),
        ("  \n", [CSV], "text prompt alongside files"),
        ("/read", [CSV], "slash command"),
        ("read", [Part(raw=b"%PDF-", media_type="application/pdf")], "unsupported file MIME"),
        ("read", [CSV, Part(raw=b"\xff", media_type="text/csv")], "UTF-8"),
        ("read", [Part(url="https://example.com/a.csv", media_type="text/csv")], "URL"),
    ],
)
async def test_a_refused_message_never_reaches_the_agent(make, text, files, reason):
    adapter, fake, workdir = make()
    with pytest.raises(UserFacingError, match=reason):
        await _send(adapter, text, *files)
    assert not fake.pids and not list(workdir.iterdir())
    assert await _send(adapter, "next") == "ok"


async def test_a_failed_write_stops_before_the_agent(make, monkeypatch, caplog):
    adapter, fake, workdir = make()

    def refuse(*_):
        raise OSError(f"{workdir}: {SECRET}")

    monkeypatch.setattr("a2a_adapter._file_input._write_private", refuse)
    with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as caught:
        await _send(adapter, "read", CSV)
    assert not fake.pids and not list(workdir.iterdir())
    assert SECRET not in caplog.text + str(caught.value)


@pytest.mark.parametrize("text", ["empty", "blank"])
async def test_an_answer_without_text_fails(make, text):
    adapter, _, workdir = make()
    with pytest.raises(RuntimeError, match="returned no output"):
        await _send(adapter, text, CSV)
    assert not list(workdir.iterdir())


async def test_files_are_never_dropped_for_a_different_user_input(make):
    adapter, _, _ = make()  # a direct caller; the server passes the message's own text
    assert await adapter.invoke("/help", "ctx", context=_ctx("read", CSV)) == _read(CSV)


async def test_messages_without_attachments_keep_their_path(make, monkeypatch):
    both, fake, _ = make(file_output=True)
    assert await _send(both, "/help") == "ok"
    assert fake.received("prompt")[-1]["message"] == "/help"

    adapter, _, _ = make()
    monkeypatch.setattr(adapter, "_owned_stream", None)  # calling it would fail
    assert await _send(adapter, "plain", context_id="other") == "ok"


@pytest.mark.parametrize("failure", ["fail", "crash"])
async def test_a_failed_turn_stays_private_and_is_not_replayed(make, caplog, failure):
    adapter, fake, workdir = make()
    with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as caught:
        await _send(adapter, failure, CSV)
    assert len(fake.received("prompt")) == 1 and not list(workdir.iterdir())
    for private in (SECRET, ".a2a-files-"):
        assert private not in caplog.text + str(caught.value)
    assert await _send(adapter, "next") == "ok"
    note = _FAILED_NOTE if failure == "fail" else _STOPPED_NOTE
    assert fake.received("prompt")[-1]["message"] == note + "next"


@pytest.mark.parametrize("stop", ["cancel", "close", "timeout", "disconnect", "kill"])
async def test_stop_while_paused_stops_the_agent_before_cleanup(make, stop):
    adapter, fake, workdir = make(timeout=1 if stop == "timeout" else 5)
    ctx = _ctx("hold", CSV)
    async with asyncio.timeout(10), aclosing(adapter.stream("hold", "ctx", context=ctx)) as stream:
        assert await anext(stream) == "started"
        pid = fake.pid
        assert list(workdir.glob(".a2a-files-*/0.csv"))
        if stop == "cancel":
            await adapter.cancel(context=ctx)
            with pytest.raises(CancelledByAdapterError):
                await anext(stream)
        elif stop == "close":
            await adapter.close()
        elif stop == "timeout":
            assert await wait_dead(pid)
            with pytest.raises(AgentTimeoutError):
                await anext(stream)
        elif stop == "kill":
            adapter.kill_children_now()
            with pytest.raises(RuntimeError):
                await anext(stream)
        else:
            await stream.aclose()
        assert not list(workdir.iterdir())
        assert await wait_dead(pid)


@pytest.mark.parametrize("stop", ["cancel", "close"])
async def test_a_waiting_message_writes_nothing(make, stop):
    adapter, fake, workdir = make()
    ctx = _ctx("read", CSV, task="waiting")
    async with asyncio.timeout(10), aclosing(adapter.stream("hold", "ctx")) as first:
        assert await anext(first) == "started"
        waiting = asyncio.create_task(adapter.invoke("read", "ctx", context=ctx))
        await asyncio.sleep(0.05)
        assert not list(workdir.iterdir())
        await (adapter.cancel(context=ctx) if stop == "cancel" else adapter.close())
        with pytest.raises(CancelledByAdapterError if stop == "cancel" else RuntimeError):
            await waiting
        assert not list(workdir.iterdir()) and len(fake.received("prompt")) == 1


@pytest.mark.parametrize("agent", ["pi"], indirect=True)
async def test_pi_must_start_a_turn_with_files(make):
    adapter, fake, workdir = make()
    async with asyncio.timeout(4):  # it fails at once, not at the turn's timeout
        with pytest.raises(RuntimeError, match="did not start"):
            await _send(adapter, "handled", CSV)
    assert await wait_dead(fake.pid) and not list(workdir.iterdir())
