"""Files cross the Pi and omp JSONL boundaries only after successful settlement."""

import asyncio
import base64
import os
from contextlib import aclosing
from io import BytesIO
from types import SimpleNamespace

import pytest
from a2a.types import Message, Part
from PIL import Image

from a2a_adapter import OmpAdapter, PiAdapter, build_agent_card, load_adapter
from a2a_adapter._file_output import OUTPUT_TYPES
from a2a_adapter.base_adapter import _FAILED_NOTE, _STOPPED_NOTE
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError
from tests.omp_fake import SETTLED, START, FakeOmp, ended, frames, pi_failure
from tests.process_helpers import wait_dead

pytestmark = pytest.mark.skipif(os.name != "posix", reason="fake RPC processes require POSIX")
ACK = {"reply": {}}
BEGUN = {"frame": {"type": "agent_start"}}
FILE = {"export": {"report.csv": "a,b\n1,2\n"}}
USER_IMAGE = {"role": "user", "content": [{"type": "image"}]}
SECRET = "private-rpc-error-63b1"


def _frames(events):
    return [{"frame": frame} for frame in frames(events)]


DONE = _frames([START, ended("stop")])  # an assistant message without text


@pytest.fixture(params=["pi", "omp"])
def agent(request):
    return request.param


def _context(task):
    return SimpleNamespace(task_id=task, message=Message(parts=[Part(text="export")]))


@pytest.fixture
async def rpc(tmp_path, agent):
    sessions = str(tmp_path / "sessions")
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
            "export": [
                ACK,
                {"frame": START},
                {"delta": "checking"},
                FILE,
                {"frame": START},
                {"delta": "re"},
                {"delta": "ady"},
                ending,
            ],
            "only": [ACK, FILE, ending],
            "empty": [ACK, BEGUN, ending],
            "skipped": [ACK, {"export": {"nested": None}}, ending],
            "mixed": [ACK, {"delta": "ok"}, FILE, {"export": {"link": None}}, ending],
            "hold": [ACK, FILE, {"delta": "started"}, {"until_abort": True}],
            "fail": [ACK, BEGUN, FILE, {"delta": "partial"}, failure, ending],
            "crash": [ACK, FILE, {"stderr": SECRET}, {"exit": 3}],
            "late": [
                ACK,
                {"delta": "working"},
                {"result": {"settled": False}},
                FILE,
                {"settled": True},
            ],
            "wake-error": [
                ACK,
                FILE,
                {"result": {"settled": False}},
                {"frame": {"type": "agent_end", "messages": [ended("error", SECRET)["message"]]}},
                {"settled": True},
            ],
            "look": [
                {"reply": {"data": {"disposition": "started"}}},
                {"frame": {"type": "message_start", "message": USER_IMAGE}},
                FILE,
                ending,
            ],
            "indented": [ACK, {"delta": "  "}, {"delta": "  a: 1"}, ending],
            "retried": [ACK, *_frames(pi_failure(SECRET, retry=True)), FILE, *DONE, ending],
            "retried-empty": [ACK, *_frames(pi_failure(SECRET, "ha", retry=True)), *DONE, ending],
            "handled": [{"reply": {"data": {"disposition": "handled"}}}],
            "queued": [{"reply": {"data": {"disposition": "queued"}}}],
            "aborted": [ACK, FILE, {"frame": {"type": "agent_settled", "aborted": True}}],
        },
    }
    fake = FakeOmp(tmp_path, scenario)
    options = {f"{agent}_command": fake.command, "env_vars": fake.env}
    cls = PiAdapter if agent == "pi" else OmpAdapter
    adapter = cls(str(tmp_path), file_output=True, timeout=5, session_dir=sessions, **options)
    try:
        yield adapter, fake
    finally:
        await adapter.close()
        fake.kill_all()


def test_options_and_card(agent, tmp_path):
    config = {"adapter": agent, "working_dir": str(tmp_path)}
    assert load_adapter(config).get_metadata().output_modes == ["text"]
    on = load_adapter(config | {"file_output": True})
    card = build_agent_card(on)
    assert card.capabilities.streaming and on._rejects_attachments
    assert list(card.default_output_modes) == ["text", *OUTPUT_TYPES]
    for options in ({"file_output": "true"}, {"working_dir": ""}):
        with pytest.raises(ValueError, match="file_output"):
            load_adapter(config | {"file_output": True} | options)


async def test_exports_and_reuses_process_but_not_directory(rpc, tmp_path):
    adapter, fake = rpc
    reply = await adapter.invoke("export", "same")
    assert reply.messages == ("checking", "ready") and reply == "checking\n\nready"
    assert reply.files == (Part(raw=b"a,b\n1,2\n", media_type="text/csv", filename="report.csv"),)
    only = await adapter.invoke("only", "same")
    assert not only and only.files == reply.files
    plain = await adapter.invoke("text", "same")
    assert plain == "ok" and not plain.files
    assert len(fake.pids) == 1
    prompts = [frame["message"] for frame in fake.received("prompt")]
    assert len({p.split(".a2a-out-")[-1] for p in prompts}) == 3
    assert not list(tmp_path.glob(".a2a-out-*"))


async def test_slash_command_is_not_rewritten(rpc, tmp_path):
    adapter, fake = rpc
    assert await adapter.invoke("/help", "same") == "ok"
    assert fake.received("prompt")[0]["message"] == "/help"
    assert not list(tmp_path.glob(".a2a-out-*"))


async def test_skipped_file_and_empty_reply(rpc, tmp_path):
    adapter, _ = rpc
    assert await adapter.invoke("skipped") == "[Not sent: `nested` (not a regular file)]"
    stream = adapter.stream("mixed")
    assert await anext(stream) == "ok"
    assert await anext(stream) == "\n\n[Not sent: `link` (not a regular file)]"
    assert (await anext(stream)).filename == "report.csv"
    assert not list(tmp_path.glob(".a2a-out-*"))
    await stream.aclose()
    with pytest.raises(RuntimeError, match="no output"):
        await adapter.invoke("empty")


@pytest.mark.parametrize("failure", ["fail", "crash"])
async def test_failure_never_publishes_partial_files_or_replays(rpc, tmp_path, caplog, failure):
    adapter, fake = rpc
    seen = []
    with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as exc:
        async for chunk in adapter.stream(failure, "ctx"):
            seen.append(chunk)
    assert all(isinstance(chunk, str) for chunk in seen)
    assert len(fake.received("prompt")) == 1
    assert not list(tmp_path.glob(".a2a-out-*"))
    assert SECRET not in caplog.text + str(exc.value)


@pytest.mark.parametrize("stop", ["cancel", "close", "timeout", "disconnect", "kill"])
async def test_stop_while_paused_stops_rpc_before_cleanup(rpc, tmp_path, stop):
    adapter, fake = rpc
    if stop == "timeout":
        adapter.timeout = 1.0
    ctx = _context("t")
    async with asyncio.timeout(10), aclosing(adapter.stream("hold", "same", context=ctx)) as stream:
        assert await anext(stream) == "started"
        pid = fake.pid
        assert list(tmp_path.glob(".a2a-out-*/files/report.csv"))
        if stop == "cancel":
            await adapter.cancel(context=ctx)
            with pytest.raises(CancelledByAdapterError):
                await anext(stream)
        elif stop == "close":
            await adapter.close()
        elif stop == "kill":  # Ctrl+C
            adapter.kill_children_now()
            with pytest.raises(RuntimeError):
                await anext(stream)
        elif stop == "timeout":
            assert await wait_dead(pid)
            with pytest.raises(AgentTimeoutError):
                await anext(stream)
        else:
            await stream.aclose()
        assert not list(tmp_path.glob(".a2a-out-*"))
        assert await wait_dead(pid)
    if stop == "cancel":
        assert await adapter.invoke("next", "same") == "ok"
        assert fake.received("prompt")[-1]["message"].startswith(_STOPPED_NOTE + "next")


async def test_queued_cancel_and_parallel_context_isolation(rpc, tmp_path):
    adapter, fake = rpc
    ctx = _context("queued")
    async with asyncio.timeout(10), aclosing(adapter.stream("hold", "same")) as first:
        assert await anext(first) == "started"
        (folder,) = tmp_path.glob(".a2a-out-*")
        waiting = asyncio.create_task(adapter.invoke("never", "same", context=ctx))
        await asyncio.sleep(0)
        await adapter.cancel(context=ctx)
        with pytest.raises(CancelledByAdapterError):
            await waiting
        other = await adapter.invoke("only", "other")
        assert other.files[0].filename == "report.csv"
        assert list(tmp_path.glob(".a2a-out-*")) == [folder]
        assert len(fake.received("prompt")) == 2
    assert not list(tmp_path.glob(".a2a-out-*"))


async def test_terminal_signals_are_agent_specific(rpc, agent):
    adapter, _ = rpc
    if agent == "pi":
        with pytest.raises(RuntimeError, match="aborted"):
            await adapter.invoke("aborted")
    else:
        answer = await adapter.invoke("late")
        assert answer == "working" and answer.files[0].filename == "report.csv"
        with pytest.raises(RuntimeError):
            await adapter.invoke("wake-error")


async def test_image_turn_names_the_outbox_after_the_message(rpc, agent, tmp_path):
    adapter, fake = rpc
    buffer = BytesIO()
    Image.new("RGB", (2, 3), "red").save(buffer, format="PNG")
    message = Message(
        parts=[Part(text="look"), Part(raw=buffer.getvalue(), media_type="image/png")]
    )
    context = SimpleNamespace(task_id="t", message=message, get_user_input=lambda: "look")
    both = type(adapter)(
        str(tmp_path),
        file_output=True,
        image_input=True,
        cli_args=["--no-extensions"],
        timeout=5,
        session_dir=adapter.session_dir,
        env_vars=fake.env,
        **{f"{agent}_command": fake.command},
    )
    try:
        answer = await both.invoke("look", "ctx", context=context)
    finally:
        await both.close()
    assert not answer and answer.files[0].filename == "report.csv"
    (prompt,) = fake.received("prompt")
    assert prompt["message"].startswith("look\n\nIf the user should get a file from you,")
    assert [base64.b64decode(image["data"]) for image in prompt["images"]] == [buffer.getvalue()]
    assert not list(tmp_path.glob(".a2a-out-*"))


@pytest.mark.parametrize("agent", ["pi"], indirect=True)
@pytest.mark.parametrize("disposition", ["handled", "queued"])
async def test_pi_must_start_a_file_turn(rpc, tmp_path, disposition):
    adapter, fake = rpc
    async with asyncio.timeout(4):  # it fails at once, not at the turn's timeout
        with pytest.raises(RuntimeError, match="did not start"):
            await adapter.invoke(disposition, "ctx")
    assert await wait_dead(fake.pid)  # a late run cannot reach the next message
    await adapter.invoke("next", "ctx")
    assert fake.received("prompt")[-1]["message"].startswith(_STOPPED_NOTE + "next")
    assert not list(tmp_path.glob(".a2a-out-*"))


async def test_leading_indentation_is_kept(rpc):
    adapter, _ = rpc
    assert await adapter.invoke("indented") == "    a: 1"


@pytest.mark.parametrize("stop", ["cancel", "timeout"])
async def test_stop_while_waiting_for_a_place(rpc, tmp_path, stop):
    adapter, fake = rpc
    adapter._places = asyncio.Semaphore(1)
    ctx = _context("waiting")
    async with asyncio.timeout(10), aclosing(adapter.stream("hold", "one")) as first:
        assert await anext(first) == "started"
        adapter.timeout = 0.3 if stop == "timeout" else 5
        waiting = asyncio.create_task(adapter.invoke("never", "two", context=ctx))
        await asyncio.sleep(0)
        if stop == "cancel":
            await adapter.cancel(context=ctx)
        with pytest.raises(CancelledByAdapterError if stop == "cancel" else AgentTimeoutError):
            await waiting
        assert len(fake.received("prompt")) == len(list(tmp_path.glob(".a2a-out-*"))) == 1
    assert (await adapter.invoke("only", "two")).files


@pytest.mark.parametrize("agent", ["pi"], indirect=True)
async def test_a_file_is_an_answer_after_pi_retried(rpc):
    adapter, fake = rpc
    answer = await adapter.invoke("retried", "ctx")
    assert not answer and answer.files[0].filename == "report.csv"
    with pytest.raises(RuntimeError, match="Pi turn failed"):  # no answer after the error
        await adapter.invoke("retried-empty", "ctx")
    await adapter.invoke("next", "ctx")
    prompts = [frame["message"] for frame in fake.received("prompt")]
    assert prompts[1].startswith("retried-empty") and prompts[2].startswith(_FAILED_NOTE + "next")


@pytest.mark.parametrize("failure", ["fail", "empty"])
async def test_the_next_message_names_a_failed_file_turn(rpc, failure):
    adapter, fake = rpc
    with pytest.raises(RuntimeError):
        await adapter.invoke(failure, "ctx")
    assert await adapter.invoke("next", "ctx") == "ok"
    assert fake.received("prompt")[-1]["message"].startswith(_FAILED_NOTE + "next")
    assert len(fake.pids) == 1
