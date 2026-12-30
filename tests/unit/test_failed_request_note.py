"""Pi and omp are told when the previous request failed while they went on running.

The request is still in their session without an answer, so they would carry it
out with the next message. A real RPC process of each adapter plays a fake agent.
The fake omp cannot take a request out, as an older one (see test_omp_stopped_request.py).
"""

import asyncio
from types import SimpleNamespace

import pytest
from a2a.types import Message, Part

from a2a_adapter import OmpAdapter, PiAdapter, _image_input
from a2a_adapter.base_adapter import _FAILED_NOTE, _STOPPED_NOTE
from a2a_adapter.exceptions import CancelledByAdapterError
from tests.omp_fake import SETTLED, START, FakeOmp, ended, frames, pi_failure
from tests.process_helpers import only_conversation

LOST = "Connection error: http://provider.invalid"
CRASH = [{"reply": {}}, {"exit": 1}]
REFUSED = [{"reply": {"success": False}}]
RUN = {"type": "agent_start"}  # the message is in the session from here on
IMAGE = {"type": "message_start", "message": {"role": "user", "content": [{"type": "image"}]}}


def pi_turn(*events):
    return [{"reply": {"data": {"disposition": "started"}}}] + [
        {"frame": frame} for frame in frames([RUN, *events, SETTLED])
    ]


def omp_turn(*actions, **result):
    return [{"reply": {}}, {"frame": RUN}, *actions, {"result": result}]


def background_run(reason):
    """A turn that was answered, then went on in the background."""
    message = {"role": "assistant", "stopReason": reason}
    end = {"frame": {"type": "agent_end", "messages": [message]}}
    return [*omp_turn({"delta": "started"}, settled=False), end, {"settled": True}]


ANSWER = {"pi": pi_turn(START, "ok", ended("stop")), "omp": omp_turn({"delta": "ok"})}
FAILURE = {
    "pi": pi_turn(*pi_failure(LOST, retry=True), *pi_failure(LOST)),
    "omp": omp_turn(status="error", error={"message": LOST}),
}
# Each leaves the request in the session without a complete answer.
FAILURES = {
    "pi: no model": ("pi", FAILURE["pi"]),
    "pi: no model after some text": ("pi", pi_turn(*pi_failure(LOST, "par"))),
    "pi: aborted by itself": ("pi", pi_turn(START, ended("aborted"))),
    "pi: empty answer": ("pi", pi_turn(START, ended("stop"))),
    "omp: no model": ("omp", FAILURE["omp"]),
    "omp: no model after some text": (
        "omp",
        omp_turn({"delta": "par"}, status="error", error={"message": LOST}),
    ),
    "omp: cost cap": ("omp", omp_turn(status="error", error={"code": "cost_cap"})),
    "omp: unknown status": ("omp", omp_turn({"delta": "par"}, status="new")),
    "omp: aborted by itself": ("omp", omp_turn(status="aborted")),
    "omp: empty answer": ("omp", omp_turn()),
    "omp: background run failed": ("omp", background_run("error")),
    "omp: background run aborted": ("omp", background_run("aborted")),
}


class Agent:
    """An adapter with a fake agent that answers every message without a script."""

    def __init__(self, name, tmp_path, scripts) -> None:
        scenario = {"prompts": {"*": ANSWER[name], **scripts}}
        if name == "pi":
            scenario["startup"] = {"no_ready": True}
        self.fake = FakeOmp(tmp_path, scenario)
        cls, command = {"pi": (PiAdapter, "pi_command"), "omp": (OmpAdapter, "omp_command")}[name]
        self.adapter = cls(
            str(tmp_path),
            session_dir=str(tmp_path / "s"),
            env_vars=self.fake.env,
            cli_args=["--no-extensions"],
            image_input=True,
            **{command: self.fake.command},
        )

    @property
    def sent(self):
        return [frame["message"] for frame in self.fake.received("prompt")]

    async def ask(self, text, *, image=False):
        parts = [Part(text=text)] + [Part(raw=b"x", media_type="image/png")] * image
        context = SimpleNamespace(task_id=f"task {text}", message=Message(parts=parts))
        return await self.adapter.invoke(text, context_id="ctx", context=context)

    async def fail(self, text, **kwargs):
        with pytest.raises(RuntimeError):
            await self.ask(text, **kwargs)


@pytest.fixture
async def start(tmp_path):
    agents = []

    def make(name, **scripts):
        agents.append(Agent(name, tmp_path, scripts))
        return agents[-1]

    yield make
    for agent in agents:
        await agent.adapter.close()


both = pytest.mark.parametrize("name", ["pi", "omp"])


@pytest.mark.parametrize("name, turn", FAILURES.values(), ids=FAILURES)
async def test_only_the_next_message_carries_the_note(start, name, turn):
    agent = start(name, job=turn)
    await agent.fail("job")
    assert [await agent.ask(text) for text in ("next", "later")] == ["ok", "ok"]
    assert agent.sent == ["job", _FAILED_NOTE + "next", "later"]
    assert len(agent.fake.pids) == 1  # it was not restarted for that


@both
async def test_a_failed_image_turn_leaves_the_note(start, name, monkeypatch):
    image = _image_input.ImageInput((_image_input.InlineImage(b"x", "image/png"),))
    monkeypatch.setattr(_image_input, "extract_image_input", lambda *_, **__: image)
    reply, run, *rest = FAILURE[name]
    agent = start(name, job=[reply, run, {"frame": IMAGE}, *rest])
    await agent.fail("job", image=True)
    assert await agent.ask("next") == "ok"
    assert agent.sent == ["job", _FAILED_NOTE + "next"]
    assert len(agent.fake.pids) == 1


@both
async def test_every_failed_message_is_named_until_one_is_answered(start, name):
    turns = {"job": FAILURE[name], _FAILED_NOTE + "again": FAILURE[name]}
    agent = start(name, **turns)
    await agent.fail("job")
    await agent.fail("again")
    for text in ("next", "later"):
        await agent.ask(text)
    assert agent.sent == ["job", _FAILED_NOTE + "again", _FAILED_NOTE + "next", "later"]


@both
async def test_the_note_names_how_the_last_request_ended(start, name):
    turns = {
        "job": FAILURE[name],
        _FAILED_NOTE + "crash": CRASH,
        _STOPPED_NOTE + "again": FAILURE[name],
    }
    agent = start(name, **turns)
    for text in ("job", "crash", "again"):
        await agent.fail(text)
    await agent.ask("next")
    assert agent.sent[1:] == [
        _FAILED_NOTE + "crash",
        _STOPPED_NOTE + "again",
        _FAILED_NOTE + "next",
    ]


@both
async def test_a_message_that_was_never_accepted_changes_nothing(start, name):
    turns = {"refused": REFUSED, "job": FAILURE[name], _FAILED_NOTE + "refused": REFUSED}
    agent = start(name, **turns)
    await agent.ask("first")
    await agent.fail("refused")
    await agent.ask("second")
    for text in ("job", "refused"):
        await agent.fail(text)
    await agent.ask("next")
    assert agent.sent[:4] == ["first", "refused", "second", "job"]
    assert agent.sent[4:] == [_FAILED_NOTE + "refused", _FAILED_NOTE + "next"]


@both
async def test_a_slash_command_is_sent_unchanged_and_the_note_waits(start, name):
    agent = start(name, job=FAILURE[name])
    await agent.fail("job")
    for text in ("/compact", "next"):
        await agent.ask(text)
    assert agent.sent == ["job", "/compact", _FAILED_NOTE + "next"]


@both
async def test_a_failed_slash_command_leaves_a_note_but_replaces_none(start, name):
    agent = start(name, **{"/skill:x": FAILURE[name], "crash": CRASH})
    await agent.fail("/skill:x")
    await agent.ask("next")
    await agent.fail("crash")
    await agent.fail("/skill:x")
    await agent.ask("later")
    assert agent.sent == [
        "/skill:x",
        _FAILED_NOTE + "next",
        "crash",
        "/skill:x",
        _STOPPED_NOTE + "later",
    ]


@pytest.mark.parametrize(
    "result",
    [
        {"status": "error", "agentInvoked": False, "error": {"message": "No API key found"}},
        {"status": "error", "error": {"code": "cost_cap"}},
        {"status": "aborted"},
    ],
    ids=["no key", "cost cap", "dropped"],
)
async def test_a_prompt_that_omp_accepted_but_did_not_start_changes_nothing(start, result):
    unstarted = [{"reply": {}}, {"result": result}]
    turns = {"early": unstarted, "crash": CRASH, _STOPPED_NOTE + "late": unstarted}
    agent = start("omp", **turns)
    await agent.fail("early")
    await agent.ask("next")
    for text in ("crash", "late"):
        await agent.fail(text)
    await agent.ask("last")
    assert agent.sent == ["early", "next", "crash", _STOPPED_NOTE + "late", _STOPPED_NOTE + "last"]


async def test_a_run_of_omp_that_starts_before_the_reply_counts(start):
    """omp's /retry starts the run on its own, so either can come first."""
    reply = {"reply": {"data": {"agentInvoked": True}}}
    agent = start("omp", **{"/retry": [{"frame": RUN}, reply, {"result": {"status": "error"}}]})
    await agent.fail("/retry")
    await agent.ask("next")
    assert agent.sent == ["/retry", _FAILED_NOTE + "next"]


async def test_no_note_when_a_retry_of_pi_saved_the_turn(start):
    saved = pi_turn(*pi_failure(LOST, retry=True), START, "ok", ended("stop"))
    agent = start("pi", job=saved)
    for text in ("job", "next"):
        await agent.ask(text)
    assert agent.sent == ["job", "next"]


async def test_no_note_when_omp_never_got_the_canceled_message(start):
    agent = start("omp")
    await agent.ask("first")
    rpc = only_conversation(agent.adapter)._rpc
    async with rpc._write_lock:  # something else is being written
        turn = asyncio.create_task(agent.ask("job"))
        while rpc._active is None:
            await asyncio.sleep(0)
        await agent.adapter.cancel(context=SimpleNamespace(task_id="task job", context_id="ctx"))
    with pytest.raises(CancelledByAdapterError):
        await turn
    await agent.ask("next")
    assert agent.sent == ["first", "next"]
    assert len(agent.fake.pids) == 1
