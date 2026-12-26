"""How a stopped or failed request without an answer is taken out of omp's session."""

import asyncio
import os
import signal

import httpx
import pytest

from a2a_adapter import OmpAdapter, to_a2a
from a2a_adapter.base_adapter import _FAILED_NOTE, _STOPPED_NOTE
from a2a_adapter.integrations import omp
from a2a_adapter.integrations._rpc_pool import digest_name
from a2a_adapter.integrations.omp import _REMOVED_NOTE, OmpProcessLostError, OmpTurnError
from tests.e2e.harness import call, message
from tests.omp_fake import FakeOmp
from tests.process_helpers import is_alive, only_conversation, wait_dead


def entry(id, parent, **message):
    kind = {"type": "message", "message": message} if message else {"type": "custom"}
    return {"id": id, "parentId": parent, **kind}


def said(id, parent, stop, *content):
    return entry(id, parent, role="assistant", stopReason=stop, content=list(content))


CALL = {"type": "toolCall", "name": "bash"}
TEXT = {"type": "text", "text": "hi"}
THOUGHT = {"type": "thinking", "thinking": "hm"}
LISTED = entry("r", "c", role="toolResult", content=[TEXT], details=["a.py"])  # by an extension
NOT_RUN = entry("n", "c", role="toolResult", content=[TEXT], details={"executed": False})
FILE = entry("f", "job", role="fileMention")  # omp saves an @file named in the request
RESULT = entry("r", "c", role="toolResult", content=[TEXT])


def tail(entries, leaf):
    return {"data": {"entries": entries, "leafId": leaf}}


ANSWERED = tail([said("b", "old", "stop", TEXT)], "b")


def scenario(entries, leaf, **replies):
    messages = [{"entryId": "old", "text": "a"}, {"entryId": "job", "text": "run it"}]
    return {
        "open_session": {"resumed": True},
        "replies": {
            "get_branch_messages": {"data": {"messages": messages}},
            "get_entries": [tail(entries, leaf), ANSWERED],
            "navigate_tree": {"data": {"cancelled": False}},
            **replies,
        },
    }


CRASH = {"prompts": {"job": [{"reply": {}}, {"exit": 1}]}}
UNSTOPPED = scenario([said("a", "job", "stop", TEXT)], "a")


def server(tmp_path):
    """A server, and a way to ask it: an omp started for that message plays ``scenario``."""
    fake = FakeOmp(tmp_path)
    adapter = OmpAdapter(
        str(tmp_path), omp_command=fake.command, session_dir=str(tmp_path / "s"), env_vars=fake.env
    )

    async def ask(text, context_id, scenario):
        fake.scenario = scenario
        adapter.env_vars = fake.env
        await adapter.invoke(text, context_id=context_id)

    return fake, adapter, ask


def texts(fake):
    return [frame["message"] for frame in fake.received("prompt")]


def moves(fake):
    """The session folder of each ``navigate_tree``."""
    log = [(e["pid"], e["frame"]) for e in fake.log() if e["dir"] == "in"]
    folders = {pid: f["sessionDir"] for pid, f in log if f["type"] == "open_session"}
    return [folders[pid] for pid, f in log if f["type"] == "navigate_tree"]


async def prompts(tmp_path, after, *messages, stopped=False):
    """Send messages to a server that opens the session of scenario ``after``.

    With ``stopped`` the same server lost omp in a turn before that.
    """
    fake, adapter, ask = server(tmp_path)
    async with adapter:
        if stopped:
            with pytest.raises(OmpProcessLostError):
                await ask("job", "ctx", CRASH)
        for message in messages:
            await ask(message, "ctx", after)
    return fake, [text for text in texts(fake) if text != "job"]


@pytest.mark.parametrize(
    "entries, leaf",
    [
        ([], "job"),
        ([said("a", "job", "aborted")], "a"),
        ([said("a", "job", "aborted", THOUGHT), entry("x", "a")], "x"),
        ([said("c", "job", "toolUse", CALL), entry("x", "c")], "x"),
        ([said("a", "job", "aborted", THOUGHT, TEXT)], "a"),
        ([said("e", "job", "error")], "e"),
        ([said("e", "job", "error"), said("a", "e", "aborted")], "a"),
        ([said("c", "job", "aborted", CALL), entry("x", "c"), {**NOT_RUN, "parentId": "x"}], "n"),
        ([FILE], "f"),
        ([FILE, said("a", "f", "aborted")], "a"),
    ],
    ids=[
        "killed",
        "canceled",
        "while thinking",
        "crash in its first command",
        "while writing text",
        "provider error",
        "canceled during a retry",
        "canceled before its command started",
        "killed, names a file",
        "canceled, names a file",
    ],
)
@pytest.mark.parametrize("stopped", [True, False], ids=["same server", "after a restart"])
async def test_an_unanswered_request_is_taken_out(tmp_path, entries, leaf, stopped):
    fake, sent = await prompts(tmp_path, scenario(entries, leaf), "next", "later", stopped=stopped)
    assert [f["since"] for f in fake.received("get_entries")] == ["job", "old"]
    assert [f["entryId"] for f in fake.received("navigate_tree")] == ["job"]
    assert sent == [_REMOVED_NOTE + "next", "later"]


async def test_every_unanswered_request_at_the_end_is_taken_out(tmp_path):
    """The provider refused the job, then "try again" was canceled."""
    refused = said("e", "job", "error")
    again = entry("again", "e", role="user", content=[TEXT])
    canceled = said("a", "again", "aborted")
    ids = ("old", "job", "again")
    replies = {
        "get_branch_messages": {"data": {"messages": [{"entryId": i, "text": i} for i in ids]}},
        "get_entries": [tail([canceled], "a"), tail([refused, again, canceled], "e"), ANSWERED],
    }
    fake, sent = await prompts(tmp_path, scenario([], "job", **replies), "next", stopped=True)
    assert [f["entryId"] for f in fake.received("navigate_tree")] == ["again", "job"]
    assert sent == [_REMOVED_NOTE + "next"]


async def test_the_note_fits_when_omp_takes_out_only_some(tmp_path):
    moves = [{"data": {"cancelled": False}}, {"success": False, "error": "busy"}]
    replies = {"get_entries": [tail([], "job"), tail([], "old")], "navigate_tree": moves}
    fake, sent = await prompts(tmp_path, scenario([], "job", **replies), "next")
    assert [f["entryId"] for f in fake.received("navigate_tree")] == ["job", "old"]
    assert sent == [_REMOVED_NOTE + "next"]


@pytest.mark.parametrize(
    "entries, leaf",
    [
        ([said("a", "job", "stop", TEXT)], "a"),
        ([said("c", "job", "toolUse", CALL), LISTED], "r"),
        ([said("c", "job", "toolUse", TEXT, CALL)], "c"),
        ([said("a", "job", "stop", TEXT), said("b", "a", "aborted", TEXT)], "b"),
        ([said("c", "job", "toolUse", CALL), RESULT, said("a", "r", "aborted")], "a"),
        ([said("a", "job", "aborted"), entry("x", "old")], "x"),
        ([said("a", "job", "aborted"), {**entry("x", "a"), "type": "reset_boundary"}], "x"),
        ([said("a", "job", "aborted"), {**entry("x", "a"), "type": "compaction"}], "x"),
    ],
    ids=[
        "answered",
        "a command of an extension ran",
        "said something, then crashed in a command",
        "a completed message, then an aborted one",
        "a command ran",
        "on another branch",
        "cleared",
        "compacted",
    ],
)
async def test_a_request_with_an_answer_stays(tmp_path, entries, leaf):
    fake, sent = await prompts(tmp_path, scenario(entries, leaf), "next", stopped=True)
    assert fake.received("navigate_tree") == []
    assert sent == [_STOPPED_NOTE + "next"]


@pytest.mark.parametrize(
    "replies",
    [
        {"get_branch_messages": {"success": False, "error": "too large"}},
        {"get_branch_messages": {"data": {"messages": []}}},
        {"get_entries": {"success": False, "error": "unknown"}},
        {"navigate_tree": {"success": False, "error": "busy"}},
        {"navigate_tree": {"data": {"cancelled": True}}},
    ],
)
async def test_the_usual_note_when_omp_cannot_take_it_out(tmp_path, replies):
    fake, sent = await prompts(tmp_path, scenario([], "job", **replies), "next", stopped=True)
    assert sent == [_STOPPED_NOTE + "next"]


@pytest.fixture
def no_endless_loop():
    """A loop that never awaits blocks every asyncio timeout: end it with a signal."""

    def fail(*_):
        raise AssertionError("omp's reply is read in an endless loop")

    before = signal.signal(signal.SIGALRM, fail)
    signal.alarm(30)  # far more than the test needs on a loaded machine
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, before)


@pytest.mark.parametrize(
    "replies",
    [
        {"get_entries": tail([entry("x", "y"), entry("y", "x")], "x")},
        {"get_entries": tail([{"type": "custom"}, {"type": "custom", "id": "x"}], "x")},
        {
            "get_branch_messages": {"data": {"messages": [{"text": "no id"}]}},
            "get_entries": tail([], None),
        },
        {"get_branch_messages": {"data": {"messages": ["job"]}}},
        {"get_branch_messages": {"data": ["job"]}},
        {"get_branch_messages": {"data": {"messages": 1}}},
        {"get_entries": {"data": ["x"]}},
        {"get_entries": tail(["x"], "x")},
        {"get_entries": tail(1, "x")},
        {"get_entries": tail([], ["job"])},
        {"get_entries": tail([entry(["x"], "job")], "job")},
        {"get_entries": tail([{"id": "x", "parentId": "job"}], "x")},
        {"get_entries": tail([{**RESULT, "parentId": "job", "message": "text"}], "r")},
        {"get_entries": tail([entry("c", "job", role="assistant", stopReason="toolUse")], "c")},
        {"get_entries": tail([said("c", "job", "toolUse", "text")], "c")},
        {"get_entries": tail([said("c", "job", "toolUse", {"type": "text", "text": 1})], "c")},
        {"navigate_tree": {"data": "moved"}},
    ],
    ids=[
        "cycle",
        "entry without id",
        "request without id",
        "request is no object",
        "requests reply is no object",
        "requests are no list",
        "entries reply is no object",
        "entry is no object",
        "entries are no list",
        "end is no id",
        "id is no text",
        "entry without type",
        "message is no object",
        "message without content",
        "block is no object",
        "text is no text",
        "move reply is no object",
    ],
)
async def test_a_damaged_reply_leaves_the_request_in(tmp_path, replies, no_endless_loop):
    fake, sent = await prompts(tmp_path, scenario([], "job", **replies), "next", stopped=True)
    assert len(fake.received("navigate_tree")) == ("navigate_tree" in replies)
    assert sent == [_STOPPED_NOTE + "next"]


async def test_a_slash_command_is_sent_unchanged_and_the_note_waits(tmp_path):
    fake, sent = await prompts(tmp_path, scenario([], "job"), "/compact", "next")
    assert sent == ["/compact", _REMOVED_NOTE + "next"]


async def test_the_note_survives_a_new_process_that_finds_nothing(tmp_path):
    """/compact after the removal, then an idle close: the request is on no branch any more."""
    fake, adapter, ask = server(tmp_path)
    async with adapter:
        await ask("/compact", "A", scenario([], "job"))
        await ask("other", "B", UNSTOPPED)
        adapter._start_closing(adapter._conversations[digest_name("A")])
        await asyncio.wait(adapter._closers)
        await ask("next", "A", scenario([entry("x", "old")], "x"))
        await ask("later", "B", UNSTOPPED)
    assert moves(fake) == [str(tmp_path / "s" / digest_name("A"))]
    assert texts(fake) == ["/compact", "other", _REMOVED_NOTE + "next", "later"]


@pytest.mark.parametrize(
    "entries, leaf, note",
    [
        ([said("e", "job", "error")], "e", _REMOVED_NOTE),
        ([said("c", "job", "toolUse", CALL), RESULT, said("e", "r", "error")], "e", _FAILED_NOTE),
    ],
    ids=["no answer", "a command ran"],
)
async def test_a_failed_request_gets_one_note_after_an_idle_close(tmp_path, entries, leaf, note):
    fake, adapter, ask = server(tmp_path)
    lost = [{"reply": {}}, {"frame": {"type": "agent_start"}}, {"result": {"status": "error"}}]
    async with adapter:
        with pytest.raises(OmpTurnError):
            await ask("job", "A", {"prompts": {"job": lost}})
        adapter._start_closing(adapter._conversations[digest_name("A")])
        await asyncio.wait(adapter._closers)
        for text in ("next", "later"):
            await ask(text, "A", scenario(entries, leaf))
    assert texts(fake) == ["job", note + "next", "later"]


async def test_a_forgotten_conversation_still_loses_only_its_own_request(tmp_path, monkeypatch):
    monkeypatch.setattr(OmpAdapter, "_MAX_SESSIONS", 1)
    fake, adapter, ask = server(tmp_path)
    async with adapter:
        with pytest.raises(OmpProcessLostError):
            await ask("job", "A", CRASH)
        await ask("other", "B", UNSTOPPED)
        assert list(adapter._conversations) == [digest_name("B")]
        await ask("next", "A", scenario([], "job"))
        await ask("later", "B", UNSTOPPED)
    assert moves(fake) == [str(tmp_path / "s" / digest_name("A"))]
    assert texts(fake) == ["job", "other", _REMOVED_NOTE + "next", "later"]


async def test_a_stopped_slash_command_keeps_the_waiting_note(tmp_path):
    """The next opening finds nothing to take out: the request is on no branch any more."""
    fake, adapter, ask = server(tmp_path)
    crash = {"prompts": {"/skill:x": [{"reply": {}}, {"exit": 1}]}}
    async with adapter:
        with pytest.raises(OmpProcessLostError):
            await ask("/skill:x", "A", {**scenario([], "job"), **crash})
        await ask("next", "A", scenario([entry("x", "old")], "x"))
    assert texts(fake) == ["/skill:x", _REMOVED_NOTE + "next"]


async def test_a_message_canceled_during_the_removal_leaves_a_working_conversation(tmp_path):
    fake, adapter, ask = server(tmp_path)
    async with adapter:
        no_answer = {"id": "of no request"}
        never = asyncio.create_task(ask("never", "A", scenario([], "job", navigate_tree=no_answer)))
        await fake.wait_received("navigate_tree")
        never.cancel()
        with pytest.raises(asyncio.CancelledError):
            await never
        assert not is_alive(fake.pid)
        await ask("next", "A", scenario([], "job"))  # omp saved nothing: the request is still there
    assert texts(fake) == [_REMOVED_NOTE + "next"]


async def test_a_new_session_is_not_searched(tmp_path):
    new = {**scenario([], "job"), "open_session": {"resumed": False}}
    fake, sent = await prompts(tmp_path, new, "next")
    assert sent == ["next"]
    assert not any(fake.received(kind) for kind in new["replies"])


@pytest.mark.parametrize("settles", [True, False], ids=["settles", "ignores the abort"])
async def test_tasks_cancel_of_a_running_request_takes_it_out(tmp_path, settles):
    """The SDK interrupts the turn only after cancel(), when omp is already gone."""
    fake = FakeOmp(tmp_path)
    fake.scenario = {"prompts": {"job": [{"reply": {}}, {"delta": "a"}, {"until_abort": True}]}}
    if not settles:
        fake.scenario["on_abort"] = []
    adapter = OmpAdapter(
        str(tmp_path),
        omp_command=fake.command,
        session_dir=str(tmp_path / "s"),
        env_vars=fake.env,
        cancel_grace_timeout=5 if settles else 0.2,
    )
    transport = httpx.ASGITransport(app=to_a2a(adapter))
    async with adapter, httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        params = message("job", context_id="ctx")
        params["configuration"] = {"returnImmediately": True}
        task_id = (await call(client, "SendMessage", params))["task"]["id"]
        await fake.wait_sent("message_update")
        canceled = await call(client, "CancelTask", {"id": task_id})
        assert canceled["status"]["state"] == "TASK_STATE_CANCELED"
        assert not is_alive(fake.pid)

        fake.scenario = scenario([said("a", "job", "aborted")], "a")
        adapter.env_vars = fake.env
        for text in ("next", "later"):
            await call(client, "SendMessage", message(text, context_id="ctx"))
    assert len(fake.received("abort")) == 1
    assert [f["entryId"] for f in fake.received("navigate_tree")] == ["job"]
    assert texts(fake) == ["job", _REMOVED_NOTE + "next", "later"]


# ──── A turn that failed while omp goes on running ────

FAIL = [{"reply": {}}, {"frame": {"type": "agent_start"}}, {"result": {"status": "error"}}]
NO_ANSWER = {"id": "of no request"}  # the reply belongs to no command: omp seems to hang


def failing(entries, leaf, *messages, **replies):
    """An omp that fails "job" and ``messages``; its session then ends in ``entries``."""
    return {
        **scenario(entries, leaf, **replies),
        "open_session": {"resumed": False},
        "prompts": dict.fromkeys(("job", *messages), FAIL),
    }


async def fail(ask, text, scenario, context_id="ctx"):
    with pytest.raises(OmpTurnError):
        await ask(text, context_id, scenario)


def removed(fake):
    return [frame["entryId"] for frame in fake.received("navigate_tree")]


@pytest.mark.parametrize(
    "entries, leaf",
    [
        ([], "job"),
        ([said("e", "job", "error")], "e"),
        ([said("e", "job", "error", THOUGHT, {"type": "text", "text": " "})], "e"),
        ([said("e", "job", "error"), said("f", "e", "error"), entry("x", "f")], "x"),
        ([FILE, said("e", "f", "error")], "e"),
    ],
    ids=["no entry", "error", "error after a thought", "failed again in a retry", "names a file"],
)
async def test_a_request_that_failed_before_it_started_is_taken_out(tmp_path, entries, leaf):
    fake, adapter, ask = server(tmp_path)
    play = failing(entries, leaf)
    async with adapter:
        await fail(ask, "job", play)
        assert removed(fake) == ["job"]  # not only when the next message comes
        for text in ("next", "later"):
            await ask(text, "ctx", play)
    assert removed(fake) == ["job"]
    assert texts(fake) == ["job", _REMOVED_NOTE + "next", "later"]
    assert len(fake.pids) == 1  # omp is not restarted for it


@pytest.mark.parametrize(
    "entries, leaf",
    [
        ([said("e", "job", "error", TEXT)], "e"),
        ([said("e", "job", "error", TEXT), said("f", "e", "error")], "f"),
        ([said("c", "job", "toolUse", CALL), RESULT, said("e", "r", "error")], "e"),
        ([said("a", "job", "stop")], "a"),
        ([said("a", "job", "stop", TEXT)], "a"),
    ],
    ids=[
        "partial text",
        "partial text, then a retry failed",
        "a tool ran",
        "empty answer",
        "answered, then a background run failed",
    ],
)
async def test_a_failed_request_that_was_worked_on_stays(tmp_path, entries, leaf):
    fake, adapter, ask = server(tmp_path)
    play = failing(entries, leaf)
    async with adapter:
        await fail(ask, "job", play)
        for text in ("next", "later"):
            await ask(text, "ctx", play)
    assert removed(fake) == []
    assert texts(fake) == ["job", _FAILED_NOTE + "next", "later"]
    assert len(fake.pids) == 1


def test_the_note_says_which_request_was_taken_out():
    """Else "retry my last request" runs an earlier, finished job again (seen with a real omp)."""
    assert "the latest request in this conversation" in _REMOVED_NOTE
    assert "it means that request and not one that is still shown" in _REMOVED_NOTE


async def test_each_of_two_failed_requests_is_taken_out(tmp_path):
    """The second is saved where the first was: behind the last answer."""
    fake, adapter, ask = server(tmp_path)
    ids = [{"entryId": i, "text": i} for i in ("old", "job", "again")]
    first, second = said("e", "job", "error"), said("f", "again", "error")
    again = entry("again", "b", role="user", content=[TEXT])
    replies = {
        "get_branch_messages": [{"data": {"messages": ids[:2]}}, {"data": {"messages": ids}}],
        "get_entries": [
            tail([first], "e"),
            ANSWERED,
            tail([second], "f"),
            tail([first, again, second], "b"),
        ],
    }
    play = failing([], "job", _REMOVED_NOTE + "again", **replies)
    async with adapter:
        await fail(ask, "job", play)
        await fail(ask, "again", play)
        for text in ("next", "later"):
            await ask(text, "ctx", play)
    assert removed(fake) == ["job", "again"]
    assert texts(fake) == ["job", _REMOVED_NOTE + "again", _REMOVED_NOTE + "next", "later"]


async def test_an_earlier_request_that_was_partly_answered_stays(tmp_path):
    fake, adapter, ask = server(tmp_path)
    partly = said("e", "job", "error", TEXT)
    again = entry("again", "e", role="user", content=[TEXT])
    failed = said("f", "again", "error")
    ids = [{"entryId": i, "text": i} for i in ("old", "job", "again")]
    replies = {
        "get_branch_messages": [{"data": {"messages": ids[:2]}}, {"data": {"messages": ids}}],
        "get_entries": [
            tail([partly], "e"),
            tail([failed], "f"),
            tail([partly, again, failed], "e"),
        ],
    }
    play = failing([], "job", _FAILED_NOTE + "again", **replies)
    async with adapter:
        await fail(ask, "job", play)
        await fail(ask, "again", play)
        await ask("next", "ctx", play)
    assert removed(fake) == ["again"]
    assert texts(fake)[1:] == [_FAILED_NOTE + "again", _REMOVED_NOTE + "next"]


async def test_two_failed_messages_at_the_start_are_taken_out(tmp_path):
    """After the first the conversation is empty: its end is no entry."""
    fake, adapter, ask = server(tmp_path)
    ids = [{"entryId": i, "text": i} for i in ("job", "again")]
    first, second = said("e", "job", "error"), said("f", "again", "error")
    again = entry("again", None, role="user", content=[TEXT])
    replies = {
        "get_branch_messages": [{"data": {"messages": ids[:1]}}, {"data": {"messages": ids}}],
        "get_entries": [
            tail([first], "e"),
            tail([second], "f"),
            tail([first, again, second], None),
        ],
    }
    play = failing([], "job", _REMOVED_NOTE + "again", **replies)
    async with adapter:
        await fail(ask, "job", play)
        await fail(ask, "again", play)
        await ask("next", "ctx", play)
    assert removed(fake) == ["job", "again"]
    assert texts(fake)[1:] == [_REMOVED_NOTE + "again", _REMOVED_NOTE + "next"]


async def test_a_failed_slash_command_is_taken_out_too(tmp_path):
    fake, adapter, ask = server(tmp_path)
    play = failing([said("e", "job", "error")], "e", "/skill:x")
    async with adapter:
        await fail(ask, "/skill:x", play)
        for text in ("/compact", "next"):
            await ask(text, "ctx", play)
    assert texts(fake) == ["/skill:x", "/compact", _REMOVED_NOTE + "next"]


@pytest.mark.parametrize(
    "replies",
    [
        {"get_branch_messages": {"success": False, "error": "unknown command"}},
        {"get_entries": tail(["x"], "x")},
        {"navigate_tree": {"success": False, "error": "busy"}},
        {"navigate_tree": {"data": {"cancelled": True}}},
    ],
    ids=["an older omp", "damaged reply", "busy", "an extension refused"],
)
async def test_the_failed_note_when_omp_cannot_take_it_out(tmp_path, replies):
    fake, adapter, ask = server(tmp_path)
    play = failing([], "job", **replies)
    async with adapter:
        await fail(ask, "job", play)
        for text in ("next", "later"):
            await ask(text, "ctx", play)
    assert texts(fake) == ["job", _FAILED_NOTE + "next", "later"]
    assert len(fake.pids) == 1


@pytest.mark.parametrize("dies", [False, True], ids=["no answer", "omp dies"])
@pytest.mark.parametrize("kept", [False, True], ids=["taken out later", "never taken out"])
async def test_an_omp_lost_in_the_removal_is_started_again(tmp_path, monkeypatch, dies, kept):
    """It may still be moving the session: no prompt goes to it."""
    monkeypatch.setattr(omp, "_REMOVAL_TIMEOUT", 30 if dies else 2)
    fake, adapter, ask = server(tmp_path)
    async with adapter:
        play = failing([], "job", navigate_tree=NO_ANSWER)
        failed = asyncio.create_task(fail(ask, "job", play))  # the client gets omp's failure
        await fake.wait_received("navigate_tree")
        if dies:
            os.kill(fake.pid, signal.SIGKILL)
        await failed
        assert not is_alive(fake.pid)
        refused = {"navigate_tree": {"success": False, "error": "busy"}} if kept else {}
        await ask("next", "ctx", scenario([], "job", **refused))
    assert texts(fake) == ["job", (_FAILED_NOTE if kept else _REMOVED_NOTE) + "next"]
    assert len(fake.pids) == 2


async def test_a_cancel_during_the_removal_leaves_a_working_conversation(tmp_path):
    fake, adapter, ask = server(tmp_path)
    fake.scenario = failing([], "job", navigate_tree=NO_ANSWER)
    adapter.env_vars = fake.env
    transport = httpx.ASGITransport(app=to_a2a(adapter))
    async with adapter, httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        params = message("job", context_id="ctx")
        params["configuration"] = {"returnImmediately": True}
        task_id = (await call(client, "SendMessage", params))["task"]["id"]
        await fake.wait_received("navigate_tree")
        canceled = await call(client, "CancelTask", {"id": task_id})
        assert canceled["status"]["state"] == "TASK_STATE_CANCELED"
        assert await wait_dead(fake.pid)  # the SDK interrupts the run just after cancel()
        fake.scenario = scenario([], "job")
        adapter.env_vars = fake.env
        for text in ("next", "later"):
            await call(client, "SendMessage", message(text, context_id="ctx"))
    assert texts(fake) == ["job", _REMOVED_NOTE + "next", "later"]


async def test_a_close_during_the_removal_ends_it(tmp_path):
    fake, adapter, ask = server(tmp_path)
    play = failing([], "job", navigate_tree=NO_ANSWER)
    failed = asyncio.create_task(fail(ask, "job", play))
    await fake.wait_received("navigate_tree")
    async with asyncio.timeout(3):  # less than the removal may take
        await adapter.close()
        await failed
    assert not is_alive(fake.pid)


async def test_the_next_message_waits_for_the_removal(tmp_path):
    fake, adapter, ask = server(tmp_path)
    play = failing([], "job")
    async with adapter:
        await asyncio.gather(fail(ask, "job", play), ask("next", "ctx", play))
    order = [frame["type"] for frame in fake.received()]
    assert order[-1] == "prompt" and order[-3:-1] == ["navigate_tree", "get_entries"]
    assert texts(fake) == ["job", _REMOVED_NOTE + "next"]


@pytest.mark.parametrize("restart", [False, True], ids=["idle close", "server restart"])
async def test_a_failed_request_does_not_come_back_with_a_new_omp(tmp_path, restart):
    """omp was killed before it saved the removal: its file still ends in the request."""
    fake, adapter, ask = server(tmp_path)
    entries = [said("e", "job", "error")], "e"
    async with adapter:
        await fail(ask, "job", failing(*entries))
        if not restart:
            adapter._start_closing(only_conversation(adapter))
            await asyncio.wait(adapter._closers)
            await ask("next", "ctx", scenario(*entries))
    if restart:
        fake, adapter, ask = server(tmp_path)
        async with adapter:
            await ask("next", "ctx", scenario(*entries))
    assert removed(fake) == ["job", "job"]
    assert texts(fake) == ["job", _REMOVED_NOTE + "next"]
    assert len(fake.pids) == 2
