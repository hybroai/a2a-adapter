"""Pi and omp serve every A2A conversation from an agent process and session of its own."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from a2a.types import Message, Part

from a2a_adapter import OmpAdapter, PiAdapter, _image_input, to_a2a
from a2a_adapter.base_adapter import _STOPPED_NOTE, AgentMessages
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations import omp, pi
from a2a_adapter.integrations._rpc_pool import RpcPoolAdapter, digest_name
from tests.e2e.harness import artifact_text, call, message
from tests.omp_fake import FakeOmp
from tests.process_helpers import wait_dead

TIMEOUT = 5  # for anything a test waits for: a broken pool must fail, not hang
SETTLED = {"frame": {"type": "agent_settled"}}


class FakeRpc:
    """One agent process. Like the real ones it closes once, and a close ends its turn."""

    def __init__(self, world: "World", name: str) -> None:
        self.world, self.name = world, name
        self.alive = self.ready = self.killed = False
        self.removed_request = self.run_started = False
        self.ended = asyncio.Event()  # it was told to stop
        self.closing: asyncio.Task | None = None
        world.processes.append(self)

    @property
    def is_running(self) -> bool:
        return self.ready and not self.ended.is_set()

    async def start(self) -> None:
        if any(p.alive and p.name == self.name for p in self.world.processes):
            self.world.clashes.append(self.name)
        self.alive = True
        try:
            if self.world.start_gate is not None:
                await self.wait(self.world.start_gate)
            if self.ended.is_set():
                raise self.world.error("RpcError", "stopped while starting")
        except BaseException:
            await self.close()
            raise
        self.ready = True

    async def wait(self, gate: asyncio.Event) -> None:
        """Until *gate* opens or this process is told to stop."""
        waits = [asyncio.create_task(e.wait()) for e in (gate, self.ended)]
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for wait in waits:
                wait.cancel()

    async def close(self) -> None:
        if self.closing is None:
            self.ended.set()
            self.closing = asyncio.create_task(self._end())
        await asyncio.shield(self.closing)

    async def _end(self) -> None:
        if self.world.close_gate is not None:
            await self.world.close_gate.wait()
        self.alive = False
        if self.world.close_error is not None:
            raise self.world.close_error

    abort = close

    def kill_now(self) -> None:
        self.killed = True
        self.ended.set()

    async def request(self, *args, **kwargs):
        return {"data": {"model": {"input": ["text", "image"]}}}

    async def prompt(self, message: str, **kwargs):
        """Yield the text, then "end"; the first word picks what happens in between."""
        assert self.is_running, "prompted a process that does not run"
        self.world.sent.append((self.name, message))
        text = message.removeprefix(_STOPPED_NOTE)
        try:
            yield text
            if text.startswith("hold"):
                await self.wait(self.world.release)
            if self.ended.is_set():
                raise self.world.error("ProcessLostError", "stopped", accepted=True)
            if text.startswith("timeout"):
                self.ended.set()
                raise self.world.error("TurnTimeoutError", "timed out")
            if text.startswith("crash"):
                self.ended.set()
                raise self.world.error("ProcessLostError", "exited", accepted=True)
        except (asyncio.CancelledError, GeneratorExit):
            await self.close()
            raise
        yield AgentMessages("", "answer") if text == "two messages" else "end"


class Turn:
    """One message being answered in the background."""

    def __init__(self, adapter, text: str, context_id: str | None, image: bool = False) -> None:
        self.chunks: list[str] = []
        parts = [Part(text=text)] + [Part(raw=b"x", media_type="image/png")] * image
        self.context = SimpleNamespace(
            task_id=f"task-{id(self)}", message=Message(parts=parts), context_id=context_id
        )

        async def run() -> list[str]:
            async for chunk in adapter.stream(text, context_id, context=self.context):
                self.chunks.append(chunk)
            return self.chunks

        self.task = asyncio.create_task(run())

    async def result(self) -> list[str]:
        await asyncio.wait({self.task}, timeout=TIMEOUT)
        assert self.task.done(), "the turn hangs"
        return self.task.result()

    def __await__(self):
        return self.result().__await__()


class World:
    """The fake processes of a test, and what they were sent."""

    def __init__(self, cls, module, tmp_path) -> None:
        self.cls, self.module, self.tmp_path = cls, module, tmp_path
        self.processes: list[FakeRpc] = []
        self.sent: list[tuple[str, str]] = []
        self.clashes: list[str] = []  # sessions that got a second process
        self.release = asyncio.Event()  # lets the "hold" turns finish
        self.start_gate: asyncio.Event | None = None
        self.close_gate: asyncio.Event | None = None
        self.close_error: Exception | None = None
        self.adapters: list = []

    def error(self, name: str, *args, **kwargs) -> Exception:
        prefix = "Omp" if self.module is omp else "Pi"
        return getattr(self.module, prefix + name)(*args, **kwargs)

    def adapter(self, **options):
        adapter = self.cls(
            str(self.tmp_path),
            session_dir=str(self.tmp_path / "sessions"),
            cli_args=["--no-extensions"],
            image_input=True,
            **options,
        )
        adapter._create_rpc = lambda name="": FakeRpc(self, name)
        self.adapters.append(adapter)
        return adapter

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.processes]

    @property
    def texts(self) -> list[str]:
        return [text for _, text in self.sent]

    async def running(self, adapter, *texts: str) -> list[Turn]:
        """Start one turn per text ("hold A" in conversation A), each up to its first chunk."""
        turns = [Turn(adapter, text, text.split()[-1]) for text in texts]
        await until(lambda: all(turn.chunks or turn.task.done() for turn in turns))
        for turn in turns:
            if turn.task.done():
                await turn
        return turns


async def ask(adapter, text: str, context_id: str | None = None) -> str:
    return "".join(await Turn(adapter, text, context_id))


async def until(condition) -> None:
    async with asyncio.timeout(TIMEOUT):
        while not condition():
            await asyncio.sleep(0.001)


async def settle() -> None:
    """Long enough for whatever can still happen without a new event to have happened."""
    for _ in range(50):
        await asyncio.sleep(0)


@pytest.fixture(params=[(OmpAdapter, omp), (PiAdapter, pi)], ids=["omp", "pi"])
async def world(request, tmp_path, monkeypatch):
    world = World(*request.param, tmp_path)
    monkeypatch.setattr(
        _image_input,
        "extract_image_input",
        lambda *_, **__: _image_input.ImageInput((_image_input.InlineImage(b"x", "image/png"),)),
    )
    yield world
    for gate in (world.start_gate, world.close_gate):
        if gate is not None:
            gate.set()
    world.close_error = None
    for adapter in world.adapters:
        async with asyncio.timeout(TIMEOUT):
            await adapter.close()
        assert not (adapter._idle or adapter._tasks or adapter._closers)
    assert world.clashes == [], "two processes at once on one session"
    assert [p.name for p in world.processes if p.alive] == []


@pytest.fixture
def limit(world, monkeypatch):
    """Lower the limits of the class before the adapter is made."""

    def set_limits(**limits) -> None:
        for name, value in limits.items():
            monkeypatch.setattr(world.cls, name, value, raising=False)

    return set_limits


# ──── Which session a message gets ────


async def test_every_context_has_its_own_process_and_session(world):
    adapter = world.adapter()
    for text, context_id in (("one", "A"), ("two", "B"), ("three", "A")):
        assert await ask(adapter, text, context_id) == text + "end"
    a, b = digest_name("A"), digest_name("B")
    assert world.names == [a, b]
    assert world.sent == [(a, "one"), (b, "two"), (a, "three")]


async def test_a_context_keeps_its_session_after_a_server_restart(world):
    for text in ("before", "after"):
        adapter = world.adapter()
        await ask(adapter, text, "A")
        await adapter.close()
    assert world.names == [digest_name("A")] * 2


async def test_calls_without_a_context_share_nothing(world):
    adapter = world.adapter()
    await ask(adapter, "one")
    await ask(adapter, "two")
    assert len(set(world.names)) == 2


def test_digest_name():
    assert digest_name("A") == "a2a-559aead08264d5795d3909718cdd05ab"
    long = "x" * 5000
    names = [digest_name(c) for c in ("A", "a", long + "1", long + "2", None, None, "")]
    assert len(set(names)) == len(names)


def test_the_name_picks_pis_session_id_and_omps_folder(tmp_path):
    sessions = str(tmp_path / "sessions")
    rpc = PiAdapter(str(tmp_path), session_dir=sessions)._create_rpc("a2a-1")
    assert (rpc.session_id, rpc.session_dir) == ("a2a-1", sessions)
    adapter = OmpAdapter(str(tmp_path), session_dir=sessions)
    assert adapter._create_rpc("a2a-1").session_dir == os.path.join(sessions, "a2a-1")
    assert adapter._create_rpc("").session_dir == sessions


async def test_contexts_share_one_session_when_not_enforced(world):
    adapter = world.adapter(enforce_single_context=False)
    for context_id in ("A", "B", None):
        await ask(adapter, "hi", context_id)
    assert world.names == ["a2a-pi-agent" if world.cls is PiAdapter else ""]


@pytest.mark.parametrize("world", [(PiAdapter, pi)], ids=["pi"], indirect=True)
async def test_a_fixed_pi_session_refuses_a_second_context(world, caplog):
    adapter = world.adapter(session_id="mine")
    await ask(adapter, "first", "ctx-1")
    with pytest.raises(UserFacingError, match="one conversation at a time") as invoked:
        await ask(adapter, "second", "ctx-2")
    with pytest.raises(UserFacingError) as streamed:
        async for _ in adapter.stream("third", "ctx-2"):
            pass
    assert str(invoked.value) == str(streamed.value)
    assert "ctx-" not in str(invoked.value)
    assert "'ctx-1'" in caplog.text and "'ctx-2'" in caplog.text
    await ask(adapter, "on", "ctx-1")
    assert world.names == ["mine"]
    assert world.texts == ["first", "on"]


# ──── Conversations at the same time ────


async def test_a_conversation_is_answered_while_another_one_works(world):
    adapter = world.adapter()
    (a,) = await world.running(adapter, "hold A")
    assert await ask(adapter, "quick", "B") == "quickend"
    assert not a.task.done()


async def test_parallel_streams_get_their_own_chunks(world):
    adapter = world.adapter()
    a, b = await world.running(adapter, "hold A", "hold B")
    world.release.set()
    assert await a == ["hold A", "end"]
    assert await b == ["hold B", "end"]


async def test_the_turns_of_one_conversation_stay_in_order(world):
    adapter = world.adapter()
    (first,) = await world.running(adapter, "hold A")
    queued = [Turn(adapter, text, "A") for text in ("two", "three")]
    await settle()
    assert world.texts == ["hold A"]
    world.release.set()
    await asyncio.gather(first, *queued)
    assert world.texts == ["hold A", "two", "three"]
    assert len(world.processes) == 1


# ──── At most _MAX_RUNNING turns at once ────


async def expect_two_places(world, adapter) -> None:
    """Exactly two turns run at once: no place was lost, and none was added."""
    world.release.clear()
    turns = await world.running(adapter, "hold P", "hold Q")
    waiting = Turn(adapter, "R", "R")
    await settle()
    assert not waiting.chunks
    world.release.set()
    await asyncio.gather(*turns, waiting)


async def test_a_turn_over_the_limit_waits_without_a_process(world, limit):
    limit(_MAX_RUNNING=2)
    adapter = world.adapter()
    running = await world.running(adapter, "hold A", "hold B")
    third = Turn(adapter, "three", "C")
    await settle()
    assert world.names == [digest_name("A"), digest_name("B")]
    world.release.set()
    assert await third == ["three", "end"]
    await asyncio.gather(*running)
    await expect_two_places(world, adapter)


def test_the_documented_limits():
    assert (RpcPoolAdapter._MAX_RUNNING, RpcPoolAdapter._MAX_IDLE) == (8, 4)
    assert RpcPoolAdapter._IDLE_SECONDS == 600


@pytest.mark.parametrize("image", [False, True], ids=["text", "image"])
async def test_queued_messages_of_one_conversation_take_one_place(world, limit, image):
    limit(_MAX_RUNNING=2)
    adapter = world.adapter()
    (first,) = await world.running(adapter, "hold A")
    queued = [Turn(adapter, "more", "A", image=image) for _ in range(2)]
    await settle()
    assert await ask(adapter, "quick", "B") == "quickend"
    world.release.set()
    await asyncio.gather(first, *queued)


@pytest.mark.parametrize("how", ["task", "adapter"])
async def test_a_message_cancelled_while_it_waits_never_reaches_the_agent(world, limit, how):
    limit(_MAX_RUNNING=2)
    adapter = world.adapter()
    running = await world.running(adapter, "hold A", "hold B")
    waiting = Turn(adapter, "never", "C")
    await settle()
    if how == "task":
        waiting.task.cancel()
    else:
        await adapter.cancel(context=waiting.context)
    world.release.set()
    with pytest.raises(asyncio.CancelledError if how == "task" else CancelledByAdapterError):
        await waiting
    await asyncio.gather(*running)
    assert "never" not in world.texts
    await expect_two_places(world, adapter)


@pytest.mark.parametrize("how", ["deadline", "cancel"])
async def test_an_image_that_waits_for_a_place_can_be_stopped(world, limit, how):
    limit(_MAX_RUNNING=2)
    adapter = world.adapter()
    running = await world.running(adapter, "hold A", "hold B")
    if how == "deadline":
        adapter.timeout = 0.05
    waiting = Turn(adapter, "never", "C", image=True)
    await settle()
    if how == "cancel":
        await adapter.cancel(context=waiting.context)
    with pytest.raises(AgentTimeoutError if how == "deadline" else CancelledByAdapterError):
        await waiting
    assert not any(turn.task.done() for turn in running)
    world.release.set()
    await asyncio.gather(*running)
    assert "never" not in world.texts
    adapter.timeout = 5
    assert await Turn(adapter, "look", "C", image=True) == ["look", "end"]
    await expect_two_places(world, adapter)


# ──── Idle processes ────


async def test_an_idle_process_is_closed_and_its_session_reopened(world, limit):
    limit(_IDLE_SECONDS=0.05)
    adapter = world.adapter()
    await ask(adapter, "one", "A")
    assert world.processes[0].alive
    await until(lambda: not world.processes[0].alive)
    await until(lambda: not (adapter._idle or adapter._tasks or adapter._closers))
    await ask(adapter, "two", "A")
    assert world.names == [digest_name("A")] * 2
    assert world.texts == ["one", "two"]  # an idle close is no stopped request


async def test_a_long_turn_does_not_count_as_idle(world, limit):
    limit(_IDLE_SECONDS=0.05)
    adapter = world.adapter()
    await ask(adapter, "one", "A")
    (turn,) = await world.running(adapter, "hold A")
    await asyncio.sleep(0.1)
    world.release.set()
    assert await turn == ["hold A", "end"]
    assert len(world.processes) == 1


async def test_only_the_last_used_processes_stay_open(world, limit):
    limit(_MAX_IDLE=2)
    adapter = world.adapter()
    for context_id in ("A", "B", "A", "C"):
        await ask(adapter, "hi", context_id)
    await until(lambda: not adapter._closers)
    alive = [p.name for p in world.processes if p.alive]
    assert alive == [digest_name("A"), digest_name("C")]


async def test_a_crashed_process_does_not_count_as_idle(world, limit):
    limit(_MAX_IDLE=1)
    adapter = world.adapter()
    await ask(adapter, "one", "A")
    with pytest.raises(RuntimeError):
        await ask(adapter, "crash", "B")
    await settle()
    assert world.processes[0].alive


async def closing_idle(world, adapter) -> None:
    """Conversation A's idle close is under way and waits for world.close_gate."""
    await ask(adapter, "one", "A")
    world.close_gate = asyncio.Event()
    adapter._start_closing(adapter._conversations[digest_name("A")])
    await until(lambda: world.processes[0].closing is not None)


async def test_a_message_waits_for_an_idle_close(world):
    adapter = world.adapter()
    await closing_idle(world, adapter)
    turn = Turn(adapter, "two", "A")
    await settle()
    assert len(world.processes) == 1
    world.close_gate.set()
    assert await turn == ["two", "end"]
    assert world.names == [digest_name("A")] * 2


async def test_a_message_that_comes_as_the_idle_close_starts_gets_a_new_process(world):
    """The process still looks usable for a moment, but it is about to be closed."""
    adapter = world.adapter()
    await ask(adapter, "one", "A")
    adapter._start_closing(adapter._conversations[digest_name("A")])
    turn = Turn(adapter, "hold A", "A")
    await until(lambda: turn.chunks or turn.task.done())
    await settle()
    world.release.set()
    assert await turn == ["hold A", "end"]
    assert world.names == [digest_name("A")] * 2


async def test_a_message_cancelled_during_an_idle_close_leaves_nothing_behind(world):
    adapter = world.adapter()
    await closing_idle(world, adapter)
    turn = Turn(adapter, "never", "A")
    await settle()
    turn.task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    world.close_gate.set()
    await until(lambda: not adapter._closers)
    assert not adapter._idle
    assert world.texts == ["one"]


async def test_a_message_that_comes_just_before_the_idle_close_keeps_its_process(world):
    adapter = world.adapter()
    await ask(adapter, "one", "A")
    turn = Turn(adapter, "hold A", "A")  # runs before the close, which is started next
    adapter._start_closing(adapter._conversations[digest_name("A")])
    await until(lambda: turn.chunks and not adapter._closers)
    world.release.set()
    assert await turn == ["hold A", "end"]
    assert len(world.processes) == 1


async def test_a_failed_idle_close_is_logged_and_the_next_message_works(world, caplog):
    adapter = world.adapter()
    await ask(adapter, "one", "A")
    world.close_error = OSError("close failed")
    adapter._start_closing(adapter._conversations[digest_name("A")])
    await until(lambda: not adapter._closers)
    assert "Closing an idle agent process failed" in caplog.text
    world.close_error = None
    assert await ask(adapter, "two", "A") == "twoend"


# ──── A stop stays in its conversation ────


@pytest.mark.parametrize("ending", ["cancel", "timeout", "crash"])
async def test_a_stopped_turn_leaves_the_others_and_only_its_next_message_says_so(world, ending):
    adapter = world.adapter()
    (b,) = await world.running(adapter, "hold B")
    if ending == "cancel":
        (a,) = await world.running(adapter, "hold A")
        await adapter.cancel(context=a.context)
        with pytest.raises(CancelledByAdapterError):
            await a
    else:
        with pytest.raises(RuntimeError):
            await ask(adapter, ending, "A")
    assert not b.task.done()
    world.release.set()
    assert await b == ["hold B", "end"]
    for text, context_id in (("other", "B"), ("new", "C"), ("next", "A"), ("last", "A")):
        await ask(adapter, text, context_id)
    assert world.texts[-4:] == ["other", "new", _STOPPED_NOTE + "next", "last"]


async def test_the_note_survives_an_idle_close(world, limit):
    adapter = world.adapter()
    with pytest.raises(RuntimeError):
        await ask(adapter, "crash", "A")
    await ask(adapter, "/compact", "A")
    adapter._start_closing(adapter._conversations[digest_name("A")])
    await until(lambda: not adapter._closers)
    await ask(adapter, "next", "A")
    assert world.texts == ["crash", "/compact", _STOPPED_NOTE + "next"]


async def test_the_table_of_conversations_is_capped(world, limit):
    limit(_MAX_SESSIONS=2, _MAX_IDLE=1)
    adapter = world.adapter()
    burst = await world.running(adapter, "hold A", "hold B", "hold C", "hold D")
    assert len(adapter._conversations) == 4  # one with a message is never dropped
    world.release.set()
    await asyncio.gather(*burst)
    await until(lambda: not adapter._closers)
    await ask(adapter, "hi", "E")
    assert len(adapter._conversations) == 2


async def test_a_conversation_with_a_process_is_never_dropped(world, limit):
    """Its next message would start a second process on the same session."""
    limit(_MAX_SESSIONS=1)
    adapter = world.adapter()
    for context_id in ("A", "B", "A"):
        await ask(adapter, "hi", context_id)
    assert world.names == [digest_name("A"), digest_name("B")]


async def test_the_least_recently_used_conversation_is_dropped_first(world, limit):
    limit(_MAX_SESSIONS=2)
    adapter = world.adapter()
    for context_id in ("A", "B", "A", "C"):
        with pytest.raises(RuntimeError):
            await ask(adapter, "crash", context_id)
    assert list(adapter._conversations) == [digest_name("A"), digest_name("C")]


async def test_a_cancel_during_startup_sends_no_prompt(world):
    adapter = world.adapter()
    (b,) = await world.running(adapter, "hold B")
    world.start_gate = asyncio.Event()
    a = Turn(adapter, "never", "A")
    await until(lambda: len(world.processes) == 2)
    await adapter.cancel(context=a.context)
    world.start_gate.set()
    with pytest.raises(CancelledByAdapterError):
        await a
    assert world.texts == ["hold B"]
    assert not b.task.done()


class Served:
    """The adapter behind the real app, for cancels that come from the SDK."""

    def __init__(self, adapter) -> None:
        transport = httpx.ASGITransport(app=to_a2a(adapter))
        self.client = httpx.AsyncClient(transport=transport, base_url="http://testserver")

    async def send(self, text: str, context_id: str, image: bool = False) -> str:
        """Start a task and return its id."""
        parts = [{"text": text}] + [{"raw": "eA==", "mediaType": "image/png"}] * image
        params = message(parts, context_id=context_id)
        params["configuration"] = {"returnImmediately": True}
        return (await call(self.client, "SendMessage", params))["task"]["id"]

    async def task(self, task_id: str) -> dict:
        return await call(self.client, "GetTask", {"id": task_id})

    async def cancel(self, task_id: str) -> str:
        return (await call(self.client, "CancelTask", {"id": task_id}))["status"]["state"]

    async def finish(self, task_id: str) -> str:
        going = ("TASK_STATE_SUBMITTED", "TASK_STATE_WORKING")
        async with asyncio.timeout(TIMEOUT):
            while (task := await self.task(task_id))["status"]["state"] in going:
                await asyncio.sleep(0.01)
        assert task["status"]["state"] == "TASK_STATE_COMPLETED"
        return artifact_text(task)


@pytest.mark.parametrize("image", [False, True], ids=["text", "image"])
async def test_a_client_gets_only_the_agents_last_message(world, image):
    app = Served(world.adapter())
    async with app.client:
        task_id = await app.send("two messages", "A", image)
        assert await app.finish(task_id) == "answer"


@pytest.mark.parametrize("image", [False, True], ids=["text", "image"])
@pytest.mark.parametrize("waits_for", ["its conversation", "a place"])
@pytest.mark.parametrize("freed", ["during the cancel", "after the cancel"])
async def test_tasks_cancel_ends_a_waiting_message_for_good(world, limit, freed, waits_for, image):
    """The SDK interrupts the run only after adapter.cancel(): what the message waits
    for can become free in between."""
    limit(_MAX_RUNNING=2)
    adapter = world.adapter()
    app = Served(adapter)
    async with app.client:
        running = [await app.send("hold A", "A"), await app.send("hold B", "B")]
        await until(lambda: len(world.sent) == 2)
        waiting = await app.send("never", "A" if waits_for == "its conversation" else "C", image)
        await until(lambda: waiting in adapter._tasks)
        await settle()

        if freed == "during the cancel":
            cancel = adapter.cancel

            async def cancel_and_free(**kwargs) -> None:
                await cancel(**kwargs)
                world.release.set()
                await settle()

            adapter.cancel = cancel_and_free
        assert await app.cancel(waiting) == "TASK_STATE_CANCELED"
        world.release.set()
        assert [await app.finish(task) for task in running] == ["hold Aend", "hold Bend"]
        await settle()
        assert (await app.task(waiting))["status"]["state"] == "TASK_STATE_CANCELED"
    assert world.texts == ["hold A", "hold B"]
    assert not (adapter._tasks or adapter._cancelled_tasks)
    await expect_two_places(world, adapter)


async def test_tasks_cancel_of_a_running_message_leaves_the_other_conversations_alone(world):
    adapter = world.adapter()
    app = Served(adapter)
    async with app.client:
        a, b = await app.send("hold A", "A"), await app.send("hold B", "B")
        await until(lambda: len(world.sent) == 2)
        assert await app.cancel(a) == "TASK_STATE_CANCELED"
        assert [p.is_running for p in world.processes] == [False, True]
        next_in_a = await app.send("next", "A")
        assert await app.finish(next_in_a) == "nextend"
        assert world.texts[-1] == _STOPPED_NOTE + "next"
        assert (await app.task(b))["status"]["state"] == "TASK_STATE_WORKING"
        world.release.set()
        assert await app.finish(b) == "hold Bend"
    assert not (adapter._tasks or adapter._cancelled_tasks)


# ──── The end of the server ────


@pytest.mark.parametrize("how", ["close", "kill"])
async def test_the_end_reaches_every_process(world, how):
    adapter = world.adapter()
    await closing_idle(world, adapter)  # A
    await ask(adapter, "idle", "B")
    (running,) = await world.running(adapter, "hold C")
    world.start_gate = asyncio.Event()
    starting = Turn(adapter, "never", "D")
    await until(lambda: len(world.processes) == 4)

    if how == "kill":
        adapter.kill_children_now()
        assert [p.killed for p in world.processes] == [True] * 4
        world.close_gate.set()
    else:
        closing = asyncio.create_task(adapter.close())
        await until(lambda: world.processes[1].closing is not None)  # not one after the other
        world.start_gate.set()
        world.close_gate.set()
        await closing
        assert not any(p.alive for p in world.processes)
    for turn in (running, starting):
        with pytest.raises(RuntimeError):
            await turn
    with pytest.raises(RuntimeError, match="closed"):
        await ask(adapter, "late", "E")
    assert world.texts == ["one", "idle", "hold C"]
    assert len(world.processes) == 4


async def test_close_waits_for_every_process_and_then_reports_a_failure(world):
    adapter = world.adapter()
    await ask(adapter, "one", "A")
    await ask(adapter, "two", "B")
    failing, slow = world.processes
    failing.close = AsyncMock(side_effect=OSError("close failed"))
    failing.alive = False
    world.close_gate = asyncio.Event()
    closing = asyncio.create_task(adapter.close())
    await settle()
    assert not closing.done()
    world.close_gate.set()
    await asyncio.wait({closing}, timeout=TIMEOUT)
    assert not slow.alive
    with pytest.raises(OSError, match="close failed"):
        closing.result()


@pytest.mark.parametrize("waits_for", ["place", "conversation", "idle close"])
async def test_ctrl_c_starts_no_waiting_message(world, limit, waits_for):
    """The server drains after the kill: a freed place must not start a paid turn."""
    limit(_MAX_RUNNING=1)
    adapter = world.adapter()
    running = []
    if waits_for == "idle close":
        await closing_idle(world, adapter)
    else:
        running = await world.running(adapter, "hold A")
    waiting = Turn(adapter, "never", "B" if waits_for == "place" else "A")
    await settle()
    adapter.kill_children_now()
    if world.close_gate is not None:
        world.close_gate.set()
    for turn in (*running, waiting):
        with pytest.raises(RuntimeError):
            await turn
    assert "never" not in world.texts
    assert len(world.processes) == 1


@pytest.mark.skipif(os.name != "posix", reason="the fake Pi needs POSIX")
async def test_ctrl_c_while_pi_is_spawned_sends_no_prompt(tmp_path, monkeypatch):
    """Pi's kill_now() finds no process yet; the adapter must still not use it."""
    fake = FakeOmp(tmp_path, {"startup": {"no_ready": True}, "prompts": {"*": [SETTLED]}})
    entered, release = asyncio.Event(), asyncio.Event()
    real_spawn = pi.create_subprocess_exec

    async def slow_spawn(*args, **kwargs):
        entered.set()
        await release.wait()
        return await real_spawn(*args, **kwargs)

    monkeypatch.setattr(pi, "create_subprocess_exec", slow_spawn)
    adapter = PiAdapter(
        str(tmp_path),
        pi_command=fake.command,
        session_dir=str(tmp_path / "sessions"),
        env_vars=fake.env,
        cancel_grace_timeout=2,
    )
    try:
        turn = Turn(adapter, "never", "A")
        async with asyncio.timeout(10):
            await entered.wait()
            adapter.kill_children_now()
            release.set()
            with pytest.raises(RuntimeError, match="closed"):
                await turn
        assert fake.received("get_state") and not fake.received("prompt")
        assert await wait_dead(fake.pid)
    finally:
        await adapter.close()
        fake.kill_all()
