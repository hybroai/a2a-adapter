"""Tests for the single-process, single-session omp adapter."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator
from unittest.mock import MagicMock

import httpx
import pytest

import a2a_adapter.integrations.omp as omp_module
from a2a_adapter.base_adapter import _STOPPED_NOTE, default_state_dir
from a2a_adapter.exceptions import CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations.omp import (
    OmpAdapter,
    OmpProcessLostError,
    OmpRpcProcess,
    OmpStartupError,
    OmpTurnAbortedError,
)
from a2a_adapter.loader import load_adapter
from a2a_adapter.server import to_a2a
from tests.omp_fake import FakeOmp, is_received, is_sent
from tests.process_helpers import is_alive, wait_dead

posix_only = pytest.mark.skipif(os.name != "posix", reason="the fake omp needs POSIX")

WAIT_ABORT = [{"reply": {}}, {"delta": "a"}, {"until_abort": True}]


def _context(task_id: str) -> MagicMock:
    context = MagicMock()
    context.task_id = task_id
    return context


# ──── A fake rpc for the adapter's own bookkeeping ────


class FakeOmpRpcProcess:
    def __init__(self, chunks: list[str] | None = None) -> None:
        self.chunks = chunks or ["hello", " world"]
        self.start_calls = 0
        self.prompt_calls: list[str] = []
        self.abort_calls = 0
        self.close_calls = 0
        self.running = False
        self.prompt_started = asyncio.Event()
        self.release_prompt = asyncio.Event()
        self.block_prompt = False
        self.aborted = False

    @property
    def is_running(self) -> bool:
        return self.running

    async def start(self) -> None:
        self.start_calls += 1
        self.running = True

    async def prompt(self, message: str) -> AsyncIterator[str]:
        self.prompt_calls.append(message)
        self.prompt_started.set()
        if self.block_prompt:
            await self.release_prompt.wait()
        if self.aborted:
            raise OmpTurnAbortedError("turn aborted")
        for chunk in self.chunks:
            yield chunk

    async def abort(self) -> None:
        self.abort_calls += 1
        self.aborted = True
        self.release_prompt.set()

    async def close(self) -> None:
        self.close_calls += 1
        self.running = False


@pytest.fixture
def fake_rpc() -> FakeOmpRpcProcess:
    return FakeOmpRpcProcess()


@pytest.fixture
def adapter(tmp_path, fake_rpc) -> OmpAdapter:
    return OmpAdapter(working_dir=str(tmp_path), _rpc_factory=lambda: fake_rpc)


class TestOmpAdapter:
    def test_default_session_dir_is_per_user_and_per_project(self, tmp_path):
        a = OmpAdapter(working_dir=str(tmp_path / "a"))
        b = OmpAdapter(working_dir=str(tmp_path / "b"))
        assert a.session_dir == os.path.join(
            default_state_dir("omp", str(tmp_path / "a")), "sessions"
        )
        assert a.session_dir != b.session_dir

    def test_explicit_session_dir_wins(self, tmp_path):
        a = OmpAdapter(working_dir=str(tmp_path), session_dir=str(tmp_path / "s"))
        assert a.session_dir == str(tmp_path / "s")

    def test_defaults(self, tmp_path):
        a = OmpAdapter(working_dir=str(tmp_path))
        assert a.omp_command == ["omp"]
        assert a.timeout == 600
        assert a.startup_timeout == 30
        assert a.cancel_grace_timeout == 10
        assert a.approval_mode is None
        assert a.enforce_single_context is True

    @pytest.mark.parametrize("field", ["omp_command", "cli_args"])
    def test_string_commands_are_rejected(self, tmp_path, field):
        with pytest.raises(TypeError):
            OmpAdapter(working_dir=str(tmp_path), **{field: "omp --x"})

    async def test_lazy_starts_once_and_reuses_process(self, adapter, fake_rpc):
        first = await adapter.invoke("first", context_id="ctx-1", context=_context("task-1"))
        second = await adapter.invoke("second", context_id="ctx-1", context=_context("task-2"))
        assert first == second == "hello world"
        assert fake_rpc.start_calls == 1
        assert fake_rpc.prompt_calls == ["first", "second"]

    async def test_stream_yields_rpc_text_chunks(self, adapter):
        chunks = [c async for c in adapter.stream("s", context_id="ctx-1", context=_context("t1"))]
        assert chunks == ["hello", " world"]

    async def test_rejects_a_different_a2a_context(self, adapter, fake_rpc, caplog):
        await adapter.invoke("first", context_id="ctx-1", context=_context("task-1"))

        with pytest.raises(UserFacingError, match="one conversation at a time") as invoked:
            await adapter.invoke("second", context_id="ctx-2", context=_context("task-2"))
        with pytest.raises(UserFacingError) as streamed:
            async for _ in adapter.stream("third", context_id="ctx-2", context=_context("task-3")):
                pass

        assert str(invoked.value) == str(streamed.value)
        assert "ctx-" not in str(invoked.value)
        assert "'ctx-1'" in caplog.text and "'ctx-2'" in caplog.text
        assert await adapter.invoke("on", context_id="ctx-1", context=_context("task-4"))
        assert fake_rpc.prompt_calls == ["first", "on"]

    async def test_any_context_when_not_enforced(self, tmp_path, fake_rpc):
        adapter = OmpAdapter(
            working_dir=str(tmp_path), enforce_single_context=False, _rpc_factory=lambda: fake_rpc
        )
        await adapter.invoke("a", context_id="ctx-1", context=_context("t1"))
        assert await adapter.invoke("b", context_id="ctx-2", context=_context("t2"))

    async def test_turns_are_serialized(self, adapter, fake_rpc):
        fake_rpc.block_prompt = True
        first = asyncio.create_task(adapter.invoke("first", context_id="c", context=_context("1")))
        await fake_rpc.prompt_started.wait()
        second = asyncio.create_task(
            adapter.invoke("second", context_id="c", context=_context("2"))
        )
        await asyncio.sleep(0)
        assert fake_rpc.prompt_calls == ["first"]
        fake_rpc.release_prompt.set()
        await first
        await second
        assert fake_rpc.prompt_calls == ["first", "second"]

    async def test_cancel_aborts_the_active_turn(self, adapter, fake_rpc):
        fake_rpc.block_prompt = True
        running = asyncio.create_task(adapter.invoke("w", context_id="c", context=_context("t1")))
        await fake_rpc.prompt_started.wait()
        await adapter.cancel(context=_context("t1"))
        with pytest.raises(CancelledByAdapterError):
            await running
        assert fake_rpc.abort_calls == 1

    async def test_a_cancelled_queued_turn_never_reaches_omp(self, adapter, fake_rpc):
        fake_rpc.block_prompt = True
        first = asyncio.create_task(adapter.invoke("first", context_id="c", context=_context("1")))
        await fake_rpc.prompt_started.wait()
        second = asyncio.create_task(
            adapter.invoke("second", context_id="c", context=_context("2"))
        )
        await adapter.cancel(context=_context("2"))
        fake_rpc.release_prompt.set()
        await first
        with pytest.raises(CancelledByAdapterError):
            await second
        assert fake_rpc.prompt_calls == ["first"]

    async def test_an_abort_nobody_asked_for_is_not_a_cancel(self, adapter, fake_rpc):
        fake_rpc.aborted = True
        with pytest.raises(OmpTurnAbortedError):
            await adapter.invoke("w", context_id="c", context=_context("t1"))

    async def test_close_closes_the_process_and_is_idempotent(self, adapter, fake_rpc):
        await adapter.invoke("first", context_id="c", context=_context("t1"))
        await adapter.close()
        await adapter.close()
        assert fake_rpc.close_calls == 1
        with pytest.raises(RuntimeError, match="closed"):
            await adapter.invoke("again", context_id="c", context=_context("t2"))

    async def test_release_task_forgets_a_queued_cancel(self, adapter):
        await adapter.cancel(context=_context("t1"))
        assert "t1" in adapter._cancelled_tasks
        adapter._release_task("t1")
        assert adapter._cancelled_tasks == set()

    def test_metadata_declares_streaming(self, adapter):
        metadata = adapter.get_metadata()
        assert metadata.name == "omp"
        assert metadata.streaming is True


class _LostRpc(FakeOmpRpcProcess):
    def __init__(self, raise_lost: bool) -> None:
        super().__init__()
        self.raise_lost = raise_lost
        self.adapter: OmpAdapter | None = None
        self.rpc_held_during_close = False

    async def close(self) -> None:
        self.rpc_held_during_close = self.adapter is not None and self.adapter._rpc is self
        await super().close()

    async def prompt(self, message: str) -> AsyncIterator[str]:
        yield "partial"
        self.running = False
        if self.raise_lost:
            raise OmpProcessLostError("omp exited", accepted=True)


@pytest.mark.parametrize("raise_lost", [True, False])
async def test_stream_closes_a_dead_rpc_before_dropping_it(tmp_path, raise_lost):
    lost = _LostRpc(raise_lost)
    fresh = FakeOmpRpcProcess(["ok"])
    rpcs = iter([lost, fresh])
    adapter = OmpAdapter(working_dir=str(tmp_path), _rpc_factory=lambda: next(rpcs))
    lost.adapter = adapter
    if raise_lost:
        with pytest.raises(OmpProcessLostError):
            await adapter.invoke("hi")
    else:
        assert await adapter.invoke("hi") == "partial"
    assert lost.close_calls == 1
    assert lost.rpc_held_during_close
    assert adapter._rpc is None
    assert await adapter.invoke("again") == "ok"


class TestOmpRegistration:
    def test_flat_import(self):
        from a2a_adapter import OmpAdapter as Flat

        assert Flat is OmpAdapter

    def test_integrations_import(self):
        from a2a_adapter.integrations import OmpAdapter as Lazy

        assert Lazy is OmpAdapter

    def test_loader(self, tmp_path, fake_rpc):
        loaded = load_adapter(
            {"adapter": "omp", "working_dir": str(tmp_path), "_rpc_factory": lambda: fake_rpc}
        )
        assert isinstance(loaded, OmpAdapter)


async def test_message_send_completes_through_the_real_a2a_stack(adapter):
    app = to_a2a(adapter)
    payload = {
        "jsonrpc": "2.0",
        "id": "request-1",
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "messageId": "message-1",
                "parts": [{"kind": "text", "text": "hello omp"}],
            }
        },
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        response = await client.post("/", json=payload)
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["status"]["state"] == "completed"


# ──── Against the fake omp process ────


@pytest.fixture
def kills(monkeypatch):
    calls: list[int] = []
    real = omp_module._kill_process_tree

    def spy(process, *args, **kwargs):
        calls.append(process.pid)
        return real(process, *args, **kwargs)

    monkeypatch.setattr(omp_module, "_kill_process_tree", spy)
    return calls


@pytest.fixture
async def omp(tmp_path):
    """omp(scenario, **options) -> (fake, adapter); both cleaned up at teardown."""
    made: list[tuple[FakeOmp, OmpAdapter]] = []

    def factory(scenario=None, **options):
        fake = FakeOmp(tmp_path, scenario or {})
        options.setdefault("timeout", 10)
        options.setdefault("startup_timeout", 5)
        options.setdefault("cancel_grace_timeout", 5)
        adapter = OmpAdapter(
            working_dir=str(tmp_path),
            omp_command=fake.command,
            session_dir=str(tmp_path / "sessions"),
            env_vars=fake.env,
            **options,
        )
        made.append((fake, adapter))
        return fake, adapter

    yield factory
    for fake, adapter in made:
        await asyncio.wait_for(adapter.close(), 10)
        fake.kill_all()


async def _drain(adapter, message, task_id, context_id="ctx"):
    return [
        c async for c in adapter.stream(message, context_id=context_id, context=_context(task_id))
    ]


async def _first_then_rest(adapter, message, task_id):
    """Start a stream, read its first chunk; return (stream, task reading the rest)."""
    stream = adapter.stream(message, context_id="ctx", context=_context(task_id))
    first = await asyncio.wait_for(stream.__anext__(), 5)

    async def rest():
        return [first, *[c async for c in stream]]

    return stream, asyncio.create_task(rest())


@posix_only
async def test_a_cancel_during_startup_writes_no_prompt(omp):
    fake, adapter = omp({"startup": {"ready_delay": 0.5}})
    task = asyncio.create_task(_drain(adapter, "go", "t1"))
    await fake.wait_child("pid")
    await adapter.cancel(context=_context("t1"))
    with pytest.raises(CancelledByAdapterError):
        await asyncio.wait_for(task, 10)
    assert fake.received("prompt") == []


@posix_only
async def test_a_startup_failure_reaches_the_caller(omp):
    fake, adapter = omp({"open_session": {"success": False, "error": "nope"}})
    with pytest.raises(OmpStartupError, match="nope"):
        await _drain(adapter, "go", "t1")
    assert await wait_dead(fake.pid)


@posix_only
async def test_a_queued_task_runs_only_after_the_aborted_one_settled(omp, kills):
    fake, adapter = omp(
        {
            "prompts": {"first": WAIT_ABORT},
            "on_abort": [
                {"abort_reply": {}},
                {"sleep": 0.2},
                {"result": {"status": "aborted"}},
                {"settled": True},
            ],
        }
    )
    _, a = await _first_then_rest(adapter, "first", "A")
    b = asyncio.create_task(_drain(adapter, "second", "B"))
    await asyncio.sleep(0.1)
    a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(a, 10)
    assert await asyncio.wait_for(b, 10) == ["ok"]
    b_prompt = fake.index(is_received("prompt", message=_STOPPED_NOTE + "second"))
    assert fake.index(is_sent("prompt_result", status="aborted")) < b_prompt
    assert fake.index(is_sent("response", command="abort")) < b_prompt
    assert kills == [fake.pids[0]]
    assert len(fake.pids) == 2


@posix_only
async def test_a_second_task_waits_for_work_after_the_result(omp):
    fake, adapter = omp(
        {
            "prompts": {
                "first": [
                    {"reply": {}},
                    {"delta": "a"},
                    {"result": {"status": "completed", "settled": False}},
                    {"sleep": 0.3},
                    {"delta": "b"},
                    {"settled": True},
                ]
            }
        }
    )
    a = asyncio.create_task(_drain(adapter, "first", "A"))
    await fake.wait_sent("prompt_result")
    b = asyncio.create_task(_drain(adapter, "second", "B"))
    assert await asyncio.wait_for(a, 10) == ["a", "b"]
    assert await asyncio.wait_for(b, 10) == ["ok"]
    assert fake.index(is_sent("session_settled")) < fake.index(
        is_received("prompt", message="second")
    )


@posix_only
async def test_a_cancel_after_the_result_is_a_cancel(omp, kills):
    fake, adapter = omp(
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"delta": "a"},
                    {"result": {"status": "completed", "settled": False}},
                    {"until_abort": True},
                ]
            },
            "on_abort": [{"abort_reply": {}}, {"settled": True}],
        }
    )
    _, task = await _first_then_rest(adapter, "go", "t1")
    await fake.wait_sent("prompt_result")
    await adapter.cancel(context=_context("t1"))
    with pytest.raises(CancelledByAdapterError):
        await asyncio.wait_for(task, 10)
    assert kills == [fake.pid]


@posix_only
@pytest.mark.parametrize(
    "after_abort",
    [
        [{"abort_reply": {}}, {"result": {"status": "aborted"}}, {"settled": True}],
        [{"abort_reply": {}}, {"result": {"status": "completed"}}, {"settled": True}],
        [
            {"abort_reply": {}},
            {"result": {"status": "error", "error": {"message": "x"}}},
            {"settled": True},
        ],
    ],
    ids=["aborted", "completed", "error"],
)
async def test_an_adapter_cancel_read_to_the_end_is_cancelled(omp, kills, after_abort):
    fake, adapter = omp({"prompts": {"*": WAIT_ABORT}, "on_abort": after_abort})
    _, task = await _first_then_rest(adapter, "go", "t1")
    await adapter.cancel(context=_context("t1"))
    with pytest.raises(CancelledByAdapterError):
        await asyncio.wait_for(task, 10)
    assert kills == [fake.pid]


@posix_only
async def test_a_cancel_stops_omps_jobs_and_the_next_task_relaunches(omp, kills, tmp_path):
    fake, adapter = omp(
        {
            "prompts": {
                "first": [
                    {"reply": {}},
                    {"spawn_detached": "child"},
                    {"delta": "a"},
                    {"until_abort": True},
                ]
            }
        }
    )
    _, task = await _first_then_rest(adapter, "first", "t1")
    first_pid, child = fake.pid, await fake.wait_child("child")
    await adapter.cancel(context=_context("t1"))
    with pytest.raises(CancelledByAdapterError):
        await asyncio.wait_for(task, 10)
    assert await wait_dead(child), "omp's detached job survived the cancel"
    assert kills == [first_pid]
    assert await _drain(adapter, "second", "t2") == ["ok"]
    assert fake.pid != first_pid
    dirs = [o["sessionDir"] for o in fake.received("open_session")]
    assert dirs == [str(tmp_path / "sessions")] * 2
    assert len(fake.received("abort")) == 1


@posix_only
async def test_an_adapter_cancel_not_settled_in_grace_kills_once(omp, kills):
    fake, adapter = omp({"prompts": {"*": WAIT_ABORT}, "on_abort": []}, cancel_grace_timeout=0.5)
    _, task = await _first_then_rest(adapter, "go", "t1")
    pid = fake.pid
    await adapter.cancel(context=_context("t1"))
    with pytest.raises(CancelledByAdapterError):
        await asyncio.wait_for(task, 10)
    assert kills == [pid]
    assert await wait_dead(pid)


@posix_only
async def test_an_unanswered_abort_kills_and_the_next_task_relaunches(omp, kills, tmp_path):
    fake, adapter = omp(
        {
            "prompts": {"first": WAIT_ABORT},
            "on_abort": [{"result": {"status": "aborted"}}, {"settled": True}],
        },
        cancel_grace_timeout=0.5,
    )
    _, task = await _first_then_rest(adapter, "first", "t1")
    first_pid = fake.pid
    await adapter.cancel(context=_context("t1"))
    with pytest.raises(CancelledByAdapterError):
        await asyncio.wait_for(task, 10)
    assert kills == [first_pid]
    assert await _drain(adapter, "second", "t2") == ["ok"]
    assert fake.pid != first_pid
    opened = fake.received("open_session")
    assert len(opened) == 2
    assert opened[0]["sessionDir"] == opened[1]["sessionDir"] == str(tmp_path / "sessions")


@posix_only
async def test_process_loss_relaunches_on_the_same_session_dir(omp, tmp_path):
    fake, adapter = omp({"prompts": {"die": [{"reply": {}}, {"exit": 1}]}})
    with pytest.raises(OmpProcessLostError):
        await _drain(adapter, "die", "t1")
    first_pid = fake.pid
    assert adapter._rpc is None
    assert await _drain(adapter, "again", "t2") == ["ok"]
    assert fake.pid != first_pid
    dirs = {o["sessionDir"] for o in fake.received("open_session")}
    assert dirs == {str(tmp_path / "sessions")}


@posix_only
async def test_a_second_cancellation_during_aclose_still_reaps_omp(omp, kills):
    fake, adapter = omp({"prompts": {"*": WAIT_ABORT}, "on_abort": []}, cancel_grace_timeout=30)
    stream = adapter.stream("go", context_id="ctx", context=_context("t1"))
    assert await stream.__anext__() == "a"
    rpc = adapter._rpc
    closing = asyncio.create_task(stream.aclose())
    await fake.wait_received("abort")
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(closing, 10)
    assert kills == [fake.pid]
    assert rpc._process.returncode is not None, "the killed omp was not reaped"
    assert adapter._rpc is None
    assert adapter._active_task_id is None


@posix_only
async def test_a_second_task_runs_on_the_same_process(omp, kills):
    fake, adapter = omp()
    assert await _drain(adapter, "first", "t1") == ["ok"]
    pid = fake.pid
    assert await _drain(adapter, "next", "t2") == ["ok"]
    assert fake.pid == pid and is_alive(pid)
    assert kills == []


@posix_only
async def test_kill_children_now_kills_a_started_omp(omp, kills):
    fake, adapter = omp()
    assert await _drain(adapter, "first", "t1") == ["ok"]
    pid = fake.pid
    adapter.kill_children_now()
    assert kills == [pid]
    assert await wait_dead(pid)
    assert await _drain(adapter, "again", "t2") == ["ok"]  # relaunched
    assert fake.pid != pid


@posix_only
async def test_a_request_right_after_kill_children_now_starts_a_new_omp(omp, kills):
    """No wait for the exit to be reaped: the killed omp must not be reused."""
    fake, adapter = omp()
    assert await _drain(adapter, "first", "t1") == ["ok"]
    pid = fake.pid
    adapter.kill_children_now()
    assert await _drain(adapter, "again", "t2") == ["ok"]
    assert fake.pid != pid
    assert await wait_dead(pid)


@posix_only
async def test_close_during_an_active_turn_ends_it_and_reaps_omp(omp, kills):
    """Server shutdown mid-turn: the turn ends as lost, omp and its jobs are killed."""
    fake, adapter = omp(
        {
            "prompts": {
                "slow": [{"reply": {}}, {"spawn_detached": "child"}, {"delta": "a"}, {"hang": True}]
            }
        }
    )
    _, task = await _first_then_rest(adapter, "slow", "t1")
    pid = fake.pid
    child = await fake.wait_child("child")
    process = adapter._rpc._process
    began = time.monotonic()
    await asyncio.wait_for(adapter.close(), 15)
    assert time.monotonic() - began < 3  # well under the 5 s grace: no abort wait
    with pytest.raises(OmpProcessLostError) as caught:
        await asyncio.wait_for(task, 10)
    assert caught.value.accepted is True
    assert kills == [pid]
    assert process.returncode is not None  # reaped
    assert await wait_dead(child), "omp's detached job survived shutdown"
    assert not fake.sigtermed
    assert adapter._rpc is None


@posix_only
async def test_kill_children_now_during_startup_kills_the_starting_omp(omp, kills):
    """A SIGINT while omp starts must not leave it running."""
    fake, adapter = omp({"startup": {"ready_delay": 3}})
    task = asyncio.create_task(_drain(adapter, "go", "t1"))
    pid = await fake.wait_child("pid")
    began = time.monotonic()
    adapter.kill_children_now()
    assert kills == [pid]
    with pytest.raises(Exception):
        await asyncio.wait_for(task, 10)
    assert time.monotonic() - began < 2  # not the 3 s ready delay
    assert await wait_dead(pid)
    assert fake.received("prompt") == []


@posix_only
async def test_close_during_startup_returns_without_waiting_for_it(omp, kills):
    fake, adapter = omp({"startup": {"ready_delay": 3}})
    task = asyncio.create_task(_drain(adapter, "go", "t1"))
    pid = await fake.wait_child("pid")
    began = time.monotonic()
    await asyncio.wait_for(adapter.close(), 10)
    assert time.monotonic() - began < 2  # not the 3 s ready delay
    with pytest.raises(Exception):
        await asyncio.wait_for(task, 10)
    assert await wait_dead(pid)
    assert adapter._rpc is None
    assert fake.received("prompt") == []
    with pytest.raises(RuntimeError, match="closed"):
        await _drain(adapter, "again", "t2")


async def test_close_while_start_finishes_does_not_keep_the_process(tmp_path):
    """A start that completes after close() began is closed, not stored."""
    rpc = FakeOmpRpcProcess()
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def slow_start():
        entered.set()
        await gate.wait()
        rpc.running = True

    rpc.start = slow_start
    adapter = OmpAdapter(working_dir=str(tmp_path), _rpc_factory=lambda: rpc)
    task = asyncio.create_task(_drain(adapter, "go", "t1"))
    await entered.wait()
    closing = asyncio.create_task(adapter.close())
    await asyncio.sleep(0)
    gate.set()  # FakeOmpRpcProcess.close() does not interrupt the start
    await asyncio.wait_for(closing, 5)
    with pytest.raises(RuntimeError, match="closed"):
        await asyncio.wait_for(task, 5)
    assert adapter._rpc is None
    assert rpc.prompt_calls == []
    assert not rpc.running


async def test_close_while_a_stale_process_closes_starts_no_new_one(tmp_path):
    stale = FakeOmpRpcProcess()
    fresh = FakeOmpRpcProcess()
    made = iter([stale, fresh])
    adapter = OmpAdapter(working_dir=str(tmp_path), _rpc_factory=lambda: next(made))
    assert await _drain(adapter, "go", "t1") == ["hello", " world"]
    stale.running = False  # omp died
    gate = asyncio.Event()
    closing_stale = asyncio.Event()

    async def slow_close():
        closing_stale.set()
        await gate.wait()
        stale.close_calls += 1

    stale.close = slow_close
    task = asyncio.create_task(_drain(adapter, "again", "t2"))
    await closing_stale.wait()
    closing = asyncio.create_task(adapter.close())
    await asyncio.sleep(0)
    gate.set()
    await asyncio.wait_for(closing, 5)
    with pytest.raises(RuntimeError, match="closed"):
        await asyncio.wait_for(task, 5)
    assert fresh.start_calls == 0


def test_cli_args_must_not_end_option_parsing(tmp_path):
    with pytest.raises(ValueError, match="'--'"):
        OmpAdapter(working_dir=str(tmp_path), cli_args=["--thinking", "high", "--"])


def test_omp_rpc_process_rejects_option_terminator_and_preserves_iterables(tmp_path):
    with pytest.raises(ValueError, match="'--'"):
        OmpRpcProcess(
            command=["omp"],
            cli_args=["--thinking", "high", "--"],
            working_dir=str(tmp_path),
            session_dir=str(tmp_path / "sessions"),
        )
    with pytest.raises(ValueError, match="'--'"):
        OmpRpcProcess(
            command=["omp"],
            cli_args=(arg for arg in ["--thinking", "high", "--"]),
            working_dir=str(tmp_path),
            session_dir=str(tmp_path / "sessions"),
        )
    rpc = OmpRpcProcess(
        command=(part for part in ["omp"]),
        cli_args=(arg for arg in ["--thinking", "high"]),
        working_dir=str(tmp_path),
        session_dir=str(tmp_path / "sessions"),
        model="fakeprov/fake-model",
        approval_mode="always-ask",
    )
    assert rpc.command == ["omp"]
    assert rpc.cli_args == ["--thinking", "high"]
    assert rpc._build_args(str(tmp_path / "sessions"))[:8] == [
        "omp",
        "--thinking",
        "high",
        "--mode",
        "rpc",
        "--session-dir",
        str(tmp_path / "sessions"),
        "--model",
    ]


async def test_omp_rpc_process_start_guards_command_construction(tmp_path, monkeypatch):
    def fail_spawn(*args, **kwargs):
        raise AssertionError("_spawn_cli must not be called when cli_args contains '--'")

    monkeypatch.setattr(omp_module, "_spawn_cli", fail_spawn)
    session_dir = tmp_path / "sessions"
    rpc = OmpRpcProcess(
        command=["omp"],
        cli_args=["--thinking", "high"],
        working_dir=str(tmp_path),
        session_dir=str(session_dir),
    )
    rpc.cli_args.append("--")
    with pytest.raises(ValueError, match="'--'"):
        rpc._build_args(str(session_dir))
    with pytest.raises(ValueError, match="'--'"):
        await rpc.start()
    assert not session_dir.exists()


@posix_only
async def test_cancel_with_no_active_task_returns(omp):
    _, adapter = omp()
    began = time.monotonic()
    await adapter.cancel(context=_context("nothing"))
    await adapter.cancel()
    assert time.monotonic() - began < 1
