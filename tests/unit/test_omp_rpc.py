"""Protocol tests for the persistent omp RPC process, against a real fake omp.

The fake (``tests/omp_fake.py``) is a subprocess speaking omp's JSONL RPC; it
logs every command it reads and every frame it writes in order. Kills are
counted by a spy around ``omp._kill_process_tree``, read before the process is
closed (closing kills too).
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import os
import signal
import sys
import time

import pytest

import a2a_adapter.integrations.omp as omp_module
from a2a_adapter.integrations.omp import (
    OmpCommandError,
    OmpCommandTimeoutError,
    OmpCostCapError,
    OmpProtocolError,
    OmpProcessLostError,
    OmpRpcError,
    OmpRpcProcess,
    OmpStartupError,
    OmpTurnAbortedError,
    OmpTurnError,
    OmpTurnTimeoutError,
)
from tests.omp_fake import MESSAGES, RESTART, START, FakeOmp, frames, is_sent, new_messages
from tests.process_helpers import is_alive, wait_dead

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the fake omp needs POSIX")

WAIT_ABORT = [{"reply": {}}, {"delta": "a"}, {"until_abort": True}]
IGNORE_ABORT: list = []


# ──── Fixtures and helpers ────


@pytest.fixture
def kills(monkeypatch):
    """PIDs passed to _kill_process_tree, in order."""
    calls: list[int] = []
    real = omp_module._kill_process_tree

    def spy(process, *args, **kwargs):
        calls.append(process.pid)
        return real(process, *args, **kwargs)

    monkeypatch.setattr(omp_module, "_kill_process_tree", spy)
    return calls


@pytest.fixture
def fakes():
    """Every FakeOmp made through it is killed at teardown."""
    made: list[FakeOmp] = []
    yield made
    for fake in made:
        fake.kill_all()


@pytest.fixture
async def make(tmp_path, fakes):
    """make(scenario, **rpc options) -> (fake, rpc); the rpc is closed at teardown."""
    rpcs: list[OmpRpcProcess] = []

    def factory(scenario=None, **options):
        fake = FakeOmp(tmp_path, scenario or {})
        fakes.append(fake)
        options.setdefault("timeout", 10)
        options.setdefault("startup_timeout", 5)
        options.setdefault("cancel_grace_timeout", 5)
        rpc = OmpRpcProcess(
            command=fake.command,
            working_dir=str(tmp_path),
            session_dir=options.pop("session_dir", str(tmp_path / "sessions")),
            env_vars=fake.env,
            **options,
        )
        rpcs.append(rpc)
        return fake, rpc

    yield factory
    for rpc in rpcs:
        await asyncio.wait_for(rpc.close(), 10)


async def collect(iterator) -> list[str]:
    return [chunk async for chunk in iterator]


async def started(make, scenario=None, **options):
    fake, rpc = make(scenario, **options)
    await rpc.start()
    return fake, rpc


async def first_chunk(rpc, message="go"):
    """Start a prompt and read its first chunk; return (generator, chunk)."""
    stream = rpc.prompt(message)
    chunk = await asyncio.wait_for(stream.__anext__(), 5)
    return stream, chunk


async def reading_task(rpc, message="go"):
    """A task that reads a whole prompt, started once its first chunk arrived."""
    stream, chunk = await first_chunk(rpc, message)

    async def read():
        rest = [c async for c in stream]
        return [chunk, *rest]

    task = asyncio.create_task(read())
    await asyncio.sleep(0.05)  # the task now waits inside the generator
    return stream, task


async def expect_cancelled(task, timeout=10):
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout)


async def turn_done(rpc):
    """Wait until omp ended the active turn, whether or not anyone read it."""
    async with asyncio.timeout(5):
        while not rpc._active.done:
            await asyncio.sleep(0.01)


def abort_count(fake) -> int:
    return len(fake.received("abort"))


# ──── Startup ────


async def test_start_waits_for_ready_and_opens_session_with_an_absolute_dir(
    make, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    fake, rpc = make(session_dir="relative-sessions")
    await rpc.start()
    assert rpc.is_running

    opened = fake.received("open_session")
    assert len(opened) == 1
    assert opened[0]["sessionDir"] == str(tmp_path / "relative-sessions")
    assert os.path.isabs(opened[0]["sessionDir"])
    assert "provider" not in opened[0] and "modelId" not in opened[0]
    assert fake.received("negotiate_protocol") == []
    # The unsolicited frames after ready reach no one and break nothing.
    assert [f["type"] for f in fake.sent()][:4] == [
        "ready",
        "extension_ui_request",
        "advisor_cost_changed",
        "available_commands_update",
    ]
    assert fake.received("extension_ui_response") == []


async def test_a_first_frame_other_than_ready_fails_startup(make):
    fake, rpc = make({"startup": {"first_frame": {"type": "agent_start"}}})
    with pytest.raises(OmpStartupError, match="ready"):
        await rpc.start()
    assert await wait_dead(fake.pid)


async def test_an_error_notice_before_ready_is_the_startup_error(make):
    fake, rpc = make({"startup": {"notice": "Could not restore model fakeprov/gone"}})
    with pytest.raises(OmpStartupError, match="Could not restore model fakeprov/gone"):
        await rpc.start()
    assert await wait_dead(fake.pid)


async def test_exit_before_ready_raises_with_stderr_fast(make):
    fake, rpc = make(
        {"startup": {"exit": 1, "stderr": "No default model selected. Set one up."}},
        startup_timeout=30,
    )
    began = time.monotonic()
    with pytest.raises(OmpStartupError) as error:
        await rpc.start()
    assert time.monotonic() - began < 5
    assert "No default model selected" in str(error.value)
    assert "ready" in str(error.value)


async def test_one_deadline_covers_the_whole_startup(make):
    _, rpc = make(
        {"startup": {"ready_delay": 0.7}, "open_session": {"delay": 0.7}},
        startup_timeout=1.0,
    )
    began = time.monotonic()
    with pytest.raises(OmpStartupError):
        await rpc.start()
    elapsed = time.monotonic() - began
    assert elapsed < 1.4 + 1.0  # the deadline, plus the bounded stderr wait


async def test_a_command_that_never_sends_ready_names_the_missing_frame(make):
    fake, rpc = make({"startup": {"no_ready": True}}, startup_timeout=0.5)
    with pytest.raises(OmpStartupError, match="ready"):
        await rpc.start()
    assert await wait_dead(fake.pid)


async def test_open_session_carries_the_configured_model(make):
    fake, rpc = make(model="fakeprov/fake-model")
    await rpc.start()
    opened = fake.received("open_session")[0]
    assert opened["provider"] == "fakeprov"
    assert opened["modelId"] == "fake-model"


@pytest.mark.parametrize(
    ("open_session", "message"),
    [
        ({"success": False, "error": "disk full"}, "disk full"),
        ({"cancelled": True}, "cancel"),
        (
            {"success": False, "error": "Could not restore model fakeprov/gone"},
            "Could not restore model fakeprov/gone.*model",
        ),
    ],
)
async def test_a_failed_open_session_fails_startup_and_leaves_no_process(
    make, open_session, message
):
    fake, rpc = make({"open_session": open_session})
    with pytest.raises(OmpStartupError, match=message):
        await rpc.start()
    assert await wait_dead(fake.pid)
    assert not rpc.is_running


async def test_the_restore_hint_names_the_model_setting(make):
    _, rpc = make({"open_session": {"success": False, "error": "Could not restore model x/y"}})
    with pytest.raises(OmpStartupError) as error:
        await rpc.start()
    assert "model" in str(error.value).split("Could not restore model x/y", 1)[1]


async def test_an_unsettled_session_at_startup_is_aborted_and_its_events_dropped(make):
    fake, rpc = make(
        {
            "get_state": [False, False, True],
            "on_abort": [{"abort_reply": {}}],
            "after_ready": [{"delta": "stale"}, {"frame": {"type": "agent_end"}}],
        }
    )
    await rpc.start()
    assert abort_count(fake) == 1
    assert len(fake.received("get_state")) == 3
    assert await collect(rpc.prompt("go")) == ["ok"]


async def test_a_session_still_unsettled_at_the_startup_deadline_fails(make):
    fake, rpc = make(
        {"get_state": [False] * 200, "on_abort": [{"abort_reply": {}}]}, startup_timeout=1
    )
    with pytest.raises(OmpStartupError):
        await rpc.start()
    assert await wait_dead(fake.pid)


@pytest.mark.parametrize(
    ("scenario", "waits_for"),
    [
        ({"startup": {"no_ready": True}}, None),
        ({"open_session": {"delay": 30}}, "open_session"),
        ({"get_state": [False] * 500, "on_abort": [{"abort_reply": {}}]}, "abort"),
    ],
    ids=["ready", "open_session", "settle"],
)
async def test_a_cancel_during_startup_leaves_no_process(make, scenario, waits_for):
    fake, rpc = make(scenario, startup_timeout=30)
    task = asyncio.create_task(rpc.start())
    if waits_for:
        await fake.wait_received(waits_for)
    else:
        await fake.wait_child("pid")  # the fake runs and will never send ready
        await asyncio.sleep(0.2)
    task.cancel()
    await expect_cancelled(task)
    assert await wait_dead(fake.pid)


@pytest.mark.parametrize("how", ["timeout", "cancel"])
async def test_a_failed_startup_leaves_no_unretrieved_future_exception(tmp_path, fakes, how):
    """A startup that ends before ready must not log 'exception was never retrieved'."""
    loop = asyncio.get_running_loop()
    reported: list[dict] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:
        fake = FakeOmp(tmp_path, {"startup": {"no_ready": True}})
        fakes.append(fake)
        rpc = OmpRpcProcess(
            command=fake.command,
            working_dir=str(tmp_path),
            session_dir=str(tmp_path / "sessions"),
            env_vars=fake.env,
            startup_timeout=0.5 if how == "timeout" else 30,
        )
        task = asyncio.create_task(rpc.start())
        if how == "cancel":
            await fake.wait_child("pid")
            await asyncio.sleep(0.2)
            task.cancel()
        with contextlib.suppress(OmpStartupError, asyncio.CancelledError):
            await task
        await rpc.close()
        assert await wait_dead(fake.pid)
        del rpc, task
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)
    assert [c.get("message") for c in reported] == []


async def test_a_stderr_read_error_does_not_break_close(make):
    fake, rpc = await started(make)
    assert rpc._process is not None and rpc._process.stderr is not None
    rpc._process.stderr.set_exception(OSError("stderr broke"))
    await asyncio.sleep(0.05)
    await asyncio.wait_for(rpc.close(), 10)  # does not raise
    assert await wait_dead(fake.pid)


async def test_a_request_waiting_to_write_when_omp_dies_raises_the_real_cause(make):
    """Not a write error, and no 'exception was never retrieved' log."""
    loop = asyncio.get_running_loop()
    reported: list[dict] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:
        fake, rpc = await started(make)
        await rpc._write_lock.acquire()
        request = asyncio.create_task(rpc.request({"type": "get_state"}, timeout=10))
        await asyncio.sleep(0.05)
        rpc.kill_now()
        for _ in range(100):  # the exit watcher records the loss
            if rpc._failure is not None:
                break
            await asyncio.sleep(0.05)
        failure = rpc._failure
        assert failure is not None
        rpc._write_lock.release()
        with pytest.raises(OmpRpcError) as caught:
            await asyncio.wait_for(request, 10)
        assert caught.value is failure
        assert await wait_dead(fake.pid)
        del request, caught
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)
    assert [c.get("message") for c in reported] == []


async def test_a_request_cancelled_after_omp_died_logs_nothing(make):
    """The failed future is read even though its caller was cancelled."""
    loop = asyncio.get_running_loop()
    reported: list[dict] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:
        fake, rpc = await started(make)
        await rpc._write_lock.acquire()
        request = asyncio.create_task(rpc.request({"type": "get_state"}, timeout=10))
        await asyncio.sleep(0.05)
        rpc.kill_now()
        for _ in range(100):  # the exit watcher records the loss
            if rpc._failure is not None:
                break
            await asyncio.sleep(0.05)
        assert rpc._failure is not None
        request.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(request, 10)
        rpc._write_lock.release()
        assert await wait_dead(fake.pid)
        del request
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)
    assert [c.get("message") for c in reported] == []


async def test_a_request_lost_while_waiting_for_the_lock_writes_nothing(make):
    """omp still alive but already given up on: the queued command is not written."""
    fake, rpc = await started(make)
    before = len(fake.received("get_state"))
    await rpc._write_lock.acquire()
    request = asyncio.create_task(rpc.request({"type": "get_state"}, timeout=10))
    await asyncio.sleep(0.05)
    failure = OmpProtocolError("gave up on omp")
    rpc._signal_failure(failure)  # no kill: writing would still succeed
    rpc._write_lock.release()
    with pytest.raises(OmpRpcError) as caught:
        await asyncio.wait_for(request, 10)
    assert caught.value is failure
    await asyncio.sleep(0.3)
    assert len(fake.received("get_state")) == before
    assert is_alive(fake.pid)


async def test_a_request_timing_out_after_omp_died_raises_the_real_cause(make):
    fake, rpc = await started(make)
    await rpc._write_lock.acquire()
    try:
        request = asyncio.create_task(rpc.request({"type": "get_state"}, timeout=1.0))
        await asyncio.sleep(0.05)
        rpc.kill_now()
        for _ in range(100):  # the exit watcher records the loss
            if rpc._failure is not None:
                break
            await asyncio.sleep(0.05)
        failure = rpc._failure
        assert failure is not None
        with pytest.raises(OmpRpcError) as caught:
            await asyncio.wait_for(request, 10)  # the lock is never released in time
        assert caught.value is failure
        assert not isinstance(caught.value, OmpCommandTimeoutError)
    finally:
        rpc._write_lock.release()
    assert await wait_dead(fake.pid)


@pytest.mark.parametrize("how", ["kill", "close"])
async def test_a_request_right_after_a_kill_or_close_names_the_cause(make, how):
    fake, rpc = await started(make)
    if how == "kill":
        rpc.kill_now()
        expected = "killed"
    else:
        closing = asyncio.create_task(rpc.close())
        await asyncio.sleep(0)  # close() has begun; its close task has not run yet
        expected = "clos"
    with pytest.raises(OmpRpcError, match=expected):
        await rpc.request({"type": "get_state"}, timeout=10)
    if how == "close":
        await closing
    assert await wait_dead(fake.pid)


# ──── argv ────


async def test_argv_puts_cli_args_first_and_the_managed_flags_last(make, tmp_path, monkeypatch):
    spawned = {}
    real = omp_module._spawn_cli

    async def spy(*args, **kwargs):
        spawned.update(kwargs)
        return await real(*args, **kwargs)

    monkeypatch.setattr(omp_module, "_spawn_cli", spy)
    fake, rpc = make(
        cli_args=["--thinking", "high"], model="fakeprov/fake-model", approval_mode="always-ask"
    )
    await rpc.start()
    assert fake.argv == [
        "--thinking",
        "high",
        "--mode",
        "rpc",
        "--session-dir",
        str(tmp_path / "sessions"),
        "--model",
        "fakeprov/fake-model",
        "--approval-mode",
        "always-ask",
    ]
    assert spawned.get("sweep_descendants") is True


async def test_allow_home_is_passed_only_when_working_in_home(make, tmp_path, monkeypatch):
    fake, rpc = make()
    await rpc.start()
    assert "--allow-home" not in fake.argv
    await rpc.close()

    monkeypatch.setenv("HOME", str(tmp_path))
    fake, rpc = make()
    await rpc.start()
    assert fake.argv[-1] == "--allow-home"


def test_cli_args_must_not_be_a_string(tmp_path):
    with pytest.raises(TypeError):
        OmpRpcProcess(command=["omp"], cli_args="--x", working_dir=str(tmp_path), session_dir="s")


def test_cli_args_must_not_end_option_parsing(tmp_path):
    with pytest.raises(ValueError, match="'--'"):
        OmpRpcProcess(
            command=["omp"],
            cli_args=["--thinking", "high", "--"],
            working_dir=str(tmp_path),
            session_dir="s",
        )


async def test_start_rejects_option_terminator_in_mutated_cli_args(tmp_path, monkeypatch):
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
        await rpc.start()
    assert not session_dir.exists()


# ──── Cleanup (real subprocesses) ────


@pytest.mark.parametrize("how", ["close", "kill_now"])
async def test_close_and_kill_now_sweep_a_detached_grandchild(tmp_path, how):
    from asyncio.subprocess import PIPE, create_subprocess_exec

    from a2a_adapter.base_adapter import _spawn_cli
    from tests.process_helpers import DETACHED_GRANDCHILD_CODE, kill_pids, wait_for_pids

    env = dict(os.environ, PIDFILE=str(tmp_path / "pids"))
    proc = await _spawn_cli(
        create_subprocess_exec,
        sys.executable,
        "-c",
        DETACHED_GRANDCHILD_CODE,
        stdin=PIPE,
        stdout=PIPE,
        stderr=PIPE,
        env=env,
        sweep_descendants=True,
    )
    try:
        leader, grandchild = await wait_for_pids(tmp_path)
        rpc = OmpRpcProcess(
            command=["omp"], working_dir=str(tmp_path), session_dir=str(tmp_path / "s")
        )
        rpc._process = proc
        if how == "close":
            await asyncio.wait_for(rpc.close(), 10)
        else:
            rpc.kill_now()
        assert await wait_dead(grandchild), f"the detached grandchild survived {how}()"
        assert await wait_dead(leader)
    finally:
        kill_pids(tmp_path)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 5)


async def test_a_turn_timeout_aborts_then_kills_omp_and_its_detached_tools(make, kills):
    """Without the abort, omp runs the turn's command again in the next turn."""
    fake, rpc = await started(
        make,
        {"prompts": {"*": [{"reply": {}}, {"spawn_detached": "child"}, {"hang": True}]}},
        timeout=1,
    )
    with pytest.raises(OmpTurnTimeoutError, match="timed out after 1 seconds"):
        await collect(rpc.prompt("go"))
    child = await fake.wait_child("child")
    assert abort_count(fake) == 1
    assert fake.sent("session_settled")  # omp settled before the kill
    assert kills == [fake.pid]
    assert await wait_dead(child), "omp's detached tool survived the timeout kill"
    assert await wait_dead(fake.pid)
    assert not fake.sigtermed
    assert not rpc.is_running


async def test_an_abort_grace_kill_sweeps_detached_tools(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {
                "*": [{"reply": {}}, {"spawn_detached": "child"}, {"delta": "a"}, {"hang": True}]
            },
            "on_abort": IGNORE_ABORT,
        },
        cancel_grace_timeout=0.5,
    )
    _, task = await reading_task(rpc)
    child = await fake.wait_child("child")
    task.cancel()
    await expect_cancelled(task)
    assert kills == [fake.pid]
    assert await wait_dead(child)
    assert not fake.sigtermed
    assert abort_count(fake) == 1


@pytest.mark.parametrize("how", ["abort", "cancel", "aclose"])
async def test_a_cancel_kills_the_jobs_an_abort_leaves_running(make, kills, how):
    """omp's abort stops only the foreground command: the kill comes after it."""
    fake, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"spawn_detached": "child"},
                    {"delta": "a"},
                    {"until_abort": True},
                ]
            }
        },
    )
    stream, _ = await first_chunk(rpc)
    child = await fake.wait_child("child")
    if how == "abort":
        await asyncio.wait_for(rpc.abort(), 10)
        with pytest.raises(OmpTurnAbortedError):
            await collect(stream)
    elif how == "cancel":
        task = asyncio.create_task(stream.__anext__())
        await asyncio.sleep(0.05)
        task.cancel()
        await expect_cancelled(task)
    else:
        await asyncio.wait_for(stream.aclose(), 10)
    assert await wait_dead(child), "omp's detached job survived the cancel"
    assert await wait_dead(fake.pid)
    assert kills == [fake.pid]
    assert abort_count(fake) == 1
    assert fake.index(is_sent("response", command="abort")) >= 0  # it settled first
    assert not fake.sigtermed


@pytest.mark.parametrize("how", ["abort", "aclose"])
async def test_a_cancel_of_an_ended_turn_not_read_to_its_end_kills(make, kills, how):
    """A slow client: omp ended the turn, so there is nothing to abort, but its job runs on."""
    fake, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"spawn_detached": "child"},
                    {"delta": "a"},
                    {"delta": "b"},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ]
            }
        },
    )
    stream, chunk = await first_chunk(rpc)
    assert chunk == "a"
    child = await fake.wait_child("child")
    await turn_done(rpc)
    await asyncio.wait_for(rpc.abort() if how == "abort" else stream.aclose(), 10)
    assert rpc._process.returncode is not None  # reaped
    assert await wait_dead(child), "the ended turn's job survived the cancel"
    assert await wait_dead(fake.pid)
    assert kills == [fake.pid]
    assert abort_count(fake) == 0


@pytest.mark.parametrize("ends", ["before the abort task runs", "before the abort is written"])
async def test_a_turn_that_ends_before_its_abort_is_written_is_still_killed(make, kills, ends):
    fake, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"spawn_detached": "child"},
                    {"delta": "a"},
                    {"wait": {"type": "get_state"}},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ]
            }
        },
    )
    stream, _ = await first_chunk(rpc)
    child = await fake.wait_child("child")
    if ends == "before the abort task runs":
        rpc._begin_abort(rpc._active)
        rpc._active.finish(None)
        await asyncio.wait_for(rpc.abort(), 10)
    else:
        await rpc._write_lock.acquire()
        aborting = asyncio.create_task(rpc.abort())
        await asyncio.sleep(0.05)  # the abort now waits for the lock
        rpc._process.stdin.write(b'{"type":"get_state"}\n')  # lets the fake end the turn
        await turn_done(rpc)
        rpc._write_lock.release()
        await asyncio.wait_for(aborting, 10)
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)
    assert await wait_dead(child), "the ended turn's job survived the cancel"
    assert await wait_dead(fake.pid)
    assert kills == [fake.pid]
    assert abort_count(fake) == 0


# ──── Loss detection ────


async def test_omp_exit_is_seen_while_a_detached_child_holds_its_pipes(make):
    fake, rpc = await started(
        make,
        {"prompts": {"*": [{"reply": {}}, {"spawn_inherit": "child"}, {"exit": 1}]}},
        timeout=30,
    )
    began = time.monotonic()
    with pytest.raises(OmpProcessLostError) as error:
        await collect(rpc.prompt("go"))
    assert error.value.accepted is True
    assert time.monotonic() - began < 5
    child = await fake.wait_child("child")
    assert is_alive(child), "test setup: the child holds the pipes"
    # No sweep reaches it once omp is dead: the test kills it, and lets the
    # pipes close while the loop runs.
    os.kill(child, 9)
    assert await wait_dead(child)
    await asyncio.wait_for(rpc._process.wait(), 5)


async def test_frames_written_before_exit_are_dispatched_first(make):
    fake, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {
                        "batch": [
                            {"reply": {}},
                            {"delta": "done"},
                            {"result": {"status": "completed"}},
                        ]
                    },
                    {"exit": 0},
                ]
            }
        },
    )
    assert await collect(rpc.prompt("go")) == ["done"]


@pytest.mark.parametrize("wait_for_detection", [True, False])
async def test_an_idle_exit_fails_the_next_prompt_before_acceptance(make, wait_for_detection):
    fake, rpc = await started(make)
    os.kill(fake.pid, 9)
    if wait_for_detection:
        for _ in range(200):
            if not rpc.is_running:
                break
            await asyncio.sleep(0.02)
        assert not rpc.is_running
    with pytest.raises(OmpProcessLostError) as error:
        await collect(rpc.prompt("go"))
    assert error.value.accepted is False
    if wait_for_detection:
        assert fake.received("prompt") == []


async def test_a_second_prompt_while_one_is_active_is_refused(make):
    fake, rpc = await started(make, {"prompts": {"*": WAIT_ABORT}})
    stream, _ = await first_chunk(rpc)
    with pytest.raises(OmpRpcError, match="active"):
        await rpc.prompt("again").__anext__()
    await stream.aclose()
    assert len(fake.received("prompt")) == 1


@pytest.mark.parametrize(("exit_after_reply", "accepted"), [(False, False), (True, True)])
async def test_process_exit_before_or_after_admission(make, exit_after_reply, accepted):
    script = [{"reply": {}}, {"exit": 1}] if exit_after_reply else [{"exit": 1}]
    _, rpc = await started(make, {"prompts": {"*": script}})
    with pytest.raises(OmpProcessLostError) as error:
        await collect(rpc.prompt("go"))
    assert error.value.accepted is accepted


# ──── A turn does not need its reader ────


async def test_aclose_after_the_first_delta_aborts_then_kills(make, kills):
    fake, rpc = await started(make, {"prompts": {"slow": WAIT_ABORT}})
    pid = fake.pid
    stream, chunk = await first_chunk(rpc, "slow")
    assert chunk == "a"
    began = time.monotonic()
    assert await asyncio.wait_for(stream.aclose(), 10) is None
    assert time.monotonic() - began < 2
    assert kills == [pid]
    assert await wait_dead(pid)
    assert abort_count(fake) == 1


async def test_a_cancelled_reader_aborts_then_kills(make, kills):
    fake, rpc = await started(make, {"prompts": {"slow": WAIT_ABORT}})
    pid = fake.pid
    stream, _ = await first_chunk(rpc, "slow")
    task = asyncio.create_task(stream.__anext__())
    await asyncio.sleep(0.05)
    task.cancel()
    await expect_cancelled(task)
    assert kills == [pid]
    assert await wait_dead(pid)
    assert abort_count(fake) == 1


async def test_a_turn_completes_while_its_consumer_is_not_reading(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"delta": "a"},
                    {"sleep": 0.2},
                    {"delta": "b"},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ]
            }
        },
        timeout=1,
    )
    stream, chunk = await first_chunk(rpc)
    await asyncio.sleep(1.5)  # longer than the turn timeout
    assert kills == []
    assert [chunk, *[c async for c in stream]] == ["a", "b"]
    assert rpc.is_running


@pytest.mark.parametrize(("grace", "waits"), [(0.3, 0.3), (30, 2)])
async def test_the_turn_deadline_fires_with_nobody_reading(make, kills, grace, waits):
    """A hung omp gets the grace period after the deadline, but at most 2 seconds."""
    fake, rpc = await started(
        make,
        {
            "prompts": {"*": [{"reply": {}}, {"delta": "a"}, {"delta": "b"}, {"hang": True}]},
            "on_abort": IGNORE_ABORT,
        },
        timeout=1,
        cancel_grace_timeout=grace,
    )
    stream, chunk = await first_chunk(rpc)
    assert chunk == "a"
    await fake.wait_received("abort")
    began = time.monotonic()
    assert kills == []
    async with asyncio.timeout(5):
        while not kills:
            await asyncio.sleep(0.01)
    assert waits - 0.2 < time.monotonic() - began < waits + 1
    assert kills == [fake.pid]
    assert await stream.__anext__() == "b"
    with pytest.raises(OmpTurnTimeoutError):
        await stream.__anext__()
    assert abort_count(fake) == 1


@pytest.mark.parametrize("how", ["cancel", "abort", "second-cancel", "close", "kill_now"])
async def test_what_comes_during_the_deadlines_abort_shares_it(make, kills, how):
    settles = how in ("cancel", "abort")
    fake, rpc = await started(
        make,
        {
            "prompts": {"*": WAIT_ABORT},
            "on_abort": (
                [{"sleep": 0.5}, {"abort_reply": {}}, {"result": {"status": "aborted"}}]
                if settles
                else IGNORE_ABORT
            ),
        },
        timeout=1,
    )
    _, task = await reading_task(rpc)
    await fake.wait_received("abort")
    began = time.monotonic()
    if how in ("cancel", "second-cancel"):
        task.cancel()
        if how == "second-cancel":
            await asyncio.sleep(0.05)
            task.cancel()
        await expect_cancelled(task)
    else:
        if how == "kill_now":
            rpc.kill_now()
        else:
            await asyncio.wait_for(getattr(rpc, how)(), 10)
        with pytest.raises(OmpTurnTimeoutError):
            await asyncio.wait_for(task, 10)
    assert time.monotonic() - began < 1.5  # not the 2 seconds a hung omp gets
    assert kills == [fake.pid]
    assert await wait_dead(fake.pid)
    assert abort_count(fake) == 1
    assert len(fake.sent("prompt_result")) == settles


# ──── One abort owner, both orders ────


async def test_producer_first_then_abort_share_one_abort(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {"*": WAIT_ABORT},
            "on_abort": [
                {"sleep": 0.3},
                {"abort_reply": {}},
                {"result": {"status": "aborted"}},
                {"settled": True},
            ],
        },
    )
    _, task = await reading_task(rpc)
    task.cancel()
    await fake.wait_received("abort")
    await asyncio.wait_for(rpc.abort(), 10)
    await expect_cancelled(task)
    assert abort_count(fake) == 1
    assert kills == [fake.pid]


@pytest.mark.parametrize("how", ["cancel", "aclose"])
async def test_abort_first_then_the_reader_goes_share_one_abort(make, kills, how):
    fake, rpc = await started(
        make,
        {
            "prompts": {"*": WAIT_ABORT},
            "on_abort": [
                {"sleep": 0.3},
                {"abort_reply": {}},
                {"result": {"status": "aborted"}},
                {"settled": True},
            ],
        },
    )
    stream, _ = await first_chunk(rpc)
    aborting = asyncio.create_task(rpc.abort())
    await fake.wait_received("abort")
    if how == "cancel":
        task = asyncio.create_task(stream.__anext__())
        await asyncio.sleep(0.02)
        task.cancel()
        await expect_cancelled(task)
    else:
        assert await asyncio.wait_for(stream.aclose(), 10) is None
    assert await asyncio.wait_for(aborting, 10) is None
    assert abort_count(fake) == 1
    assert kills == [fake.pid]


async def test_a_second_caller_shares_the_first_callers_deadline(make, kills):
    fake, rpc = await started(
        make, {"prompts": {"*": WAIT_ABORT}, "on_abort": IGNORE_ABORT}, cancel_grace_timeout=1.0
    )
    _, task = await reading_task(rpc)
    began = time.monotonic()
    task.cancel()
    await asyncio.sleep(0.5)
    await asyncio.wait_for(rpc.abort(), 10)
    ended = time.monotonic() - began
    await expect_cancelled(task)
    assert ended < 1.0 + 0.4, "the second caller got a deadline of its own"
    assert kills == [fake.pid]
    assert abort_count(fake) == 1


# ──── The cleanup re-raises what came in ────

_AFTER_ABORT = {
    "aborted": [{"abort_reply": {}}, {"result": {"status": "aborted"}}, {"settled": True}],
    "completed": [{"abort_reply": {}}, {"result": {"status": "completed"}}, {"settled": True}],
    "error": [
        {"abort_reply": {}},
        {"result": {"status": "error", "error": {"message": "boom"}}},
        {"settled": True},
    ],
    "exits": [{"exit": 1}],
    "ignores": IGNORE_ABORT,
}


@pytest.mark.parametrize("after_abort", sorted(_AFTER_ABORT))
@pytest.mark.parametrize("how", ["cancel", "aclose"])
async def test_the_cleanup_reraises_the_cancel_or_close(make, after_abort, how):
    _, rpc = await started(
        make,
        {"prompts": {"*": WAIT_ABORT}, "on_abort": _AFTER_ABORT[after_abort]},
        cancel_grace_timeout=0.5,
    )
    stream, _ = await first_chunk(rpc)
    if how == "cancel":
        task = asyncio.create_task(stream.__anext__())
        await asyncio.sleep(0.02)
        task.cancel()
        await expect_cancelled(task)
    else:
        assert await asyncio.wait_for(stream.aclose(), 10) is None


async def test_a_second_cancellation_kills_at_once(make, kills):
    fake, rpc = await started(
        make, {"prompts": {"*": WAIT_ABORT}, "on_abort": IGNORE_ABORT}, cancel_grace_timeout=30
    )
    pid = fake.pid
    _, task = await reading_task(rpc)
    task.cancel()
    await fake.wait_received("abort")
    began = time.monotonic()
    task.cancel()
    await expect_cancelled(task, timeout=5)
    assert time.monotonic() - began < 2
    assert kills == [pid]
    assert await wait_dead(pid)
    assert rpc._active is None


# ──── abort() never raises ────


async def test_abort_returns_when_omp_exits_on_it(make):
    _, rpc = await started(make, {"prompts": {"*": WAIT_ABORT}, "on_abort": [{"exit": 1}]})
    stream, _ = await first_chunk(rpc)
    assert await asyncio.wait_for(rpc.abort(), 10) is None
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)


async def test_a_failed_abort_write_kills_at_once(make, kills, monkeypatch):
    fake, rpc = await started(
        make, {"prompts": {"*": WAIT_ABORT}, "on_abort": IGNORE_ABORT}, cancel_grace_timeout=30
    )
    stream, _ = await first_chunk(rpc)

    def broken(_data):
        raise BrokenPipeError("stdin closed")

    monkeypatch.setattr(rpc._process.stdin, "write", broken)
    began = time.monotonic()
    assert await asyncio.wait_for(rpc.abort(), 10) is None
    assert time.monotonic() - began < 5
    assert kills == [fake.pid]
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)


async def test_a_rejected_settle_check_counts_as_not_settled(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {"*": WAIT_ABORT},
            "on_abort": [{"abort_reply": {}}, {"result": {"status": "aborted", "settled": False}}],
            "get_state": [True] + ["fail"] * 200,
        },
        cancel_grace_timeout=1,
    )
    stream, _ = await first_chunk(rpc)
    assert await asyncio.wait_for(rpc.abort(), 10) is None
    assert kills == [fake.pid]
    assert abort_count(fake) == 1
    assert len(fake.received("get_state")) >= 2
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)


async def test_abort_with_no_active_turn_does_nothing(make):
    fake, rpc = await started(make)
    assert await rpc.abort() is None
    assert await collect(rpc.prompt("go")) == ["ok"]
    assert await rpc.abort() is None  # the turn is finished: no late abort
    assert abort_count(fake) == 0


async def test_a_cancelled_abort_caller_leaves_the_abort_running(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {"*": WAIT_ABORT},
            "on_abort": [
                {"sleep": 0.3},
                {"abort_reply": {}},
                {"result": {"status": "aborted"}},
                {"settled": True},
            ],
        },
    )
    _, task = await reading_task(rpc)
    caller = asyncio.create_task(rpc.abort())
    await fake.wait_received("abort")
    caller.cancel()
    await expect_cancelled(caller)
    with pytest.raises(OmpTurnAbortedError):
        await asyncio.wait_for(task, 10)
    assert kills == [fake.pid]
    assert abort_count(fake) == 1


# ──── A prompt that was never written ────


@pytest.mark.parametrize("how", ["cancel", "abort"])
async def test_a_prompt_blocked_on_the_write_lock_is_never_written(make, kills, how):
    fake, rpc = await started(make)
    await rpc._write_lock.acquire()
    try:
        stream = rpc.prompt("go")
        task = asyncio.create_task(collect(stream))
        await asyncio.sleep(0.1)
        if how == "cancel":
            task.cancel()
            await expect_cancelled(task)
        else:
            await asyncio.wait_for(rpc.abort(), 5)
    finally:
        rpc._write_lock.release()
    if how == "abort":
        with pytest.raises(OmpTurnAbortedError):
            await asyncio.wait_for(task, 5)
    assert fake.received("prompt") == []
    assert fake.received("abort") == []
    assert kills == []
    assert await collect(rpc.prompt("next")) == ["ok"]


async def test_a_prompt_still_blocked_at_the_turn_deadline_kills_omp(make, kills):
    """Whatever holds the lock is stuck on omp: an abort could not be written either."""
    fake, rpc = await started(make, timeout=1)
    await rpc._write_lock.acquire()
    try:
        began = time.monotonic()
        task = asyncio.create_task(collect(rpc.prompt("go")))
        await asyncio.sleep(1.2)
        assert kills == [fake.pid]
    finally:
        rpc._write_lock.release()
    with pytest.raises(OmpTurnTimeoutError):
        await asyncio.wait_for(task, 5)
    assert time.monotonic() - began < 2
    assert fake.received("prompt") == fake.received("abort") == []


async def test_a_prompt_write_stuck_at_the_turn_deadline_kills_omp(make, kills):
    fake, rpc = await started(make, timeout=1)
    os.kill(fake.pid, signal.SIGSTOP)  # omp stops reading: the line never gets out whole
    began = time.monotonic()
    with pytest.raises(OmpTurnTimeoutError):
        await asyncio.wait_for(collect(rpc.prompt("x" * 5_000_000)), 10)
    assert time.monotonic() - began < 2
    assert kills == [fake.pid]
    assert abort_count(fake) == 0


# ──── Requests ────


async def test_a_request_with_no_time_left_times_out_at_once(make):
    fake, rpc = await started(make)
    before = len(fake.received())
    with pytest.raises(OmpCommandTimeoutError):
        await rpc.request({"type": "get_state"}, timeout=0)
    assert len(fake.received()) == before


async def test_a_missing_prompt_reply_ends_at_the_turn_deadline(make):
    _, rpc = await started(
        make, {"prompts": {"*": [{"hang": True}]}, "on_abort": IGNORE_ABORT}, timeout=1
    )
    with pytest.raises(OmpTurnTimeoutError):
        await collect(rpc.prompt("go"))


async def test_a_reply_after_its_request_timed_out_is_dropped(make):
    fake, rpc = await started(make, {"get_state": [True, {"settled": True, "delay": 0.5}]})
    with pytest.raises(OmpCommandTimeoutError):
        await rpc.request({"type": "get_state"}, timeout=0.1)
    assert await collect(rpc.prompt("go")) == ["ok"]
    await fake.wait_sent("response", count=3)  # open_session, get_state, the late one ...
    assert rpc.is_running


# ──── The settle check after an abort ────


async def test_the_settle_check_runs_as_soon_as_the_abort_and_result_are_in(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {"*": WAIT_ABORT},
            "on_abort": [{"abort_reply": {}}, {"result": {"status": "aborted", "settled": False}}],
        },
        cancel_grace_timeout=10,
    )
    stream, _ = await first_chunk(rpc)
    began = time.monotonic()
    await asyncio.wait_for(rpc.abort(), 10)
    assert time.monotonic() - began < 2
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)
    assert kills == [fake.pid]
    assert abort_count(fake) == 1
    assert len(fake.received("get_state")) == 2  # startup, then the settle check


async def test_the_settle_check_asks_again_until_settled(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {"*": WAIT_ABORT},
            "on_abort": [{"abort_reply": {}}, {"result": {"status": "aborted", "settled": False}}],
            "get_state": [True, False, False, True],
        },
    )
    stream, _ = await first_chunk(rpc)
    await asyncio.wait_for(rpc.abort(), 10)
    assert len(fake.received("get_state")) == 1 + 3
    assert kills == [fake.pid]
    assert abort_count(fake) == 1
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)


async def test_never_settled_after_abort_kills_once_at_the_grace_deadline(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {"*": WAIT_ABORT},
            "on_abort": [{"abort_reply": {}}, {"result": {"status": "aborted", "settled": False}}],
            "get_state": [True] + [False] * 200,
        },
        cancel_grace_timeout=1,
    )
    stream, _ = await first_chunk(rpc)
    began = time.monotonic()
    await asyncio.wait_for(rpc.abort(), 10)
    assert 0.9 < time.monotonic() - began < 3
    assert kills == [fake.pid]
    assert abort_count(fake) == 1
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)


async def test_an_unanswered_settle_check_kills_even_after_omp_settled(make, kills, caplog):
    """omp runs commands one at a time: a prompt sent now would wait behind it."""
    fake, rpc = await started(
        make,
        {
            "prompts": {"go": WAIT_ABORT},
            "on_abort": [
                {"abort_reply": {}},
                {"result": {"status": "aborted", "settled": False}},
                {"sleep": 0.3},
                {"settled": True},
            ],
            "get_state": [True, {"settled": False, "delay": 30}],
        },
        cancel_grace_timeout=1,
    )
    stream, _ = await first_chunk(rpc)
    began = time.monotonic()
    with caplog.at_level("WARNING", logger=omp_module.__name__):
        await asyncio.wait_for(rpc.abort(), 10)
    assert 0.9 < time.monotonic() - began < 3
    assert fake.sent("session_settled")  # the turn ended before the deadline
    assert kills == [fake.pid]
    assert "did not answer" in caplog.text
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)
    assert await wait_dead(fake.pid)


@pytest.mark.parametrize(
    "bad",
    [
        {"raw": "{not json"},
        {"raw": "[1, 2]"},
        {"raw": "\u00ff"},
        {"raw_size": omp_module._STDOUT_LIMIT + 1},
    ],
    ids=["malformed", "not-an-object", "not-utf8", "oversized"],
)
async def test_a_protocol_error_mid_turn_ends_the_turn_and_kills_omp(make, kills, bad):
    fake, rpc = await started(
        make,
        {"prompts": {"go": [{"reply": {}}, {"delta": "ok"}, {"sleep": 0.2}, bad, {"hang": True}]}},
    )
    stream, chunk = await first_chunk(rpc)
    assert chunk == "ok"
    with pytest.raises(OmpProcessLostError) as caught:
        await asyncio.wait_for(collect(stream), 10)
    assert caught.value.accepted is True
    assert kills == [fake.pid]
    assert await wait_dead(fake.pid)
    assert not rpc.is_running


async def test_an_outstanding_settle_check_is_waited_for(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {"go": WAIT_ABORT},
            "on_abort": [
                {"abort_reply": {}},
                {"result": {"status": "aborted", "settled": False}},
                {"sleep": 0.1},
                {"settled": True},
            ],
            "get_state": [True, {"settled": False, "delay": 0.5}],
        },
    )
    stream, _ = await first_chunk(rpc)
    await asyncio.wait_for(rpc.abort(), 10)
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)
    assert kills == [fake.pid]
    answers = [f for f in fake.sent("response") if f["command"] == "get_state"]
    assert len(answers) == 2  # startup's, and the late one before the kill


# ──── The abort's acknowledgement ────


async def test_a_late_abort_reply_is_waited_for_before_the_kill(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {"slow": WAIT_ABORT},
            "on_abort": [
                {"result": {"status": "aborted"}},
                {"settled": True},
                {"sleep": 0.2},
                {"abort_reply": {}},
            ],
        },
    )
    stream, _ = await first_chunk(rpc, "slow")
    task = asyncio.create_task(collect(stream))
    await asyncio.wait_for(rpc.abort(), 10)
    with pytest.raises(OmpTurnAbortedError):
        await asyncio.wait_for(task, 10)
    assert fake.index(is_sent("response", command="abort")) >= 0
    assert kills == [fake.pid]


async def test_a_cancel_in_the_final_wait_is_a_first_cancel(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {"*": WAIT_ABORT},
            "on_abort": [
                {"result": {"status": "aborted"}},
                {"settled": True},
                {"sleep": 0.5},
                {"abort_reply": {}},
            ],
        },
    )
    _, task = await reading_task(rpc)
    aborting = asyncio.create_task(rpc.abort())
    await fake.wait_sent("session_settled")
    await asyncio.sleep(0.1)  # the reader saw the end and now waits for the abort
    task.cancel()
    await expect_cancelled(task)
    await asyncio.wait_for(aborting, 10)
    assert kills == [fake.pid]
    assert abort_count(fake) == 1


async def test_abort_while_the_write_lock_is_held_kills_at_the_grace_deadline(make, kills):
    fake, rpc = await started(
        make, {"prompts": {"*": WAIT_ABORT}}, timeout=30, cancel_grace_timeout=1
    )
    stream, _ = await first_chunk(rpc)
    await rpc._write_lock.acquire()
    try:
        began = time.monotonic()
        await asyncio.wait_for(rpc.abort(), 10)
        assert time.monotonic() - began < 3
    finally:
        rpc._write_lock.release()
    assert kills == [fake.pid]
    assert fake.received("abort") == []
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)


# ──── Ordering ────


async def test_command_output_counts_only_before_an_agent_invoked_reply(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {
                        "batch": [
                            {"frame": {"type": "command_output", "text": "before"}},
                            {"reply": {"data": {"agentInvoked": True}}},
                            {"frame": {"type": "command_output", "text": "after"}},
                            {"delta": "x"},
                            {"result": {"status": "completed"}},
                            {"settled": True},
                        ]
                    }
                ]
            }
        },
    )
    assert await collect(rpc.prompt("/skill:x")) == ["before", "x"]


async def test_background_command_output_before_a_plain_reply_is_dropped(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"frame": {"type": "command_output", "text": "bg"}},
                    {"reply": {}},
                    {"delta": "x"},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ]
            }
        },
    )
    assert await collect(rpc.prompt("go")) == ["x"]


async def test_an_earlier_turns_session_settled_does_not_end_the_next(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "first": [{"reply": {}}, {"delta": "a"}, {"result": {"status": "completed"}}],
                "second": [
                    {"settled": True},
                    {"reply": {}},
                    {"settled": True},
                    {"delta": "b"},
                    {"result": {"status": "completed", "settled": False}},
                    {"settled": True},
                    {"delta": "c"},
                    {"settled": True},
                ],
            }
        },
    )
    assert await collect(rpc.prompt("first")) == ["a"]
    assert await collect(rpc.prompt("second")) == ["b"]


async def test_wake_up_deltas_outside_the_turn_are_not_yielded(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "first": [
                    {"reply": {}},
                    {"delta": "a"},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                    {"sleep": 0.1},
                    {"delta": "idle"},
                ],
                "second": [
                    {"delta": "early"},
                    {"reply": {}},
                    {"delta": "b"},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ],
            }
        },
    )
    assert await collect(rpc.prompt("first")) == ["a"]
    await asyncio.sleep(0.3)
    assert await collect(rpc.prompt("second")) == ["b"]


# ──── Turns ────


async def test_deltas_stream_until_the_matching_prompt_result(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"delta": "a"},
                    {"frame": {"type": "turn_end"}},
                    {"result": {"id": "someone-else", "status": "completed"}},
                    {"delta": "b"},
                    {"frame": {"type": "turn_end"}},
                    {"frame": {"type": "agent_end"}},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ]
            }
        },
    )
    assert await collect(rpc.prompt("go")) == ["a", "b"]


async def test_an_error_result_raises_with_its_message(make):
    error = {"message": "400 fake bad request (x)", "retryable": False}
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"result": {"status": "error", "error": error}},
                    {"settled": True},
                ]
            }
        },
    )
    with pytest.raises(OmpTurnError, match="400 fake bad request") as caught:
        await collect(rpc.prompt("go"))
    assert not isinstance(caught.value, OmpCostCapError)
    assert rpc.is_running


async def test_a_cost_cap_result_raises_a_fixed_client_message(make, caplog):
    error = {"message": "spent $5 of $5 at https://proxy.internal/v1", "code": "cost_cap"}
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"result": {"status": "error", "error": error}},
                    {"settled": True},
                ]
            }
        },
    )
    with caplog.at_level("WARNING", logger=omp_module.logger.name):
        with pytest.raises(OmpCostCapError) as caught:
            await collect(rpc.prompt("go"))
    assert str(caught.value) == "omp stopped at its cost cap"
    assert "proxy.internal" in caplog.text  # the detail stays in the server log


async def test_an_unknown_status_raises(make):
    _, rpc = await started(
        make, {"prompts": {"*": [{"reply": {}}, {"result": {"status": "weird"}}]}}
    )
    with pytest.raises(OmpTurnError, match="weird"):
        await collect(rpc.prompt("go"))


async def test_a_rejected_prompt_raises_a_command_error(make):
    _, rpc = await started(
        make, {"prompts": {"*": [{"reply": {"success": False, "error": "bad prompt"}}]}}
    )
    with pytest.raises(OmpCommandError, match="bad prompt"):
        await collect(rpc.prompt("go"))
    assert rpc.is_running


async def test_an_error_result_not_invoking_the_agent_raises(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {
                        "result": {
                            "status": "error",
                            "agentInvoked": False,
                            "error": {"message": "no model"},
                        }
                    },
                ]
            }
        },
    )
    with pytest.raises(OmpTurnError, match="no model"):
        await collect(rpc.prompt("go"))


async def test_an_abort_we_did_not_send_is_an_error(make):
    fake, rpc = await started(
        make,
        {"prompts": {"*": [{"reply": {}}, {"result": {"status": "aborted"}}, {"settled": True}]}},
    )
    with pytest.raises(OmpTurnAbortedError):
        await collect(rpc.prompt("go"))
    assert abort_count(fake) == 0


# ──── Work after the result ────


async def test_wake_up_runs_after_the_result_are_part_of_the_turn(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"delta": "a"},
                    {"result": {"status": "completed", "settled": False}},
                    {"sleep": 0.3},
                    {"frame": {"type": "agent_start"}},
                    {"delta": "b"},
                    {"frame": {"type": "agent_end"}},
                    {"settled": True},
                ]
            }
        },
    )
    began = time.monotonic()
    assert await collect(rpc.prompt("go")) == ["a", "b"]
    assert time.monotonic() - began >= 0.3


@pytest.mark.parametrize(
    ("events", "pieces"),
    [*MESSAGES.values(), ([START, RESTART, "cut o", RESTART, "whole"], ["cut o", "\n\nwhole"])],
    ids=[*MESSAGES, "restarted"],
)
async def test_a_blank_line_separates_the_agents_messages(make, events, pieces):
    said = [{"frame": frame} for frame in frames(events)]
    end = [{"result": {"status": "completed"}}, {"settled": True}]
    _, rpc = await started(make, {"prompts": {"*": [{"reply": {}}, *said, *end]}})
    yielded = await collect(rpc.prompt("go"))
    assert yielded == pieces
    assert new_messages(yielded) == [p for p in pieces if p.startswith("\n\n")]


async def test_a_blank_line_precedes_a_wake_up_runs_message(make):
    result = {"result": {"status": "completed", "settled": False}}
    first, later = ([{"frame": frame} for frame in frames([START, text])] for text in "ab")
    script = [{"reply": {}}, *first, result, *later, {"settled": True}]
    _, rpc = await started(make, {"prompts": {"*": script}})
    assert await collect(rpc.prompt("go")) == ["a", "\n\nb"]


async def test_an_unsettled_aborted_result_raises_only_once_settled(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"result": {"status": "aborted", "settled": False}},
                    {"sleep": 0.3},
                    {"settled": True},
                ]
            }
        },
    )
    began = time.monotonic()
    with pytest.raises(OmpTurnAbortedError):
        await collect(rpc.prompt("go"))
    assert time.monotonic() - began >= 0.3


async def test_a_timeout_after_the_result_kills_omp(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"delta": "a"},
                    {"result": {"status": "completed", "settled": False}},
                    {"hang": True},
                ]
            },
            "on_abort": IGNORE_ABORT,
        },
        timeout=1,
    )
    stream = rpc.prompt("go")
    assert await stream.__anext__() == "a"
    with pytest.raises(OmpTurnTimeoutError):
        await stream.__anext__()
    assert kills == [fake.pid]


async def test_an_abort_after_the_result_asks_get_state_before_the_kill(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"delta": "a"},
                    {"result": {"status": "completed", "settled": False}},
                    {"until_abort": True},
                ]
            },
            "on_abort": [{"abort_reply": {}}],
        },
        cancel_grace_timeout=10,
    )
    stream, _ = await first_chunk(rpc)
    await fake.wait_sent("prompt_result")
    await asyncio.sleep(0.05)
    began = time.monotonic()
    await asyncio.wait_for(rpc.abort(), 10)
    assert time.monotonic() - began < 2
    assert kills == [fake.pid]
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)


async def test_an_exit_after_the_result_is_lost_after_acceptance(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"result": {"status": "completed", "settled": False}},
                    {"sleep": 0.1},
                    {"exit": 1},
                ]
            }
        },
    )
    with pytest.raises(OmpProcessLostError) as error:
        await collect(rpc.prompt("go"))
    assert error.value.accepted is True


# ──── Cancel paths ────


async def test_abort_before_admission(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {"*": [{"until_abort": True}]},
            "on_abort": [
                {"reply": {}},
                {"abort_reply": {}},
                {"result": {"status": "aborted"}},
                {"settled": True},
            ],
        },
    )
    task = asyncio.create_task(collect(rpc.prompt("go")))
    await asyncio.sleep(0.2)
    await asyncio.wait_for(rpc.abort(), 10)
    with pytest.raises(OmpTurnAbortedError):
        await asyncio.wait_for(task, 10)
    assert kills == [fake.pid]


async def test_turn_and_grace_deadlines_together_kill_once(make, kills):
    fake, rpc = await started(
        make,
        {"prompts": {"*": WAIT_ABORT}, "on_abort": IGNORE_ABORT},
        timeout=1,
        cancel_grace_timeout=1,
    )
    stream, _ = await first_chunk(rpc)
    await asyncio.wait_for(rpc.abort(), 10)
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)
    assert kills == [fake.pid]


async def test_the_turn_deadline_ends_a_cancels_abort(make, kills):
    fake, rpc = await started(
        make,
        {"prompts": {"*": WAIT_ABORT}, "on_abort": IGNORE_ABORT},
        timeout=1,
        cancel_grace_timeout=30,
    )
    stream, _ = await first_chunk(rpc)
    await asyncio.wait_for(rpc.abort(), 2)
    with pytest.raises(OmpTurnAbortedError):
        await collect(stream)
    assert kills == [fake.pid]
    assert abort_count(fake) == 1


async def test_an_abort_during_a_local_command_kills(make, kills):
    fake, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"frame": {"type": "command_output", "text": "info"}},
                    {"sleep": 0.3},
                    {"reply": {"data": {"agentInvoked": False}}},
                ]
            },
            "on_abort": [{"abort_reply": {}}],
        },
    )
    task = asyncio.create_task(collect(rpc.prompt("/session")))
    await fake.wait_received("prompt")
    await asyncio.wait_for(rpc.abort(), 10)
    with pytest.raises(OmpTurnAbortedError):
        await asyncio.wait_for(task, 10)
    assert kills == [fake.pid]
    assert not rpc.is_running


# ──── Slash commands ────


async def test_a_local_command_returns_its_output_without_a_result(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"frame": {"type": "command_output", "text": "Session: fake"}},
                    {"reply": {"data": {"agentInvoked": False}}},
                ]
            }
        },
    )
    assert await asyncio.wait_for(collect(rpc.prompt("/session")), 5) == ["Session: fake"]


async def test_an_agent_command_streams_until_its_result(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {"data": {"agentInvoked": True}}},
                    {"delta": "x"},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ]
            }
        },
    )
    assert await collect(rpc.prompt("/review")) == ["x"]


# ──── Extension UI ────


@pytest.mark.parametrize("method", ["select", "confirm", "input", "editor", "form", "ask"])
async def test_blocking_extension_ui_requests_are_cancelled(make, method):
    fake, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"frame": {"type": "extension_ui_request", "id": "ui-1", "method": method}},
                    {"wait": {"type": "extension_ui_response", "id": "ui-1"}},
                    {"delta": "denied"},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ]
            }
        },
    )
    assert await collect(rpc.prompt("go")) == ["denied"]
    assert fake.received("extension_ui_response") == [
        {"type": "extension_ui_response", "id": "ui-1", "cancelled": True}
    ]


async def test_set_widget_gets_no_reply(make):
    fake, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"frame": {"type": "extension_ui_request", "id": "w-1", "method": "setWidget"}},
                    {"delta": "x"},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ]
            }
        },
    )
    assert await collect(rpc.prompt("go")) == ["x"]
    assert fake.received("extension_ui_response") == []


async def test_extension_ui_during_the_exit_drain_does_not_stop_the_reader(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {
                        "batch": [
                            {"reply": {}},
                            {
                                "frame": {
                                    "type": "extension_ui_request",
                                    "id": "ui-9",
                                    "method": "select",
                                }
                            },
                            {"delta": "after"},
                            {"result": {"status": "completed"}},
                        ]
                    },
                    {"exit": 0},
                ]
            }
        },
    )
    assert await collect(rpc.prompt("go")) == ["after"]


async def test_a_failed_extension_ui_reply_write_is_ignored(make, monkeypatch):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"frame": {"type": "extension_ui_request", "id": "ui-3", "method": "confirm"}},
                    {"delta": "after"},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ]
            }
        },
    )
    real = rpc._write_payload

    async def failing(payload):
        if payload.get("type") == "extension_ui_response":
            raise OmpRpcError("omp RPC process is not running")
        await real(payload)

    monkeypatch.setattr(rpc, "_write_payload", failing)
    assert await collect(rpc.prompt("go")) == ["after"]


# ──── Errors ────


def test_user_facing_errors():
    from a2a_adapter.exceptions import UserFacingError

    assert issubclass(OmpTurnTimeoutError, UserFacingError)
    assert issubclass(OmpCostCapError, UserFacingError)
    assert issubclass(OmpCostCapError, OmpTurnError)
    assert issubclass(OmpTurnTimeoutError, OmpRpcError)
    # Its text comes from omp and the provider (URLs, upstream bodies).
    assert not issubclass(OmpTurnError, UserFacingError)
    assert not issubclass(OmpProcessLostError, UserFacingError)


# ──── Wake-up runs that fail ────


def _wake_up(stop_reason, *, terminal=True, error="wake-up boom"):
    message = {"role": "assistant", "stopReason": stop_reason}
    if stop_reason == "error":
        message["errorMessage"] = error
    frame = {"type": "agent_end", "messages": [{"role": "user"}, message]}
    if terminal is not None:
        frame["isTerminal"] = terminal
    return [{"frame": {"type": "agent_start"}}, {"delta": "w"}, {"frame": frame}]


def _unsettled_turn(*runs):
    return {
        "prompts": {
            "*": [
                {"reply": {}},
                {"delta": "a"},
                {"result": {"status": "completed", "settled": False}},
                *[action for run in runs for action in run],
                {"settled": True},
            ]
        }
    }


@pytest.mark.parametrize("terminal", [True, None])
async def test_a_failed_wake_up_run_fails_the_turn(make, terminal):
    """omp sends no second prompt_result: the wake-up's agent_end is all there is."""
    _, rpc = await started(make, _unsettled_turn(_wake_up("error", terminal=terminal)))
    with pytest.raises(OmpTurnError, match="wake-up boom"):
        await collect(rpc.prompt("go"))
    assert rpc.is_running


async def test_an_aborted_wake_up_run_fails_the_turn(make):
    _, rpc = await started(make, _unsettled_turn(_wake_up("aborted")))
    with pytest.raises(OmpTurnAbortedError):
        await collect(rpc.prompt("go"))


async def test_a_later_successful_wake_up_clears_an_earlier_failure(make):
    _, rpc = await started(make, _unsettled_turn(_wake_up("error"), _wake_up("stop")))
    assert await collect(rpc.prompt("go")) == ["a", "w", "w"]


async def test_a_paused_wake_up_run_does_not_fail_the_turn(make):
    """isTerminal:false is a pause: a continuation follows."""
    _, rpc = await started(
        make, _unsettled_turn(_wake_up("error", terminal=False), _wake_up("stop"))
    )
    assert await collect(rpc.prompt("go")) == ["a", "w", "w"]


async def test_an_agent_end_before_the_result_does_not_decide_the_turn(make):
    """Before prompt_result, the result itself says how the run ended."""
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"delta": "a"},
                    *_wake_up("error")[2:],
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ]
            }
        },
    )
    assert await collect(rpc.prompt("go")) == ["a"]


# ──── Empty output ────


async def test_a_completed_turn_with_no_text_fails(make):
    _, rpc = await started(
        make,
        {"prompts": {"*": [{"reply": {}}, {"result": {"status": "completed"}}, {"settled": True}]}},
    )
    with pytest.raises(OmpTurnError, match="no output"):
        await collect(rpc.prompt("go"))
    assert rpc.is_running


async def test_a_turn_whose_text_came_only_from_a_wake_up_succeeds(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"result": {"status": "completed", "settled": False}},
                    *_wake_up("stop"),
                    {"settled": True},
                ]
            }
        },
    )
    assert await collect(rpc.prompt("go")) == ["w"]


async def test_a_silent_local_command_succeeds(make):
    """A local command such as /compact may print nothing."""
    _, rpc = await started(make, {"prompts": {"*": [{"reply": {"data": {"agentInvoked": False}}}]}})
    assert await asyncio.wait_for(collect(rpc.prompt("/compact")), 5) == []


async def test_an_agent_command_with_only_its_own_output_succeeds(make):
    _, rpc = await started(
        make,
        {
            "prompts": {
                "*": [
                    {"frame": {"type": "command_output", "text": "Retrying."}},
                    {"reply": {"data": {"agentInvoked": True}}},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ]
            }
        },
    )
    assert await collect(rpc.prompt("/retry")) == ["Retrying."]


# ──── A line omp could not parse ────

_PARSE_ERROR = {
    "type": "response",
    "command": "parse",
    "success": False,
    "error": "Failed to parse command: line is over the 67108864-byte cap",
}


async def test_a_prompt_omp_cannot_parse_fails_fast(make, kills):
    """An oversized line gets an id-less parse error, then nothing."""
    _, rpc = await started(
        make,
        {
            "prompts": {
                "big": [{"frame": _PARSE_ERROR}, {"hang": True}],
                "*": [{"reply": {}}, {"delta": "ok"}, {"result": {"status": "completed"}}],
            }
        },
        timeout=30,
    )
    began = time.monotonic()
    with pytest.raises(OmpCommandError, match="byte cap"):
        await asyncio.wait_for(collect(rpc.prompt("big")), 10)
    assert time.monotonic() - began < 5
    assert kills == []
    assert rpc.is_running


async def test_a_prompt_write_stuck_after_a_parse_error_ends_by_the_turn_deadline(make, kills):
    """The parse error ends the turn (and its timer); the write must still be bounded."""
    fake, rpc = await started(
        make, {"prompts": {"*": [{"frame": _PARSE_ERROR}, {"hang": True}]}}, timeout=1
    )

    async def stuck_drain():
        # Patched after startup: only the prompt's drain gets here. The line
        # is already in the pipe, so the fake still answers with the error.
        await asyncio.Event().wait()  # omp stopped reading

    rpc._process.stdin.drain = stuck_drain
    began = time.monotonic()
    with pytest.raises(OmpCommandError, match="byte cap"):
        await asyncio.wait_for(collect(rpc.prompt("go")), 10)
    assert time.monotonic() - began < 5
    assert kills == [fake.pid]
    assert not rpc.is_running


async def test_a_parse_error_with_no_waiting_prompt_is_ignored(make, caplog):
    _, rpc = await started(make, {"after_ready": [{"frame": _PARSE_ERROR}]})
    with caplog.at_level("WARNING", logger=omp_module.logger.name):
        assert await collect(rpc.prompt("go")) == ["ok"]
    assert "byte cap" in caplog.text


# ──── Kill or close before omp is spawned ────


async def _start_with_slow_spawn(make, monkeypatch, act):
    """Start an rpc whose spawn waits; run act(rpc) during it; return the start error."""
    fake, rpc = make()
    real = omp_module._spawn_cli
    spawning = asyncio.Event()

    async def slow_spawn(*args, **kwargs):
        spawning.set()
        await asyncio.sleep(0.3)
        return await real(*args, **kwargs)

    monkeypatch.setattr(omp_module, "_spawn_cli", slow_spawn)
    task = asyncio.create_task(rpc.start())
    await spawning.wait()
    await act(rpc)
    with pytest.raises(OmpRpcError) as caught:
        await asyncio.wait_for(task, 10)
    return fake, rpc, caught.value


async def test_kill_now_before_the_spawn_kills_the_spawned_omp(make, monkeypatch, kills):
    async def kill(rpc):
        rpc.kill_now()

    _, rpc, error = await _start_with_slow_spawn(make, monkeypatch, kill)
    assert "killed" in str(error)
    pid = rpc._process.pid  # killed before the fake could write its pid file
    assert kills and kills[0] == pid
    assert rpc._process.returncode is not None  # reaped
    assert not rpc.is_running


async def test_close_before_the_spawn_kills_the_spawned_omp(make, monkeypatch, kills):
    async def close(rpc):
        await asyncio.wait_for(rpc.close(), 5)

    _, rpc, error = await _start_with_slow_spawn(make, monkeypatch, close)
    assert "closing" in str(error)
    assert kills and kills[0] == rpc._process.pid
    assert rpc._process.returncode is not None  # reaped
