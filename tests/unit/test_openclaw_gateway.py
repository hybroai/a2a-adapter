"""OpenClawAdapter: turns run by OpenClaw's Gateway (the default) or with ``local=True``."""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from a2a_adapter.exceptions import CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations.openclaw import OpenClawAdapter
from tests.unit.test_v02_openclaw import _SPAWN, FakeProcess, _ctx, _finished, _ok_output

pytestmark = pytest.mark.asyncio


async def _invoke(output: dict, *, returncode: int = 0, stderr: bytes = b"", **options):
    proc = _finished(json.dumps(output).encode(), stderr, returncode)
    with patch(_SPAWN, AsyncMock(return_value=proc)):
        return await OpenClawAdapter(session_id="s", **options).invoke("hi", context=_ctx("t"))


def _gateway(*payloads: dict, **fields) -> dict:
    return {"runId": "r", "status": "ok", "result": {"payloads": list(payloads)}, **fields}


# ──── Command ────


async def test_turns_run_in_the_gateway_by_default():
    assert "--local" not in OpenClawAdapter()._build_command("hi", "s").args


async def test_local_runs_the_turn_in_the_cli():
    assert "--local" in OpenClawAdapter(local=True)._build_command("hi", "s").args


# ──── Replies ────


async def test_gateway_reply_is_read_from_result():
    assert await _invoke(_gateway({"text": "one"}, {"text": "two"})) == "one\n\ntwo"


async def test_gateway_reply_keeps_media():
    url = "https://cdn.example.com/x.png"
    parts = await _invoke(_gateway({"text": "see"}, {"mediaUrl": url}), media_output=True)
    assert [(part.text, part.url) for part in parts] == [("see", ""), ("", url)]


@pytest.mark.parametrize("local", [False, True])
async def test_reply_after_subagents_follows_the_first_one(local):
    """The agent answered, waited for its subagents, then answered again."""
    first, second = {"text": "waiting"}, {"text": "result"}
    output = {"payloads": [first]} if local else _gateway(first)
    output["followUpPayloads"] = [second]
    assert await _invoke(output, local=local) == "waiting\n\nresult"


@pytest.mark.parametrize("returncode", [0, 1])
@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ({"runId": "r", "status": "error", "summary": "x-detail"}, "x-detail"),
        # The Gateway's summary is only a word; the reason is in the result or the envelope.
        (
            {
                "status": "error",
                "summary": "failed",
                "result": {"payloads": [], "meta": {"error": {"message": "x-detail"}}},
            },
            "x-detail",
        ),
        (_gateway(status="error", summary="aborted", error="x-detail"), "x-detail"),
        (_gateway({"text": "partial"}, error="x-detail"), "x-detail"),
        ({"runId": "r", "status": "timeout"}, "timeout"),
        ({"runId": "r", "status": "timeout", "summary": "aborted"}, "timeout: aborted"),
        ({"runId": "r", "status": "cancelled", "reason": "x"}, "cancelled"),
        ({"runId": "r", "status": "in_flight"}, "in_flight"),
        (_gateway({"text": "partial"}, status="error", summary="x-detail"), "x-detail"),
        (_gateway({"text": "partial"}, status="error"), "error"),
        ({"status": "ok", "result": {"payloads": [], "meta": {"error": "x-detail"}}}, "x-detail"),
        (
            {
                "status": "ok",
                "error": "  ",
                "result": {"payloads": [{"text": "partial"}], "error": "x-detail"},
            },
            "x-detail",
        ),
        (_gateway({"text": "x-detail", "isError": True}), "x-detail"),
        ({"ok": False, "error": {"type": "cli_error", "message": "x-detail"}}, "x-detail"),
    ],
)
async def test_failed_gateway_turn_raises(output, expected, returncode):
    with pytest.raises(RuntimeError, match=expected) as raised:
        await _invoke(output, returncode=returncode)
    assert not isinstance(raised.value, UserFacingError)


# ──── Errors the client can act on ────

# OpenClaw 2026.12.23's own words (src/gateway/transport-error.ts, src/cli/local-state-owner.ts).
_REFUSED = (
    "Gateway not reachable at ws://127.0.0.1:18789 (ECONNREFUSED).\n"
    "Start it with `openclaw gateway run` or check `openclaw gateway status`.\n"
    "Gateway target: ws://127.0.0.1:18789"
)
_GATEWAY_OWNS = (
    "Cannot admit agent --local for agent state in state root /home/me/.openclaw: This operation "
    "requires exclusive offline state ownership. No local mutation was attempted."
)
_LOCAL_OWNS = (
    "Another local OpenClaw command (PID 4242) is using your data. "
    "Wait for it to finish, then try again."
)
_LOST = "gateway closed (1006 abnormal closure (no close frame)): no close reason"


def _failure(message: str) -> dict:
    return {"ok": False, "error": {"type": "cli_error", "message": message}}


async def test_unreachable_gateway_tells_the_client_what_to_do(caplog):
    with pytest.raises(UserFacingError) as raised:
        await _invoke(_failure(_REFUSED), returncode=1)
    message = str(raised.value)
    assert "Gateway" in message and "--local" in message
    assert "127.0.0.1" not in message
    assert "ECONNREFUSED" in caplog.text  # OpenClaw's own words are for the server log


@pytest.mark.parametrize("refusal", [_GATEWAY_OWNS, _LOCAL_OWNS])
async def test_refused_local_run_tells_the_client_what_to_do(refusal):
    with pytest.raises(UserFacingError) as raised:
        await _invoke(_failure(refusal), returncode=1, local=True)
    message = str(raised.value)
    assert "Gateway" in message and "--local" in message
    assert "/home/me" not in message and "4242" not in message


@pytest.mark.parametrize("message", [_LOST, "gateway closed (1008): unauthorized", "model says no"])
async def test_other_failures_stay_generic(message):
    """A turn that may have run, or a Gateway that is up, needs no start."""
    with pytest.raises(RuntimeError) as raised:
        await _invoke(_failure(message), returncode=1)
    assert not isinstance(raised.value, UserFacingError)


@pytest.mark.parametrize("returncode", [0, 1])
@pytest.mark.parametrize(
    "output",
    [
        _gateway({"text": _REFUSED, "isError": True}),
        {"status": "error", "summary": _REFUSED},
        {"status": "ok", "result": {"payloads": [], "meta": {"error": _LOCAL_OWNS}}},
        _failure(f"a tool failed: {_REFUSED}"),
        {"payloads": [{"text": "partial"}], "error": _LOCAL_OWNS},
        # The Gateway accepted the turn and went down while running it.
        {**_failure(_REFUSED), "runId": "r", "origin": "gateway"},
    ],
)
async def test_turn_that_ran_is_not_reported_as_not_started(output, returncode):
    """The agent may have run `openclaw` itself: its output is no reason to send again."""
    with pytest.raises(RuntimeError) as raised:
        await _invoke(output, returncode=returncode)
    assert not isinstance(raised.value, UserFacingError)


# ──── One local run at a time ────


async def _start_two(adapter: OpenClawAdapter, *procs: FakeProcess):
    runs = [
        asyncio.create_task(adapter.invoke(name, context_id=name, context=_ctx(name)))
        for name in ("a", "b")
    ]
    await asyncio.wait_for(procs[0].started.wait(), 2)
    for _ in range(10):
        await asyncio.sleep(0)
    return runs


async def test_local_conversations_wait_for_each_other():
    """OpenClaw refuses a second --local run, so it must not be started."""
    procs = FakeProcess(_ok_output("first")), FakeProcess(_ok_output("second"))
    with patch(_SPAWN, AsyncMock(side_effect=procs)) as spawn:
        runs = await _start_two(OpenClawAdapter(local=True), *procs)
        assert spawn.call_count == 1
        procs[0].finish()
        await asyncio.wait_for(procs[1].started.wait(), 2)
        procs[1].finish()
        assert await asyncio.wait_for(asyncio.gather(*runs), 2) == ["first", "second"]


async def test_gateway_conversations_run_at_the_same_time():
    procs = FakeProcess(_ok_output("first")), FakeProcess(_ok_output("second"))
    with patch(_SPAWN, AsyncMock(side_effect=procs)) as spawn:
        runs = await _start_two(OpenClawAdapter(), *procs)
        assert spawn.call_count == 2
        for proc in procs:
            proc.finish()
        await asyncio.wait_for(asyncio.gather(*runs), 2)


async def test_waiting_local_message_can_be_cancelled():
    adapter = OpenClawAdapter(local=True)
    procs = FakeProcess(_ok_output("first")), FakeProcess(_ok_output("never"))
    with patch(_SPAWN, AsyncMock(side_effect=procs)) as spawn:
        first, waiting = await _start_two(adapter, *procs)
        await adapter.cancel(context=_ctx("b"))
        procs[0].finish()
        assert await asyncio.wait_for(first, 2) == "first"
        with pytest.raises(CancelledByAdapterError):
            await asyncio.wait_for(waiting, 2)
        assert spawn.call_count == 1


# ──── Stopping ────


@pytest.mark.parametrize("how", ["kill_children_now", "close"])
@pytest.mark.parametrize("local", [False, True])
async def test_no_waiting_message_starts_once_the_server_stops(local, how):
    """Ctrl+C ends the running turn, which must not let the next one start."""
    adapter = OpenClawAdapter(local=local)
    procs = FakeProcess(_ok_output("never")), FakeProcess(_ok_output("never"))
    with patch(_SPAWN, AsyncMock(side_effect=procs)) as spawn:
        runs = [
            asyncio.create_task(adapter.invoke("hi", context_id="same", context=_ctx(name)))
            for name in ("a", "b")
        ]
        await asyncio.wait_for(procs[0].started.wait(), 2)
        result = getattr(adapter, how)()
        if result is not None:
            await result
        done = await asyncio.wait_for(asyncio.gather(*runs, return_exceptions=True), 2)
        assert [type(error) for error in done] == [RuntimeError, RuntimeError]
        assert spawn.call_count == 1


@pytest.mark.parametrize("how", ["kill_children_now", "close"])
@pytest.mark.parametrize("local", [False, True])
async def test_message_whose_cli_is_just_starting_is_stopped_too(local, how):
    """Nothing can signal a CLI that is not there yet, so it is stopped once it is."""
    adapter = OpenClawAdapter(local=local)
    proc = FakeProcess(_ok_output("never"))

    async def spawn(*args, **kwargs):
        result = getattr(adapter, how)()
        if result is not None:
            await result
        return proc

    with patch(_SPAWN, spawn):
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(adapter.invoke("hi", context=_ctx("t")), 2)
    assert proc.terminated or proc.killed
    assert proc.stdin_data is None


@pytest.mark.parametrize("local", [False, True])
async def test_only_a_gateway_turn_is_asked_to_stop(local):
    """The CLI must tell the Gateway to stop; a local run is all in the CLI's own processes."""
    adapter = OpenClawAdapter(local=local)
    proc = FakeProcess(_ok_output("never"))
    with patch(_SPAWN, AsyncMock(return_value=proc)):
        run = asyncio.create_task(adapter.invoke("hi", context=_ctx("t")))
        await asyncio.wait_for(proc.started.wait(), 2)
        await adapter.cancel(context=_ctx("t"))
        with pytest.raises(CancelledByAdapterError):
            await asyncio.wait_for(run, 2)
    assert (proc.terminated, proc.killed) == (not local, local)
