"""omp 19.4.1/19.6.1 RPC v1 image input: payloads, model checks, limits and privacy."""

from __future__ import annotations

import asyncio
import base64
import logging
from io import BytesIO
from typing import Any

import httpx
import pytest
from a2a.types import Message, Part
from PIL import Image

from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations.omp import (
    OmpAdapter,
    OmpImageInputError,
    OmpRpcError,
    OmpRpcProcess,
    OmpTurnTimeoutError,
)
from a2a_adapter.loader import load_adapter
from a2a_adapter.server import build_agent_card, to_a2a
from tests.omp_fake import FakeOmp
from tests.process_helpers import only_conversation, wait_dead

OMP_VERSIONS = ("19.4.1", "19.6.1")
VISION_MODEL = {"provider": "p", "id": "vision", "input": ["text", "image"]}
TEXT_MODEL = {"provider": "p", "id": "text", "input": ["text"]}


def _png(color: str = "red") -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (2, 3), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _ctx(*parts: Part, task: str = "task") -> Any:
    message = Message(parts=parts)

    class Context:
        task_id = task

        def __init__(self) -> None:
            self.message = message

        def get_user_input(self) -> str:
            return "\n".join(part.text for part in message.parts if part.HasField("text"))

    return Context()


async def _collect(stream):
    return [chunk async for chunk in stream]


@pytest.fixture
async def make(tmp_path):
    fakes: list[FakeOmp] = []
    adapters: list[OmpAdapter] = []
    counter = 0

    def factory(
        scenario: dict | None = None,
        *,
        max_input_bytes: int | None = None,
        image_input: bool = True,
        cli_args: list[str] | None = None,
    ):
        nonlocal counter
        counter += 1
        fake = FakeOmp(tmp_path / f"fake-{counter}", scenario or {})
        fakes.append(fake)

        def create_rpc() -> OmpRpcProcess:
            options = {}
            if max_input_bytes is not None:
                options["max_input_bytes"] = max_input_bytes
            return OmpRpcProcess(
                command=fake.command,
                cli_args=["--no-extensions"],
                working_dir=str(tmp_path),
                session_dir=str(tmp_path / f"sessions-{counter}"),
                env_vars=fake.env,
                timeout=5,
                startup_timeout=5,
                cancel_grace_timeout=1,
                image_mode=image_input,
                **options,
            )

        adapter = OmpAdapter(
            working_dir=str(tmp_path),
            session_dir=str(tmp_path / f"sessions-{counter}"),
            cli_args=cli_args if cli_args is not None else ["--no-extensions"],
            image_input=image_input,
            timeout=5,
            startup_timeout=5,
            cancel_grace_timeout=1,
            _rpc_factory=create_rpc,
        )
        adapters.append(adapter)
        return fake, adapter

    yield factory
    for adapter in adapters:
        await asyncio.wait_for(adapter.close(), 5)
    for fake in fakes:
        fake.kill_all()


def _image_prompt_actions(*, stderr: str | None = None) -> list[dict]:
    actions: list[dict] = [{"reply": {}}]
    if stderr is not None:
        actions.append({"stderr": stderr})
    actions.extend([{"delta": "seen"}, {"result": {"status": "completed"}}, {"settled": True}])
    return actions


def test_omp_image_config_and_card(tmp_path):
    with pytest.raises(ValueError, match="no-extensions"):
        OmpAdapter(working_dir=str(tmp_path), image_input=True)
    for extra in (
        ["-e", "ext"],
        ["--no-extensions", "--hook", "hook.js"],
        ["--no-extensions", "--trusted-extension", "x"],
    ):
        with pytest.raises(ValueError):
            OmpAdapter(working_dir=str(tmp_path), image_input=True, cli_args=extra)
    with pytest.raises(ValueError):
        OmpAdapter(working_dir=str(tmp_path), image_mime_types=["image/png"])
    configured = load_adapter(
        {
            "adapter": "omp",
            "working_dir": str(tmp_path),
            "image_input": True,
            "image_mime_types": ["image/jpeg", "image/png"],
            "cli_args": ["--no-extensions"],
        }
    )
    assert list(build_agent_card(configured).default_input_modes) == [
        "text",
        "image/png",
        "image/jpeg",
    ]


@pytest.mark.parametrize("version", OMP_VERSIONS)
async def test_omp_image_turn_payload_and_plain_text_after(make, version):
    scenario = {
        "prompts": {
            "A\nB": _image_prompt_actions(),
            "": _image_prompt_actions(),
            "plain": [
                {"reply": {}},
                {"delta": "plain"},
                {"result": {"status": "completed"}},
                {"settled": True},
            ],
        }
    }
    fake, adapter = make(scenario)
    a, b = _png("red"), _png("blue")
    ctx = _ctx(
        Part(text="A"),
        Part(raw=a, media_type="image/png"),
        Part(text="B"),
        Part(raw=b, media_type="image/png"),
    )
    assert await adapter.invoke("ignored fallback", context_id="c", context=ctx) == "seen"
    prompt = fake.received("prompt")[-1]
    assert prompt["message"] == "A\nB"
    assert prompt["images"] == [
        {"type": "image", "data": base64.b64encode(item).decode(), "mimeType": "image/png"}
        for item in (a, b)
    ]
    assert (
        await adapter.invoke(
            "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
        )
        == "seen"
    )
    assert len(fake.received("prompt")[-1]["images"]) == 1
    assert fake.received("prompt")[-1]["message"] == ""
    assert await adapter.invoke("plain", context_id="c") == "plain"
    assert "images" not in fake.received("prompt")[-1]
    assert version in OMP_VERSIONS


async def test_omp_bad_inputs_and_slash_never_start_rpc(make):
    fake, adapter = make()
    for part in [
        Part(raw=b"", media_type="image/png"),
        Part(raw=b"bad", media_type="image/png"),
        Part(url="https://example.test/image", media_type="image/png"),
    ]:
        with pytest.raises(UserFacingError):
            await adapter.invoke("text", context_id="c", context=_ctx(Part(text="text"), part))
    assert not fake.pids
    with pytest.raises(UserFacingError, match="slash"):
        await adapter.invoke(
            " /new",
            context_id="c",
            context=_ctx(Part(text=" /new"), Part(raw=_png(), media_type="image/png")),
        )
    assert not fake.pids


async def test_omp_model_check_rejects_and_recovers(make):
    scenario = {
        "get_state": [
            True,
            {"settled": True, "model": TEXT_MODEL},
            {"settled": True, "model": VISION_MODEL},
        ],
        "prompts": {"*": _image_prompt_actions()},
    }
    fake, adapter = make(scenario)
    png = _png()
    with pytest.raises(UserFacingError, match="does not support image"):
        await adapter.invoke(
            "", context_id="c", context=_ctx(Part(raw=png, media_type="image/png"))
        )
    assert fake.received("prompt") == []
    assert (
        await adapter.invoke(
            "", context_id="c", context=_ctx(Part(raw=png, media_type="image/png"))
        )
        == "seen"
    )


async def test_omp_missing_model_capability_is_rejected(make):
    scenario = {
        "get_state": [True, {"settled": True, "model": {"provider": "p", "id": "unknown"}}],
    }
    fake, adapter = make(scenario)
    with pytest.raises(UserFacingError, match="does not support image"):
        await adapter.invoke(
            "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
        )
    assert fake.received("prompt") == []


async def test_omp_get_state_timeout_closes_process_and_next_turn_works(make):
    scenario = {
        "get_state": [True, {"settled": True, "delay": 0.4}],
        "prompts": {
            "plain": [
                {"reply": {}},
                {"delta": "plain"},
                {"result": {"status": "completed"}},
                {"settled": True},
            ]
        },
    }
    fake, adapter = make(scenario)
    adapter.timeout = 0.1
    with pytest.raises(AgentTimeoutError):
        await adapter.invoke(
            "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
        )
    assert fake.received("prompt") == []
    assert await adapter.invoke("plain", context_id="c") == "plain"


async def test_rejected_image_model_check_does_not_echo_rpc_error(make, caplog):
    fake, adapter = make({"get_state": [True, {"error": "PRIVATE_STATE"}]})
    with pytest.raises(UserFacingError, match="verify image") as failure:
        await adapter.invoke("", context=_ctx(Part(raw=_png(), media_type="image/png")))
    assert "PRIVATE_STATE" not in str(failure.value) + caplog.text
    assert not fake.received("prompt")


async def test_omp_agent_invoked_false_fails_image_turn(make):
    scenario = {"prompts": {"*": [{"reply": {"data": {"agentInvoked": False}}}]}}
    fake, adapter = make(scenario)
    with pytest.raises(OmpImageInputError, match="locally"):
        await adapter.invoke(
            "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
        )
    assert fake.received("prompt")[-1]["message"] == ""


async def test_omp_frame_limit_is_atomic_and_next_turn_works(make):
    scenario = {
        "prompts": {
            "plain": [
                {"reply": {}},
                {"delta": "plain"},
                {"result": {"status": "completed"}},
                {"settled": True},
            ]
        }
    }
    fake, adapter = make(scenario, max_input_bytes=120)
    with pytest.raises(OmpImageInputError, match="exceeds"):
        await adapter.invoke(
            "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
        )
    assert fake.received("prompt") == []
    assert await adapter.invoke("plain", context_id="c") == "plain"


async def test_omp_cancel_during_get_state_sends_no_prompt(make):
    scenario = {"get_state": [True, {"settled": True, "delay": 0.4}]}
    fake, adapter = make(scenario)
    task = asyncio.create_task(
        adapter.invoke(
            "",
            context_id="c",
            context=_ctx(Part(raw=_png(), media_type="image/png"), task="cancel"),
        )
    )
    await fake.wait_received("get_state", 2)
    await adapter.cancel(context=_ctx(task="cancel"))
    with pytest.raises(CancelledByAdapterError):
        await asyncio.wait_for(task, 2)
    assert fake.received("prompt") == []


async def test_omp_cancel_during_image_state_releases_turn_gate(make):
    scenario = {
        "get_state": [True, {"settled": True, "delay": 2}],
        "prompts": {
            "plain": [
                {"reply": {}},
                {"delta": "plain"},
                {"result": {"status": "completed"}},
                {"settled": True},
            ]
        },
    }
    fake, adapter = make(scenario)
    ctx = _ctx(Part(raw=_png(), media_type="image/png"), task="cancel-image")
    task = asyncio.create_task(adapter.invoke("", context_id="c", context=ctx))
    await fake.wait_received("get_state", 2)
    await adapter.cancel(context=ctx)
    with pytest.raises(CancelledByAdapterError):
        await asyncio.wait_for(task, 0.5)
    assert fake.received("prompt") == []
    assert await asyncio.wait_for(adapter.invoke("plain", context_id="c"), 2) == "plain"


async def test_omp_cancel_while_prompt_write_is_blocked_sends_no_prompt(make):
    _fake, adapter = make()
    assert await adapter.invoke("warm", context_id="c") == "ok"
    rpc = only_conversation(adapter)._rpc
    assert rpc is not None
    entered, release = asyncio.Event(), asyncio.Event()
    original = rpc._write_prompt

    async def delayed(turn, message, *, images=None, can_send=None):
        if images:
            entered.set()
            await release.wait()
        await original(turn, message, images=images, can_send=can_send)

    rpc._write_prompt = delayed  # type: ignore[method-assign]
    task = asyncio.create_task(
        adapter.invoke(
            "",
            context_id="c",
            context=_ctx(Part(raw=_png(), media_type="image/png"), task="blocked"),
        )
    )
    await asyncio.wait_for(entered.wait(), 2)
    await adapter.cancel(context=_ctx(task="blocked"))
    release.set()
    with pytest.raises(CancelledByAdapterError):
        await asyncio.wait_for(task, 2)
    assert not any(frame.get("images") for frame in _fake.received("prompt"))
    assert await adapter.invoke("after", context_id="c") == "ok"


async def test_omp_stderr_marker_is_not_reused_on_later_plain_crash(make, caplog):
    marker = "OMP-IMAGE-STDERR-SENTINEL"
    scenario = {
        "prompts": {
            "images": _image_prompt_actions(stderr=marker),
            "": _image_prompt_actions(stderr=marker),
            "crash": [{"reply": {}}, {"exit": 3}],
        }
    }
    fake, adapter = make(scenario)
    assert (
        await adapter.invoke(
            "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
        )
        == "seen"
    )
    with caplog.at_level(logging.DEBUG), pytest.raises(OmpRpcError) as error:
        await _collect(adapter.stream("crash", context_id="c"))
    assert marker not in str(error.value) + caplog.text


@pytest.mark.parametrize("settled", [True, False])
async def test_image_cost_cap_redacts_native_detail(make, caplog, settled):
    detail = "PRIVATE_COST_CAP_DIAGNOSTIC"
    result = {
        "status": "error",
        "sessionSettled": settled,
        "error": {"code": "cost_cap", "message": detail},
    }
    _, adapter = make({"prompts": {"*": [{"reply": {}}, {"result": result}, {"settled": True}]}})
    with pytest.raises(UserFacingError, match="cost cap") as error:
        await adapter.invoke("", context=_ctx(Part(raw=_png(), media_type="image/png")))
    assert detail not in caplog.text + str(error.value)


@pytest.mark.parametrize("failure", ["parse", "reply", "warning", "malformed", "status"])
async def test_image_mode_scrubs_omp_diagnostics_on_later_text_turn(make, caplog, failure):
    marker = "PRIVATE_OMP_ECHO"
    parse = {"frame": {"type": "response", "command": "parse", "success": False, "error": marker}}
    actions = {
        "parse": [parse],
        "reply": [{"reply": {"success": False, "error": marker}}],
        "warning": [{"reply": {}}, parse, {"delta": "ok"}, {"result": {}}],
        "malformed": [{"raw": "not-json-" + marker}],
        "status": [{"reply": {}}, {"result": {"status": marker}}],
    }[failure]
    _, adapter = make({"prompts": {"": _image_prompt_actions(), "later": actions}})
    assert (
        await adapter.invoke("", context=_ctx(Part(raw=_png(), media_type="image/png"))) == "seen"
    )
    with caplog.at_level(logging.DEBUG):
        if failure == "warning":
            assert await adapter.invoke("later") == "ok"
            assert "could not parse a command" in caplog.text
        else:
            with pytest.raises(OmpRpcError) as error:
                await adapter.invoke("later")
            assert marker not in str(error.value)
            if failure == "malformed":
                assert "malformed JSONL" in str(error.value)
                assert "line 1 column" not in str(error.value)
    assert marker not in caplog.text


async def test_image_mode_redacts_wakeup_error_on_following_text_turn(make, caplog):
    marker = "PRIVATE_WAKEUP_DIAGNOSTIC"
    scenario = {
        "prompts": {
            "plain": [
                {"reply": {}},
                {"result": {"status": "completed", "settled": False}},
                {
                    "frame": {
                        "type": "agent_end",
                        "isTerminal": True,
                        "messages": [
                            {"role": "user"},
                            {
                                "role": "assistant",
                                "stopReason": "error",
                                "errorMessage": marker,
                            },
                        ],
                    }
                },
                {"settled": True},
            ]
        }
    }
    _, adapter = make(scenario)
    with caplog.at_level(logging.DEBUG), pytest.raises(OmpRpcError) as error:
        await adapter.invoke("plain", context_id="c")
    assert marker not in str(error.value) + caplog.text
    assert "background run failed" in str(error.value)

    body = {
        "jsonrpc": "2.0",
        "id": "1",
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "messageId": "wake",
                "parts": [{"kind": "text", "text": "plain"}],
            }
        },
    }
    app = to_a2a(adapter, expose_error_details=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        response = await client.post("/", json=body)
    assert response.status_code == 200
    assert marker not in response.text
    assert "background run failed" in response.text


async def test_completed_image_turn_cannot_deliver_buffered_text_after_deadline(make, monkeypatch):
    _, adapter = make(
        {
            "prompts": {
                "*": [
                    {"reply": {}},
                    {"delta": "first"},
                    {"delta": "late"},
                    {"result": {"status": "completed"}},
                ]
            }
        }
    )
    stream = adapter.stream("", context=_ctx(Part(raw=_png(), media_type="image/png")))
    assert await anext(stream) == "first"
    rpc = only_conversation(adapter)._rpc
    assert rpc is not None and rpc._active is not None
    async with asyncio.timeout(2):
        while not rpc._active.done:
            await asyncio.sleep(0)
    deadline = rpc._active.deadline
    loop = asyncio.get_running_loop()
    with monkeypatch.context() as patch:
        patch.setattr(loop, "time", lambda: deadline + 1)
        with pytest.raises(AgentTimeoutError):
            await anext(stream)
    assert rpc.is_running


async def test_omp_expired_prompt_never_writes(make):
    fake, adapter = make()
    rpc = await adapter._enter("c")._ensure_started()
    with pytest.raises(OmpTurnTimeoutError):
        await anext(rpc.prompt("test", images=[{"type": "image"}], deadline=0))
    assert not fake.received("prompt")


async def test_omp_paused_image_stream_can_close(make):
    scenario = {
        "prompts": {
            "*": [{"reply": {}}, {"delta": "first"}, {"delta": "second"}, {"until_abort": True}]
        }
    }
    fake, adapter = make(scenario)
    stream = adapter.stream(
        "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
    )
    assert await anext(stream) == "first"
    await asyncio.wait_for(adapter.close(), 2)
    await stream.aclose()
    assert await wait_dead(fake.pid, timeout=2)
    assert not only_conversation(adapter)._active_task_id


async def test_omp_image_turn_timeout_waits_for_its_abort(make):
    """Text that comes after the deadline must not cut the deadline's abort short."""
    fake, adapter = make(
        {
            "prompts": {"*": [{"reply": {}}, {"delta": "seen"}, {"until_abort": True}]},
            "on_abort": [
                {"delta": "late"},
                {"sleep": 0.3},
                {"abort_reply": {}},
                {"result": {"status": "aborted"}},
                {"settled": True},
            ],
        }
    )
    adapter.timeout = 1.5
    with pytest.raises(AgentTimeoutError, match="timed out after 1.5 seconds"):
        await adapter.invoke(
            "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
        )
    assert len(fake.received("abort")) == 1
    assert fake.sent("session_settled")  # omp settled before the kill
    assert await wait_dead(fake.pid, timeout=2)


def test_omp_timeout_exception_is_safe():
    assert issubclass(AgentTimeoutError, TimeoutError)
