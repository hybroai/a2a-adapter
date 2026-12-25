"""Pi 1.10.0 JSONL image input: payloads, model checks, acks, limits and privacy."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from io import BytesIO
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from a2a.types import Message, Part
from PIL import Image

from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations.pi import (
    PiAdapter,
    PiImageInputError,
    PiRpcError,
    PiRpcProcess,
    PiTurnTimeoutError,
)
from a2a_adapter.loader import load_adapter
from a2a_adapter.server import build_agent_card
from tests.omp_fake import SETTLED, START, ended, frames, pi_failure
from tests.process_helpers import only_conversation

PI_VERSION = "1.10.0"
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


class QueueReader:
    def __init__(self, limit: int | None = None) -> None:
        self.lines: asyncio.Queue[bytes] = asyncio.Queue()
        self.limit = limit

    async def readline(self) -> bytes:
        line = await self.lines.get()
        if self.limit is not None and len(line) > self.limit:
            raise ValueError("Separator is not found, and chunk exceed the limit")
        return line

    async def read(self, _size: int = -1) -> bytes:
        return await self.lines.get()

    def feed(self, data: bytes) -> None:
        self.lines.put_nowait(data)

    def feed_json(self, value: dict) -> None:
        self.feed((json.dumps(value) + "\n").encode())

    def eof(self) -> None:
        self.lines.put_nowait(b"")


class Process:
    def __init__(self, on_command, stdout_limit: int | None = None) -> None:
        self.on_command = on_command
        self.stdout = QueueReader(stdout_limit)
        self.stderr = QueueReader()
        self.stdin: Any = None
        self.on_prompt: Any = None
        self.on_state: Any = None
        self.commands: list[dict] = []
        self.writes: list[bytes] = []
        self.returncode: int | None = None
        self._exit = asyncio.Event()
        self.pid = 1234

    async def write(self, data: bytes) -> None:
        self.writes.append(data)
        command = json.loads(data)
        self.commands.append(command)
        self.on_command(command, self)

    async def wait(self) -> int:
        await self._exit.wait()
        assert self.returncode is not None
        return self.returncode

    def terminate(self) -> None:
        self.exit(-15)

    def kill(self) -> None:
        self.exit(-9)

    def exit(self, code: int = 1) -> None:
        if self.returncode is not None:
            return
        self.returncode = code
        self.stdout.eof()
        self.stderr.eof()
        self._exit.set()


class Writer:
    def __init__(self, process: Process) -> None:
        self.process = process

    def write(self, data: bytes) -> None:
        asyncio.get_running_loop().create_task(self.process.write(data))

    async def drain(self) -> None:
        await asyncio.sleep(0)


def _rpc(tmp_path, **kwargs) -> PiRpcProcess:
    return PiRpcProcess(
        command=["pi"],
        working_dir=str(tmp_path),
        session_id="session-1",
        session_dir=str(tmp_path / "sessions"),
        timeout=kwargs.pop("timeout", 1),
        startup_timeout=1,
        cancel_grace_timeout=0.2,
        image_mode=True,
        **kwargs,
    )


def _factory(tmp_path, on_command=None, *, states=None, **kwargs):
    models = list(states or [VISION_MODEL])

    def command(command: dict, process: Process) -> None:
        kind = command["type"]
        if kind == "get_state":
            if process.on_state is not None and process.on_state(command, process) is not False:
                return
            process.stdout.feed_json(
                {
                    "id": command["id"],
                    "type": "response",
                    "command": "get_state",
                    "success": True,
                    "data": {
                        "sessionId": "session-1",
                        "model": models.pop(0) if len(models) > 1 else models[0],
                    },
                }
            )
            return
        if kind == "prompt":
            hook = process.on_prompt or on_command
            if hook is not None and hook(command, process) is not False:
                return
            if command.get("images"):
                process.stdout.feed_json(
                    {
                        "id": command["id"],
                        "type": "response",
                        "command": "prompt",
                        "success": True,
                        "data": {"disposition": "started"},
                    }
                )
                process.stdout.feed_json(
                    {
                        "type": "message_start",
                        "message": {
                            "role": "user",
                            "content": [{"type": "image"}] * len(command["images"]),
                        },
                    }
                )
                process.stdout.feed_json(
                    {
                        "type": "message_update",
                        "assistantMessageEvent": {"type": "text_delta", "delta": "seen"},
                    }
                )
            else:
                process.stdout.feed_json(
                    {
                        "id": command["id"],
                        "type": "response",
                        "command": "prompt",
                        "success": True,
                    }
                )
                process.stdout.feed_json(
                    {
                        "type": "message_update",
                        "assistantMessageEvent": {"type": "text_delta", "delta": "plain"},
                    }
                )
            process.stdout.feed_json({"type": "agent_settled"})
            return
        if kind == "abort":
            process.stdout.feed_json(
                {
                    "id": command["id"],
                    "type": "response",
                    "command": "abort",
                    "success": True,
                }
            )
            process.stdout.feed_json({"type": "agent_settled"})

    process = Process(command, stdout_limit=kwargs.get("stdout_limit"))
    process.stdin = Writer(process)
    rpc = _rpc(tmp_path, **kwargs)
    return process, rpc, command


def _adapter(tmp_path, rpc: PiRpcProcess, **kwargs) -> PiAdapter:
    return PiAdapter(
        working_dir=str(tmp_path),
        cli_args=["--no-extensions"],
        session_id="session-1",
        image_input=True,
        _rpc_factory=lambda: rpc,
        **kwargs,
    )


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["-e", "ext.ts"],
        ["--no-extensions", "--extension=ext.ts"],
    ],
)
def test_pi_image_config_requires_disabled_extensions_and_valid_policy(tmp_path, args):
    with pytest.raises(ValueError, match="no-extensions|extension"):
        PiAdapter(working_dir=str(tmp_path), image_input=True, cli_args=args)
    with pytest.raises(ValueError):
        PiAdapter(working_dir=str(tmp_path), image_input=False, image_mime_types=["image/png"])
    configured = load_adapter(
        {
            "adapter": "pi",
            "working_dir": str(tmp_path),
            "image_input": True,
            "image_mime_types": ["image/png"],
            "cli_args": ["--no-extensions"],
        }
    )
    assert list(build_agent_card(configured).default_input_modes) == ["text", "image/png"]


async def test_pi_image_turn_uses_ctx_text_and_keeps_image_bytes(tmp_path):
    process, rpc, _ = _factory(tmp_path)
    adapter = _adapter(tmp_path, rpc)
    a, b = _png("red"), _png("blue")
    ctx = _ctx(
        Part(text="A"),
        Part(raw=a, media_type="image/png"),
        Part(text="B"),
        Part(raw=b, media_type="image/png"),
    )
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ) as spawn:
        assert await adapter.invoke("not trusted", context_id="c", context=ctx) == "seen"
        command = process.commands[-1]
        assert command["message"] == "A\nB"
        assert command["images"] == [
            {"type": "image", "data": base64.b64encode(item).decode(), "mimeType": "image/png"}
            for item in (a, b)
        ]
        assert spawn.await_args.kwargs["limit"] == 128 * 1024 * 1024
        assert await adapter.invoke("plain", context_id="c") == "plain"
        assert "images" not in process.commands[-1]


async def test_pi_pure_image_and_bad_inputs_do_not_start(tmp_path):
    process, rpc, _ = _factory(tmp_path)
    adapter = _adapter(tmp_path, rpc)
    png = _png()
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ) as spawn:
        assert (
            await adapter.invoke(
                "", context_id="c", context=_ctx(Part(raw=png, media_type="image/png"))
            )
            == "seen"
        )
        assert process.commands[-1]["message"] == ""
        assert len(process.commands[-1]["images"]) == 1
        before = len(process.commands)
        for bad in [
            Part(raw=b"", media_type="image/png"),
            Part(raw=b"not-png", media_type="image/png"),
            Part(url="https://example.test/x", media_type="image/png"),
        ]:
            with pytest.raises(UserFacingError):
                await adapter.invoke("text", context_id="c", context=_ctx(Part(text="text"), bad))
        assert len(process.commands) == before
        assert spawn.await_count == 1


async def test_pi_model_check_rejects_text_model_and_recovers(tmp_path):
    process, rpc, _ = _factory(
        tmp_path, states=[VISION_MODEL, VISION_MODEL, TEXT_MODEL, VISION_MODEL]
    )
    adapter = _adapter(tmp_path, rpc)
    png = _png()
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        assert (
            await adapter.invoke(
                "", context_id="c", context=_ctx(Part(raw=png, media_type="image/png"))
            )
            == "seen"
        )
        with pytest.raises(UserFacingError, match="does not support image"):
            await adapter.invoke(
                "", context_id="c", context=_ctx(Part(raw=png, media_type="image/png"))
            )
        assert len([c for c in process.commands if c["type"] == "prompt"]) == 1
        assert (
            await adapter.invoke(
                "", context_id="c", context=_ctx(Part(raw=png, media_type="image/png"))
            )
            == "seen"
        )


async def test_pi_slash_command_and_missing_image_ack(tmp_path):
    process, rpc, _ = _factory(tmp_path)

    def no_events(command, proc):
        # The user message can arrive before the prompt response.
        proc.stdout.feed_json(
            {
                "type": "message_start",
                "message": {"role": "user", "content": []},
            }
        )
        proc.stdout.feed_json(
            {
                "id": command["id"],
                "type": "response",
                "command": "prompt",
                "success": True,
                "data": {"disposition": "started"},
            }
        )
        return True

    process.on_prompt = no_events
    adapter = _adapter(tmp_path, rpc)
    png = _png()
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        with pytest.raises(UserFacingError, match="slash"):
            await adapter.invoke(
                "/new",
                context_id="c",
                context=_ctx(Part(text=" /new"), Part(raw=png, media_type="image/png")),
            )
        assert not process.commands
        with pytest.raises(PiImageInputError, match="did not receive"):
            await adapter.invoke(
                "", context_id="c", context=_ctx(Part(raw=png, media_type="image/png"))
            )
        assert process.returncode is not None


@pytest.mark.parametrize("disposition", ["handled", "queued", None])
async def test_pi_bad_ack_fails_without_waiting_for_settling(tmp_path, disposition):
    process, rpc, _ = _factory(tmp_path)

    def bad_ack(command, proc):
        data = {} if disposition is None else {"disposition": disposition}
        proc.stdout.feed_json(
            {
                "id": command["id"],
                "type": "response",
                "command": "prompt",
                "success": True,
                "data": data,
            }
        )
        return True

    process.on_prompt = bad_ack
    adapter = _adapter(tmp_path, rpc)
    png = _png()
    with (
        patch(
            "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
        ),
        pytest.raises(PiImageInputError),
    ):
        await asyncio.wait_for(
            adapter.invoke("", context_id="c", context=_ctx(Part(raw=png, media_type="image/png"))),
            2,
        )
    assert process.returncode is not None


async def test_pi_image_turn_timeout_is_agent_timeout_and_recovers(tmp_path):
    first, rpc, _ = _factory(tmp_path)
    second, fresh, _ = _factory(tmp_path)

    def silent(command, process):
        if command.get("images"):
            process.stdout.feed_json(
                {
                    "id": command["id"],
                    "type": "response",
                    "command": "prompt",
                    "success": True,
                    "data": {"disposition": "started"},
                }
            )
            process.stdout.feed_json(
                {
                    "type": "message_start",
                    "message": {
                        "role": "user",
                        "content": [{"type": "image"}],
                    },
                }
            )
            return True
        return False

    first.on_prompt = silent
    adapter = _adapter(tmp_path, rpc, timeout=0.05)
    adapter._rpc_factory = iter([rpc, fresh]).__next__
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec",
        AsyncMock(side_effect=[first, second]),
    ):
        with pytest.raises(AgentTimeoutError):
            await adapter.invoke(
                "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
            )
        assert first.returncode is not None
        assert only_conversation(adapter)._rpc is None
        assert await adapter.invoke("after", context_id="c") == "plain"


async def test_pi_rejected_image_prompt_discards_pre_ack_events(tmp_path):
    def reject(command, proc):
        proc.stdout.feed_json(
            {"type": "message_start", "message": {"role": "user", "content": [{"type": "image"}]}}
        )
        proc.stdout.feed_json(
            {
                "type": "message_update",
                "assistantMessageEvent": {"type": "text_delta", "delta": "stale"},
            }
        )
        proc.stdout.feed_json({"type": "agent_settled"})
        proc.stdout.feed_json(
            {"type": "response", "id": command["id"], "success": False, "error": "rejected"}
        )

    first, rpc, _ = _factory(tmp_path, reject)
    second, fresh, _ = _factory(tmp_path)
    adapter = _adapter(tmp_path, rpc)
    adapter._rpc_factory = iter([rpc, fresh]).__next__
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(side_effect=[first, second])
    ):
        async with adapter:
            with pytest.raises(RuntimeError, match="image request failed"):
                await adapter.invoke("", context=_ctx(Part(raw=_png(), media_type="image/png")))
            assert first.returncode is not None
            assert await adapter.invoke("next") == "plain"


@pytest.mark.parametrize("disconnect", [True, False])
async def test_pi_cancel_ends_a_blocked_image_writer(tmp_path, disconnect):
    first, rpc, _ = _factory(tmp_path)
    second, fresh, _ = _factory(tmp_path)
    adapter = _adapter(tmp_path, rpc)
    adapter._rpc_factory = iter([rpc, fresh]).__next__
    ctx = _ctx(Part(raw=_png(), media_type="image/png"))
    blocked = asyncio.Event()
    current: list[str] = []
    original_write = first.stdin.write

    def write(data):
        current[:] = [json.loads(data)["type"]]
        original_write(data)

    async def drain():
        if current and current[0] == "prompt":
            blocked.set()
            await first._exit.wait()
            raise BrokenPipeError

    first.stdin.write = write
    first.stdin.drain = drain
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(side_effect=[first, second])
    ):
        async with asyncio.timeout(3), adapter:
            pending = asyncio.create_task(adapter.invoke("", context=ctx))
            await blocked.wait()
            if disconnect:
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            else:
                await adapter.cancel(context=ctx)
                with pytest.raises(CancelledByAdapterError):
                    await pending
            assert first.returncode is not None
            assert await adapter.invoke("next") == "plain"


async def test_pi_rejected_state_keeps_diagnostic_private(tmp_path, caplog):
    process, rpc, _ = _factory(tmp_path)
    adapter = _adapter(tmp_path, rpc)

    def reject(command, proc):
        if command["id"] == "a2a-1":
            return False
        proc.stdout.feed_json(
            {"type": "response", "id": command["id"], "success": False, "error": "PRIVATE_STATE"}
        )

    process.on_state = reject
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        async with adapter:
            with pytest.raises(UserFacingError, match="verify image") as failure:
                await adapter.invoke("", context=_ctx(Part(raw=_png(), media_type="image/png")))
            assert "PRIVATE_STATE" not in str(failure.value) + caplog.text
            assert not any(c["type"] == "prompt" for c in process.commands)


async def test_pi_cancel_during_image_state_releases_turn_gate(tmp_path):
    process, rpc, _ = _factory(tmp_path)
    entering = asyncio.Event()
    calls = 0

    def block_second_state(command, proc):
        nonlocal calls
        calls += 1
        if calls == 1:
            return False
        entering.set()
        return True

    process.on_state = block_second_state
    adapter = _adapter(tmp_path, rpc)
    ctx = _ctx(Part(raw=_png(), media_type="image/png"), task="cancel-image")
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        task = asyncio.create_task(adapter.invoke("", context_id="c", context=ctx))
        await asyncio.wait_for(entering.wait(), 2)
        await adapter.cancel(context=ctx)
        with pytest.raises(CancelledByAdapterError):
            await asyncio.wait_for(task, 2)
        assert [c["type"] for c in process.commands if c["type"] == "prompt"] == []
        assert await asyncio.wait_for(adapter.invoke("plain", context_id="c"), 2) == "plain"


async def test_pi_missing_user_event_before_output_fails(tmp_path):
    process, rpc, _ = _factory(tmp_path)

    def skip_user(command, proc):
        proc.stdout.feed_json(
            {
                "id": command["id"],
                "type": "response",
                "command": "prompt",
                "success": True,
                "data": {"disposition": "started"},
            }
        )
        proc.stdout.feed_json(
            {
                "type": "message_update",
                "assistantMessageEvent": {"type": "text_delta", "delta": "forged"},
            }
        )
        return True

    process.on_prompt = skip_user
    adapter = _adapter(tmp_path, rpc)
    with (
        patch(
            "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
        ),
        pytest.raises(PiImageInputError),
    ):
        await adapter.invoke(
            "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
        )
    assert process.returncode is not None


async def test_pi_frame_limit_is_atomic_and_next_turn_works(tmp_path):
    process, rpc, command = _factory(tmp_path)
    adapter = _adapter(tmp_path, rpc)
    rpc.max_input_bytes = 120
    png = _png()
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        with pytest.raises(PiImageInputError, match="exceeds"):
            await adapter.invoke(
                "", context_id="c", context=_ctx(Part(raw=png, media_type="image/png"))
            )
        assert [c["type"] for c in process.commands if c["type"] == "prompt"] == []
        assert await adapter.invoke("plain", context_id="c") == "plain"


async def test_pi_frame_limit_counts_id_unicode_and_base64_padding(tmp_path):
    _, rpc, _ = _factory(tmp_path)
    noop = Process(lambda *_: None)
    noop.stdin = Writer(noop)
    rpc._process = noop
    payload = {
        "type": "prompt",
        "id": "a2a-9",
        "message": '中文 "quote"\n',
        "images": [{"type": "image", "data": "YQ==", "mimeType": "image/png"}],
    }
    encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode()
    with pytest.raises(PiImageInputError, match="exceeds"):
        await rpc._write_payload(payload, max_bytes=len(encoded) - 2)
    assert noop.writes == []
    await rpc._write_payload(payload, max_bytes=len(encoded) - 1)
    await asyncio.sleep(0)
    assert noop.writes == [encoded]
    larger_id = {**payload, "id": "a2a-10"}
    with pytest.raises(PiImageInputError, match="exceeds"):
        await rpc._write_payload(larger_id, max_bytes=len(encoded) - 1)


async def test_pi_image_get_state_timeout_closes_process(tmp_path):
    process, rpc, _ = _factory(tmp_path)

    def delay(command, proc):
        if command["id"] == "a2a-1":
            return False

        async def respond():
            await asyncio.sleep(1)
            proc.stdout.feed_json(
                {
                    "id": command["id"],
                    "type": "response",
                    "command": "get_state",
                    "success": True,
                    "data": {"sessionId": "session-1", "model": VISION_MODEL},
                }
            )

        asyncio.get_running_loop().create_task(respond())
        return True

    process.on_state = delay
    adapter = _adapter(tmp_path, rpc, timeout=0.1)
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        with pytest.raises(AgentTimeoutError):
            await adapter.invoke(
                "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
            )
    assert process.returncode is not None
    assert [c["type"] for c in process.commands if c["type"] == "prompt"] == []


async def test_image_model_check_bounds_blocked_drain(tmp_path):
    process, rpc, _ = _factory(tmp_path)
    adapter = _adapter(tmp_path, rpc, timeout=0.1)
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        await adapter._enter("c")._ensure_started()
        process.stdin.drain = asyncio.Event().wait
        async with asyncio.timeout(2):
            with pytest.raises(AgentTimeoutError):
                await adapter.invoke(
                    "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
                )
    assert process.returncode is not None
    assert not any(c["type"] == "prompt" for c in process.commands)


async def test_pi_expiry_immediately_before_write(tmp_path, monkeypatch):
    process, rpc, _ = _factory(tmp_path)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 1
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        await rpc.start()
        with monkeypatch.context() as clock:

            def expire():
                clock.setattr(loop, "time", lambda: deadline + 1)

            with pytest.raises(TimeoutError):
                await rpc._write_payload({"type": "prompt"}, before_write=expire, deadline=deadline)
        await rpc.close()
    assert not any(c["type"] == "prompt" for c in process.commands)


async def test_pi_cancel_during_get_state_sends_no_prompt_and_next_turn_works(tmp_path):
    release = asyncio.Event()
    process, rpc, _ = _factory(tmp_path)

    def delayed_state(command, proc):
        if command["id"] == "a2a-1":
            return False

        async def respond():
            await release.wait()
            proc.stdout.feed_json(
                {
                    "id": command["id"],
                    "type": "response",
                    "command": "get_state",
                    "success": True,
                    "data": {"sessionId": "session-1", "model": VISION_MODEL},
                }
            )

        asyncio.get_running_loop().create_task(respond())
        return True

    process.on_state = delayed_state
    adapter = _adapter(tmp_path, rpc)
    png = _png()
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        task = asyncio.create_task(
            adapter.invoke(
                "",
                context_id="c",
                context=_ctx(Part(raw=png, media_type="image/png"), task="cancel-me"),
            )
        )
        await asyncio.sleep(0.05)
        await adapter.cancel(context=_ctx(task="cancel-me"))
        release.set()
        with pytest.raises(CancelledByAdapterError):
            await asyncio.wait_for(task, 2)
        assert [c["type"] for c in process.commands if c["type"] == "prompt"] == []
        assert await adapter.invoke("after", context_id="c") == "plain"


async def test_pi_stderr_is_not_reused_on_later_plain_crash(tmp_path, caplog):
    marker = "PI-IMAGE-STDERR-SENTINEL"
    process, rpc, command = _factory(tmp_path)

    def on_prompt(cmd, proc):
        proc.stderr.feed(marker.encode())
        if cmd.get("images"):
            return False
        proc.exit(1)
        return True

    process.on_prompt = on_prompt
    adapter = _adapter(tmp_path, rpc)
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        assert (
            await adapter.invoke(
                "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
            )
            == "seen"
        )
        await asyncio.sleep(0.01)
        with caplog.at_level(logging.DEBUG), pytest.raises(PiRpcError) as error:
            await adapter.stream("plain", context_id="c").__anext__()
        assert marker not in str(error.value) + caplog.text


@pytest.mark.parametrize("image", [True, False], ids=["image-turn", "text-turn"])
async def test_a_failed_model_is_seen_without_its_detail_in_image_mode(tmp_path, caplog, image):
    marker = "PI-PRIVATE-DETAIL"
    process, rpc, command = _factory(tmp_path)
    failing = [START, "Look", ended("toolUse"), *pi_failure(marker), SETTLED]
    saved = [*pi_failure(marker, retry=True), START, "seen", ended("stop"), SETTLED]
    turns = [failing, saved]

    def on_prompt(cmd, proc):
        reply = {"id": cmd["id"], "type": "response", "command": "prompt", "success": True}
        content = [{"type": "image"}] * len(cmd.get("images", []))
        user = {"type": "message_start", "message": {"role": "user", "content": content}}
        ack = {**reply, "data": {"disposition": "started"}}
        for frame in [ack, user, *frames(turns.pop(0))]:
            proc.stdout.feed_json(frame)
        return True

    process.on_prompt = on_prompt
    adapter = _adapter(tmp_path, rpc)
    part = Part(raw=_png(), media_type="image/png") if image else Part(text="go")

    async def run() -> str:
        return await adapter.invoke("go", context_id="c", context=_ctx(part))

    with (
        patch(
            "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
        ),
        caplog.at_level(logging.DEBUG),
    ):
        with pytest.raises(RuntimeError) as error:
            await run()
        assert await run() == "seen"
    assert marker not in str(error.value) + caplog.text


async def test_pi_reader_limit_rejects_oversized_echo_and_recovers(tmp_path, caplog):
    limit = 2048
    process, rpc, command = _factory(tmp_path, stdout_limit=limit)

    def on_prompt(cmd, proc):
        if cmd.get("images"):
            proc.stdout.feed_json(
                {
                    "id": cmd["id"],
                    "type": "response",
                    "command": "prompt",
                    "success": True,
                    "data": {"disposition": "started"},
                }
            )
            proc.stdout.feed((b'{"type":"message_start","x":"' + b"x" * (limit + 10) + b'"}\n'))
            return True
        return False

    process.on_prompt = on_prompt
    adapter = _adapter(tmp_path, rpc)
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        with caplog.at_level(logging.DEBUG), pytest.raises(RuntimeError):
            await adapter.invoke(
                "", context_id="c", context=_ctx(Part(raw=_png(), media_type="image/png"))
            )
        assert process.returncode is not None
        assert "x" * 100 not in caplog.text


async def test_image_deadline_and_close_join_one_reaper(tmp_path, monkeypatch):
    process, rpc, _ = _factory(tmp_path)
    adapter = _adapter(tmp_path, rpc, timeout=0.2)
    entered, release = asyncio.Event(), asyncio.Event()
    terminate = rpc._terminate_process
    calls = 0

    async def blocked_terminate():
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        await terminate()

    monkeypatch.setattr(rpc, "_terminate_process", blocked_terminate)
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        async with asyncio.timeout(3):
            stream = adapter.stream("", context=_ctx(Part(raw=_png(), media_type="image/png")))
            assert await anext(stream) == "seen"
            await entered.wait()  # timer fires while the caller is paused at yield
            closing = asyncio.create_task(adapter.close())
            resume = asyncio.create_task(anext(stream))
            try:
                done, _ = await asyncio.wait({closing, resume}, timeout=0.05)
                assert not done
            finally:
                release.set()
            await closing
            with pytest.raises(AgentTimeoutError):
                await resume
            assert calls == 1 and process.returncode is not None


async def test_pi_paused_stream_can_close_and_release(tmp_path):
    process, rpc, _ = _factory(tmp_path)
    adapter = _adapter(tmp_path, rpc)
    png = _png()
    with patch(
        "a2a_adapter.integrations.pi.create_subprocess_exec", AsyncMock(return_value=process)
    ):
        stream = adapter.stream(
            "", context_id="c", context=_ctx(Part(raw=png, media_type="image/png"))
        )
        assert await anext(stream) == "seen"
        await asyncio.wait_for(adapter.close(), 2)
        assert process.returncode is not None
        await stream.aclose()
        await adapter.close()
        assert not only_conversation(adapter)._active_task_id


def test_pi_timeout_exception_is_safe():
    assert issubclass(PiTurnTimeoutError, UserFacingError)
    assert issubclass(AgentTimeoutError, TimeoutError)
