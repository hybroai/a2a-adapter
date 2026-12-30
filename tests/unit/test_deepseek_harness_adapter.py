"""Tests for the DeepSeek Harness SDK adapter.

The SDK is not installed in CI, so a fake ``deepseek_harness`` package is
placed in ``sys.modules``. Its ``Session.run`` blocks in a worker thread on a
``threading.Event`` so tests can hold a turn open, like the real runtime.
"""

import asyncio
import base64
import gc
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
import types
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from a2a.types import Message, Part

from a2a_adapter._file_input import FILE_SUFFIXES, prompt_with_files
from a2a_adapter._file_output import OUTPUT_TYPES
from a2a_adapter.base_adapter import default_state_dir
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations.deepseek_harness import DeepSeekHarnessAdapter
from a2a_adapter.loader import load_adapter
from a2a_adapter.server import to_a2a


def _context(task_id: str) -> MagicMock:
    context = MagicMock()
    context.task_id = task_id
    return context


class FakeHarnessError(Exception):
    pass


class FakeTransportClosedError(FakeHarnessError):
    pass


class FakeSdkProtocolError(FakeHarnessError):
    pass


class FakeJsonRpcError(FakeHarnessError):
    def __init__(self, code, message, data=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


class FakeSession:
    def __init__(self, harness: "FakeHarness", session_id: str) -> None:
        self.harness = harness
        self.id = session_id

    def run(self, prompt, *, on_notification=None):
        sdk = self.harness.sdk
        if not self.harness.running or self.harness.exit_code is not None:
            # Like the SDK: Session.run writes to the runtime and never launches it.
            raise FakeTransportClosedError("DeepSeek Harness runtime is not running")
        sdk.run_calls.append((self.id, prompt))
        if sdk.on_run is not None:
            sdk.on_run(prompt)
        notifications = [_resolve(note, self.id) for note in sdk.notifications]
        early = notifications[: sdk.notify_before_gate]
        late = notifications[sdk.notify_before_gate :]
        for note in early:
            if on_notification is not None:
                on_notification(note)
        self.harness.started.set()
        if self.harness.gate is not None:
            self.harness.gate.wait(10)
        for note in late:
            if on_notification is not None:
                on_notification(note)
        if self.harness.closed:
            raise FakeTransportClosedError("DeepSeek Harness runtime closed")
        if sdk.run_error is not None:
            error, sdk.run_error = sdk.run_error, None
            raise error
        sdk.persisted.add(self.id)
        return SimpleNamespace(
            session_id=self.id,
            final_response=sdk.final_response,
            finish_reason=sdk.finish_reason,
            events=list(sdk.events),
            notifications=[],
        )


def _resolve(note, session_id):
    payload = dict(note.payload)
    if payload.get("sessionId") is None:
        payload["sessionId"] = session_id
    return SimpleNamespace(method=note.method, payload=payload)


def _event(event, session_id=None):
    """A session.event notification; session_id None means the running session."""
    return SimpleNamespace(
        method="session.event", payload={"sessionId": session_id, "event": event}
    )


def _assistant(*texts, reasoning=None):
    content = [{"type": "reasoning", "text": reasoning}] if reasoning else []
    content += [{"type": "text", "text": text} for text in texts]
    return _event(
        {
            "type": "assistant/message",
            "data": {"message": {"role": "assistant", "content": content}},
        }
    )


class FakeHarness:
    """Mirrors the SDK's lazy runtime: session calls launch it, close() before launch is a no-op."""

    def __init__(self, sdk: "FakeSdk", **kwargs) -> None:
        self.sdk = sdk
        self.kwargs = kwargs
        self.running = False
        self.launches = 0
        self.closed = False
        self.close_calls = 0
        self.launch_entered = threading.Event()
        self.launch_gate: threading.Event | None = None
        self.exit_code: int | None = None
        # The SDK keeps the child in client._proc until close(), even after it exits.
        self.client = SimpleNamespace(_proc=SimpleNamespace(poll=lambda: self.exit_code))
        self.resume_calls: list[str] = []
        self.start_calls: list[str] = []
        self.handle_threads: list[int] = []
        self.started = threading.Event()
        self.gate: threading.Event | None = sdk.gates.pop(0) if sdk.gates else None

    def start(self) -> None:
        self.launch_entered.set()
        if self.launch_gate is not None:
            self.launch_gate.wait(10)
        if not self.running:
            self.launches += 1
            self.running = True
            self.closed = False

    def resume_session(self, session_id: str) -> FakeSession:
        self.start()
        self.handle_threads.append(threading.get_ident())
        self.resume_calls.append(session_id)
        if session_id not in self.sdk.persisted:
            raise FakeJsonRpcError(-32603, f'session "{session_id}" not found')
        return FakeSession(self, session_id)

    def start_session(self, session_id: str) -> FakeSession:
        self.start()
        self.handle_threads.append(threading.get_ident())
        self.start_calls.append(session_id)
        return FakeSession(self, session_id)

    def die(self) -> None:
        """The child exits on its own; the SDK object still looks started."""
        self.exit_code = -9

    def close(self) -> None:
        self.close_calls += 1
        if not self.running:
            return
        self.running = False
        self.closed = True
        if self.gate is not None:
            self.gate.set()


class FakeSdk:
    def __init__(self) -> None:
        self.harnesses: list[FakeHarness] = []
        self.gates: list[threading.Event] = []
        self.persisted: set[str] = set()
        self.run_calls: list[tuple[str, str | list[dict[str, str]]]] = []
        self.run_error: BaseException | None = None
        self.on_run = None  # called with each prompt while the turn runs
        self.final_response = "hello world"
        self.finish_reason: str | None = "completed"
        self.events: list[dict] = []
        self.notifications: list[SimpleNamespace] = []
        self.notify_before_gate = 0

    def create(self, **kwargs) -> FakeHarness:
        harness = FakeHarness(self, **kwargs)
        self.harnesses.append(harness)
        return harness

    @property
    def harness(self) -> FakeHarness:
        return self.harnesses[-1]


@pytest.fixture
def sdk(monkeypatch) -> FakeSdk:
    fake = FakeSdk()
    package = types.ModuleType("deepseek_harness")
    package.DeepSeekHarness = fake.create
    package.SdkProtocolError = FakeSdkProtocolError
    errors = types.ModuleType("deepseek_harness.errors")
    errors.HarnessError = FakeHarnessError
    errors.TransportClosedError = FakeTransportClosedError
    errors.SdkProtocolError = FakeSdkProtocolError
    errors.JsonRpcError = FakeJsonRpcError
    package.errors = errors
    monkeypatch.setitem(sys.modules, "deepseek_harness", package)
    monkeypatch.setitem(sys.modules, "deepseek_harness.errors", errors)
    return fake


@pytest.fixture
def adapter(tmp_path, sdk):
    instance = DeepSeekHarnessAdapter(
        working_dir=str(tmp_path / "ws"), dsh_home=str(tmp_path / "home")
    )
    yield instance
    instance._executor.shutdown(wait=False, cancel_futures=True)


async def _wait_started(sdk: FakeSdk) -> None:
    for _ in range(500):
        if sdk.harnesses:
            break
        await asyncio.sleep(0.01)
    assert await asyncio.to_thread(sdk.harness.started.wait, 5)


def _image_context(task_id="img", color="red"):
    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", (2, 2), color).save(buffer, "PNG")
    return SimpleNamespace(
        task_id=task_id,
        message=Message(parts=[Part(raw=buffer.getvalue(), media_type="image/png")]),
    )


_VISION = dict(provider="deepseek-official", model="deepseek-flash", image_input=True)


@pytest.fixture
async def vision(tmp_path, sdk):
    async with DeepSeekHarnessAdapter(
        str(tmp_path), dsh_home=str(tmp_path / "home"), **_VISION
    ) as instance:
        yield instance


@pytest.mark.asyncio
class TestImageTurns:
    @pytest.mark.parametrize(
        "override",
        [
            {"model": None},
            {"provider": "other"},
            {"model": "deepseek-v4-pro"},
            {"model": "deepseek-v4-flash"},
            {"profile": "headless"},
            {"patches": ("custom.yml",)},
        ],
    )
    async def test_unsupported_route_not_advertised(self, tmp_path, sdk, override):
        with pytest.raises(ValueError, match="deepseek-flash"):
            DeepSeekHarnessAdapter(str(tmp_path), **(_VISION | override))
        assert not sdk.harnesses

    async def test_loader_and_resumed_order(self, tmp_path, sdk):
        config = dict(
            adapter="deepseek-harness",
            working_dir=str(tmp_path),
            dsh_home=str(tmp_path / "home"),
            profile="sdk-minimal",
            image_mime_types=["image/png"],
            **_VISION,
        )
        async with load_adapter(config) as instance:
            assert instance.get_metadata().input_modes == ["text", "image/png"]
            a = _image_context()
            b = _image_context(color="blue")
            first, second = a.message.parts[0], b.message.parts[0]
            a.message = Message(parts=[Part(text="A"), first, Part(text="B"), second])
            sdk.persisted.add("a2a-x")
            assert await instance.invoke("ignored", "x", context=a) == "hello world"
            assert sdk.harness.resume_calls == ["a2a-x"]
            assert not sdk.harness.start_calls
            assert sdk.run_calls == [
                (
                    "a2a-x",
                    [
                        {"type": "text", "text": "A"},
                        {
                            "type": "image",
                            "mimeType": "image/png",
                            "data": base64.b64encode(first.raw).decode(),
                        },
                        {"type": "text", "text": "B"},
                        {
                            "type": "image",
                            "mimeType": "image/png",
                            "data": base64.b64encode(second.raw).decode(),
                        },
                    ],
                )
            ]
            sdk.harness.die()
            assert [x async for x in instance.stream("", "x", context=b)] == ["hello world"]
            assert len(sdk.harnesses) == 2
            assert sdk.run_calls[1] == ("a2a-x", [sdk.run_calls[0][1][-1]])
            await instance.invoke("next", "x")
            assert sdk.run_calls[2:] == [("a2a-x", "next")]

    async def test_disabled_or_invalid_never_starts(self, vision, adapter, sdk):
        ctx = _image_context()
        with pytest.raises(UserFacingError, match="not enabled"):
            await adapter.invoke("ignored", context=ctx)
        for bad in (Part(url="https://example.invalid"), Part(raw=b"x", media_type="image/png")):
            ctx = _image_context()
            ctx.message.parts.append(bad)
            with pytest.raises(UserFacingError):
                await anext(vision.stream("", context=ctx))
        assert not sdk.harnesses

    @pytest.mark.parametrize("finish", ["error", "max-tokens", None, "completed"])
    async def test_incomplete_image_result_is_not_success(self, vision, sdk, finish, caplog):
        sdk.final_response = "partial" if finish != "completed" else " "
        sdk.finish_reason = finish
        sdk.events = [{"type": "turn/end", "data": {"reason": {"error": {"message": "secret!"}}}}]
        with pytest.raises(UserFacingError) as exc:
            await vision.invoke("", context=_image_context())
        sdk.notifications = [_assistant("partial")]
        stream = vision.stream("", context=_image_context())
        assert await anext(stream) == "partial"
        with pytest.raises(UserFacingError):
            await anext(stream)
        assert "secret!" not in caplog.text + str(exc.value)
        assert len(sdk.run_calls) == 2

    async def test_accepted_error_not_replayed_or_logged(self, vision, sdk, caplog):
        ctx = _image_context()
        sentinel = base64.b64encode(ctx.message.parts[0].raw).decode()
        sdk.run_error = FakeJsonRpcError(
            -32603, "SDK image prompt requires an attachment store" + sentinel
        )
        with pytest.raises(UserFacingError, match="attachment store") as failure:
            await vision.invoke("", "x", context=ctx)
        assert len(sdk.run_calls) == 1
        sdk.run_error = FakeTransportClosedError("stderr tail: " + sentinel)
        with pytest.raises(RuntimeError) as later:
            await vision.invoke("next", "x")
        assert sentinel not in caplog.text + str(failure.value) + str(later.value)
        assert len(sdk.run_calls) == 2

    async def test_queued_cancel_and_timeout_do_not_kill_active_turn(self, vision, sdk):
        gate = threading.Event()
        sdk.gates = [gate]
        first = asyncio.create_task(vision.invoke("", "a", context=_image_context("a")))
        try:
            await _wait_started(sdk)
            ctx = _image_context("b", "blue")
            queued = asyncio.create_task(vision.invoke("", "b", context=ctx))
            await asyncio.sleep(0)
            await vision.cancel(context=ctx)
            with pytest.raises(CancelledByAdapterError):
                await asyncio.wait_for(queued, 2)
            vision.timeout = 0.05
            with pytest.raises(AgentTimeoutError):
                await vision.invoke("", "b", context=_image_context("c"))
            assert not sdk.harness.closed
            assert len(sdk.run_calls) == 1
        finally:
            gate.set()
            assert await first == "hello world"
        assert not vision._attachment_turns
        assert not vision._cancelled_tasks

    @pytest.mark.parametrize("stop", ["cancel", "close", "aclose", "timeout"])
    async def test_paused_stream_stops_worker(self, vision, sdk, stop):
        sdk.gates = [threading.Event()]
        sdk.notifications = [_assistant("first"), _assistant("late")]
        sdk.notify_before_gate = 1
        if stop == "timeout":
            vision.timeout = 0.3
        ctx = _image_context()
        stream = vision.stream("", "active", context=ctx)
        async with asyncio.timeout(5):
            assert await anext(stream) == "first"
            if stop == "close":
                await vision.close()
                with pytest.raises(RuntimeError, match="closed"):
                    await anext(stream)
            elif stop == "cancel":
                await vision.cancel(context=ctx)
                with pytest.raises(CancelledByAdapterError):
                    await anext(stream)
            elif stop == "timeout":
                assert await asyncio.to_thread(sdk.harness.gate.wait, 2)
                with pytest.raises(AgentTimeoutError):
                    await anext(stream)
            await stream.aclose()
            assert sdk.harness.closed
            assert len(sdk.run_calls) == 1
            if stop != "close":
                assert await vision.invoke("next", "active") == "hello world"

    async def test_cancel_during_decode_prevents_send(self, vision, sdk, monkeypatch):
        started, release = threading.Event(), threading.Event()
        prepare = vision._read_message

        def blocked(context):
            started.set()
            assert release.wait(5)
            return prepare(context)

        monkeypatch.setattr(vision, "_read_message", blocked)
        ctx = _image_context()
        running = asyncio.create_task(vision.invoke("", context=ctx))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            asyncio.get_running_loop().call_soon(release.set)
            await vision.cancel(context=ctx)
        finally:
            release.set()
        with pytest.raises(CancelledByAdapterError):
            await running
        assert not sdk.harnesses

    async def test_caller_cancel_during_image_teardown_waits_for_runtime(
        self, vision, sdk, monkeypatch
    ):
        sdk.gates = [threading.Event()]
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()
        ctx = _image_context()
        async with asyncio.timeout(5):
            running = asyncio.create_task(vision.invoke("", "x", context=ctx))
            await _wait_started(sdk)
            original = sdk.harness.close

            def close():
                entered.set()
                assert release.wait(4)
                original()
                closed.set()

            monkeypatch.setattr(sdk.harness, "close", close)
            cancellation = asyncio.create_task(vision.cancel(context=ctx))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                running.cancel()
                done, _ = await asyncio.wait({cancellation, running}, timeout=0.05)
                assert not done, "caller cancellation detached a still-closing runtime"
            finally:
                release.set()
            await cancellation
            assert closed.is_set()
            with pytest.raises(asyncio.CancelledError):
                await running
            assert await vision.invoke("next", "x") == "hello world"

    async def test_cancel_during_image_resume_cannot_submit_prompt(self, vision, sdk):
        harness = await vision._ensure_harness()
        harness.launch_gate = threading.Event()
        ctx = _image_context()
        running = asyncio.create_task(vision.invoke("", "x", context=ctx))
        try:
            assert await asyncio.to_thread(harness.launch_entered.wait, 2)
            await asyncio.wait_for(vision.cancel(context=ctx), 2)
        finally:
            harness.launch_gate.set()
        with pytest.raises(CancelledByAdapterError):
            await running
        await vision.close()
        assert not harness.running and not sdk.run_calls


SECRET = "private-content-5c1e"
FILES_FAILED = "DeepSeek Harness could not process the attached files."


def _file(data=SECRET.encode(), media_type="text/plain"):
    return Part(raw=data, media_type=media_type, filename="../private-name.txt")


def _file_context(*parts, task_id="file"):
    parts = parts or (Part(text="Read it"), _file())
    return SimpleNamespace(task_id=task_id, message=Message(parts=parts))


class _Received:
    """Reads the files a prompt lists, while the turn runs."""

    def __init__(self, workdir: Path, sdk: FakeSdk) -> None:
        self.workdir = workdir
        self.paths: list[list[str]] = []
        self.contents: list[list[bytes]] = []
        sdk.on_run = self.read

    def read(self, prompt) -> None:
        texts = [prompt] if isinstance(prompt, str) else [b.get("text", "") for b in prompt]
        lines = "\n".join(texts).splitlines()
        self.paths.append([line[2:] for line in lines if ".a2a-files-" in line])
        self.contents.append([Path(path).read_bytes() for path in self.paths[-1]])

    def left(self) -> list[Path]:
        return list(self.workdir.iterdir())


@pytest.fixture
def workdir(tmp_path):
    path = tmp_path / "ws"
    path.mkdir()
    return path


@pytest.fixture
def received(workdir, sdk):
    return _Received(workdir, sdk)


@pytest.fixture
async def files(tmp_path, workdir, sdk):
    async with DeepSeekHarnessAdapter(
        str(workdir), dsh_home=str(tmp_path / "home"), file_input=True
    ) as instance:
        yield instance


@pytest.fixture
async def output(workdir, tmp_path, sdk):
    async with DeepSeekHarnessAdapter(
        str(workdir), dsh_home=str(tmp_path / "home"), file_output=True
    ) as instance:
        yield instance


def _outbox(prompt):
    text = prompt if isinstance(prompt, str) else prompt[-1]["text"]
    return Path(re.search(r"`([^`]*\.a2a-out-[^`]+)`", text).group(1))


class TestFileOutput:
    async def test_config_and_card(self, workdir):
        config = {"adapter": "deepseek-harness", "working_dir": str(workdir)}
        async with load_adapter(config) as off:
            assert off.get_metadata().output_modes == ["text"]
        async with load_adapter(config | {"file_output": True, "model": "any"}) as on:
            assert on.get_metadata().output_modes == ["text", *OUTPUT_TYPES]
            assert on._rejects_attachments and on.get_metadata().streaming
        for bad in ({"file_output": "true"}, {"file_output": True, "working_dir": ""}):
            with pytest.raises(ValueError, match="file_output"):
                load_adapter(config | bad)

    async def test_absolute_outbox_per_turn_and_idle_relaunch(self, output, sdk, workdir):
        def write(prompt):
            (_outbox(prompt) / "report.csv").write_bytes(b"a,b\n1,2\n")

        sdk.on_run = write
        for index in range(2):
            if index:
                sdk.harness.die()
            reply = await output.invoke("Export", "same")
            assert reply == sdk.final_response
            assert reply.files == (
                Part(raw=b"a,b\n1,2\n", filename="report.csv", media_type="text/csv"),
            )
            assert not list(workdir.iterdir())
        assert len(sdk.harnesses) == 2 and len(sdk.run_calls) == 2
        prompts = [p for _, p in sdk.run_calls]
        assert all(p.startswith("Export\n\n") for p in prompts)
        assert len({_outbox(p) for p in prompts}) == 2
        assert all(_outbox(p).parent.parent == workdir for p in prompts)

    async def test_images_and_input_files_with_output(self, sdk, tmp_path, workdir, received):
        image = _image_context().message.parts[0]

        def write(prompt):
            received.read(prompt)
            (_outbox(prompt) / "answer.txt").write_bytes(received.contents[0][0])

        sdk.on_run = write
        async with DeepSeekHarnessAdapter(
            str(workdir),
            dsh_home=str(tmp_path / "home"),
            file_input=True,
            file_output=True,
            **_VISION,
        ) as both:
            ctx = _file_context(Part(text="Convert"), _file(b"data"), image)
            reply = await both.invoke("ignored", context=ctx)
        prompt = sdk.run_calls[0][1]
        assert [b["type"] for b in prompt] == ["text", "image", "text"]
        assert prompt[0]["text"].startswith("Convert\n\n") and "ignored" not in str(prompt)
        assert reply.files[0].raw == b"data" and not received.left()

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_file_only_skipped_and_empty(self, output, sdk, streaming, monkeypatch):
        monkeypatch.setattr("a2a_adapter._file_output.MAX_FILE_BYTES", 2)
        sdk.final_response = ""
        sdk.on_run = lambda p: (_outbox(p) / "ok").write_bytes(b"ok")
        if streaming:
            (file,) = [chunk async for chunk in output.stream("only")]
        else:
            reply = await output.invoke("only")
            assert not reply
            (file,) = reply.files
        assert file.filename == "ok" and file.raw == b"ok"

        sdk.on_run = lambda p: (_outbox(p) / "big").write_bytes(b"big")
        note = "[Not sent: `big` (over 10 MiB)]"
        if streaming:
            assert [c async for c in output.stream("too big")] == [note]
        else:
            assert await output.invoke("too big") == note
        sdk.on_run = None
        with pytest.raises(UserFacingError, match="did not complete"):
            if streaming:
                await anext(output.stream("empty"))
            else:
                await output.invoke("empty")

    async def test_stream_delivers_files_only_after_cleanup(self, output, sdk, workdir):
        def write(prompt):
            folder = _outbox(prompt)
            (folder / "a").write_bytes(b"ok")
            (folder / "sub").mkdir()

        sdk.on_run = write
        gate = threading.Event()
        sdk.gates = [gate]
        sdk.notifications = [_assistant("checking"), _assistant("ready")]
        sdk.final_response = "ready"
        sdk.notify_before_gate = 1
        stream = output.stream("export")
        async with asyncio.timeout(5):
            try:
                assert await anext(stream) == "checking"
                assert list(workdir.glob(".a2a-out-*/files/a"))
            finally:
                gate.set()
            assert await anext(stream) == "\n\nready"
            assert await anext(stream) == "\n\n[Not sent: `sub` (not a regular file)]"
            assert (await anext(stream)).raw == b"ok"
            assert not list(workdir.iterdir())
            assert [x async for x in stream] == []

    @pytest.mark.parametrize("final", ["", " \n", "ready"])
    async def test_skipped_file_note_follows_visible_text(self, output, sdk, final):
        sdk.on_run = lambda p: (_outbox(p) / "sub").mkdir()
        sdk.notifications = [_assistant("checking"), _assistant(final)]
        sdk.final_response = final
        note = "[Not sent: `sub` (not a regular file)]"
        chunks = [chunk async for chunk in output.stream("export")]
        visible = "checking\n\nready" if final.strip() else "checking"
        assert "".join(chunks) == visible + "\n\n" + note
        # invoke() returns only the final answer, not the streamed progress.
        expected = "ready\n\n" + note if final.strip() else note
        assert await output.invoke("export") == expected

    async def test_final_response_after_progress_without_a_final_notification(self, output, sdk):
        sdk.notifications = [_assistant("checking"), _assistant("  ")]
        sdk.final_response = "done"
        assert [chunk async for chunk in output.stream("status")] == ["checking", "\n\ndone"]

    async def test_queued_cancel_cannot_touch_the_active_outbox(self, output, sdk, workdir):
        gate = threading.Event()
        sdk.gates = [gate]
        sdk.on_run = lambda p: (_outbox(p) / "report").write_bytes(b"first")
        first = asyncio.create_task(output.invoke("one", "same"))
        try:
            await _wait_started(sdk)
            ctx = _context("queued")
            queued = asyncio.create_task(output.invoke("two", "same", context=ctx))
            await asyncio.sleep(0)
            await output.cancel(context=ctx)
            with pytest.raises(CancelledByAdapterError):
                await queued
            assert len(list(workdir.glob(".a2a-out-*"))) == 1
            assert not sdk.harness.closed and len(sdk.run_calls) == 1
        finally:
            gate.set()
            reply = await first
        assert reply.files[0].raw == b"first" and not list(workdir.iterdir())

    async def test_no_replay_or_file_after_failure(self, output, sdk, workdir, caplog):
        def write(prompt):
            (_outbox(prompt) / "partial").write_bytes(SECRET.encode())

        sdk.on_run = write
        sdk.notifications = [_assistant("working")]
        for reason in ("max-tokens", "completed", "transport"):
            sdk.finish_reason = reason
            sdk.events = []
            if reason == "completed":
                sdk.events = [{"type": "turn/end", "data": {"reason": {"error": {"code": "x"}}}}]
            if reason == "transport":
                sdk.run_error = FakeTransportClosedError(f"{workdir}/.a2a-out-test {SECRET}")
            seen = []
            with pytest.raises(UserFacingError) as exc:
                async for chunk in output.stream("export", "ctx"):
                    seen.append(chunk)
            assert seen == ["working"] and not list(workdir.iterdir())
            for private in (SECRET, ".a2a-out-", str(workdir)):
                assert private not in str(exc.value) + caplog.text
        assert len(sdk.run_calls) == 3

    @pytest.mark.parametrize("stop", ["close", "cancel", "timeout", "disconnect"])
    async def test_outbox_outlives_the_runtime(self, output, sdk, workdir, stop, monkeypatch):
        sdk.gates = [threading.Event()]
        sdk.notifications = [_assistant("working")]
        sdk.notify_before_gate = 1
        sdk.on_run = lambda p: (_outbox(p) / "partial").write_bytes(b"data")
        if stop == "timeout":
            output.timeout = 0.4
        ctx = _context("t")
        stream = output.stream("export", "ctx", context=ctx)
        async with asyncio.timeout(5):
            assert await anext(stream) == "working"
            closed, original = [], sdk.harness.close

            def close():
                original()
                closed.append(bool(list(workdir.glob(".a2a-out-*/files/partial"))))

            monkeypatch.setattr(sdk.harness, "close", close)
            if stop == "cancel":
                await output.cancel(context=ctx)
            elif stop == "close":
                await output.close()
            elif stop == "timeout":
                with pytest.raises(AgentTimeoutError):
                    await anext(stream)
            await stream.aclose()
            assert closed == [True] and not list(workdir.iterdir())

    async def test_late_cancel_stops_pending_files(self, output, sdk):
        sdk.on_run = lambda p: (_outbox(p) / "report").write_bytes(b"ok")
        ctx = _context("t")
        stream = output.stream("export", context=ctx)
        assert await anext(stream) == sdk.final_response
        await output.cancel(context=ctx)
        with pytest.raises(CancelledByAdapterError):
            await anext(stream)


@pytest.mark.asyncio
class TestFileTurns:
    async def test_options_and_card(self, workdir, sdk):
        config = {"adapter": "deepseek-harness", "working_dir": str(workdir)}
        off = load_adapter(config)
        assert off._rejects_attachments and off.get_metadata().input_modes == ["text"]
        # Unlike images, text files need no particular model or profile.
        on = load_adapter(config | {"file_input": True, "profile": "custom", "model": "any"})
        assert not on._rejects_attachments
        assert on.get_metadata().input_modes == ["text", *FILE_SUFFIXES]
        both = load_adapter(
            config
            | _VISION
            | {"image_mime_types": ["image/png"]}
            | {"file_input": True, "file_mime_types": ["TEXT/csv"]}
        )
        assert both.get_metadata().input_modes == ["text", "image/png", "text/csv"]
        for options, error in [
            ({"file_input": "yes"}, "file_input must be a boolean."),
            ({"file_mime_types": ["text/csv"]}, "requires file_input=True."),
            ({"file_input": True, "file_mime_types": ["application/pdf"]}, "supported file"),
        ]:
            with pytest.raises(ValueError, match=re.escape(error)):
                load_adapter(config | options)

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_files_reach_the_agent_and_are_removed(self, files, sdk, received, streaming):
        parts = [Part(text="Compare"), _file(b"# x", "text/markdown"), Part(text="now"), _file()]
        ctx = _file_context(*parts)
        if streaming:
            assert [x async for x in files.stream("ignored", "x", context=ctx)] == ["hello world"]
        else:
            assert await files.invoke("ignored", "x", context=ctx) == "hello world"

        # Absolute paths: a session can have moved to another working directory.
        (paths,) = received.paths
        folder = Path(paths[0]).parent
        assert folder.parent == received.workdir
        assert paths == [str(folder / "0.md"), str(folder / "1.txt")]
        assert received.contents == [[b"# x", SECRET.encode()]]
        assert sdk.run_calls == [
            (
                "a2a-x",
                [
                    {"type": "text", "text": "Compare"},
                    {"type": "text", "text": prompt_with_files("now", paths)},
                ],
            )
        ]
        assert received.left() == []
        await files.invoke("next", "x")
        assert sdk.run_calls[1:] == [("a2a-x", "next")]

    async def test_images_and_files_in_one_message(self, tmp_path, workdir, sdk, received):
        image = _image_context().message.parts[0]
        block = {
            "type": "image",
            "mimeType": "image/png",
            "data": base64.b64encode(image.raw).decode(),
        }
        async with DeepSeekHarnessAdapter(
            str(workdir), dsh_home=str(tmp_path / "home"), file_input=True, **_VISION
        ) as both:
            ctx = _file_context(_file(b"a,b", "text/csv"), Part(text="Match?"), image)
            await both.invoke("", context=ctx)
            await both.invoke("", context=_image_context())
            # Only a turn without files gets the hint about images.
            for failing, hint in [(ctx, FILES_FAILED), (_image_context(), "attachment store")]:
                sdk.run_error = FakeJsonRpcError(-32603, "broken")
                with pytest.raises(UserFacingError, match=re.escape(hint)):
                    await both.invoke("", context=failing)
        assert received.contents == [[b"a,b"], [], [b"a,b"], []]
        listed = prompt_with_files("Match?", received.paths[0])
        assert [prompt for _, prompt in sdk.run_calls[:2]] == [
            [{"type": "text", "text": listed}, block],
            [block],  # only an image: no text needed and no file list
        ]
        assert received.left() == []

    @pytest.mark.parametrize(
        ("parts", "error"),
        [
            ([_file()], "DeepSeek Harness requires a text prompt alongside files."),
            ([Part(text=" \n"), _file()], "requires a text prompt alongside files."),
            ([Part(text="hi"), _file(), _file(b"\0")], "Files must be valid UTF-8 text"),
            ([Part(text="hi"), _file(), Part(url="https://x.invalid")], "URL attachments"),
            ([Part(text="hi"), _file(b"%PDF-1.7", "application/pdf")], "file MIME type."),
            ([Part(text="hi"), *_image_context().message.parts], "unsupported file MIME type."),
        ],
    )
    async def test_bad_message_never_starts_the_runtime(self, files, sdk, received, parts, error):
        with pytest.raises(UserFacingError, match=re.escape(error)):
            await files.invoke("not a substitute", context=_file_context(*parts))
        assert not sdk.harnesses and received.left() == []

    async def test_relaunch_after_an_idle_exit_sends_the_files(self, files, sdk, received):
        await files.invoke("first", "x")
        sdk.harness.die()
        assert await files.invoke("", "x", context=_file_context()) == "hello world"
        assert len(sdk.harnesses) == 2 and len(sdk.run_calls) == 2
        assert received.contents == [[], [SECRET.encode()]]
        assert received.left() == []

    @pytest.mark.parametrize("failure", ["rpc", "transport", "partial", "empty"])
    async def test_failures_clean_up_and_stay_private(self, files, sdk, received, failure, caplog):
        detail = f"{received.workdir}/.a2a-files-x/0.txt: {SECRET}"
        sdk.events = [{"type": "turn/end", "data": {"reason": {"error": {"message": detail}}}}]
        expected = FILES_FAILED
        if failure == "rpc":
            sdk.run_error = FakeJsonRpcError(-32603, detail)
        elif failure == "transport":
            sdk.run_error = FakeTransportClosedError(detail)
        else:
            sdk.final_response = "half an answer" if failure == "partial" else ""
            sdk.finish_reason = "error"
            expected = "DeepSeek Harness did not complete the request."
        with caplog.at_level("DEBUG"), pytest.raises(UserFacingError) as caught:
            await files.invoke("", "x", context=_file_context())
        assert str(caught.value) == expected
        assert len(sdk.run_calls) == 1 and received.left() == []

        # The runtime's rolling stderr can still quote the file in a later text turn.
        sdk.run_error = FakeTransportClosedError(detail)
        with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as later:
            await files.invoke("next", "x")
        shown = caplog.text + str(caught.value) + str(later.value)
        for private in (SECRET, ".a2a-files-", str(received.workdir)):
            assert private not in shown

    async def test_files_that_cannot_be_saved(self, files, sdk, received, monkeypatch, caplog):
        real_open = os.open

        def full(path, *args, **kwargs):
            if str(path).endswith("0.txt"):
                raise OSError(28, "No space left on device", str(path))
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr("a2a_adapter._file_input.os.open", full)
        with caplog.at_level("DEBUG"), pytest.raises(UserFacingError) as caught:
            await files.invoke("", context=_file_context())
        assert str(caught.value) == FILES_FAILED
        assert ".a2a-files-" not in caplog.text
        assert not sdk.run_calls and received.left() == []

    @pytest.mark.parametrize("stop", ["cancel", "close", "abandon", "timeout"])
    async def test_files_outlive_the_runtime(self, files, sdk, received, monkeypatch, stop):
        sdk.gates = [threading.Event()]
        if stop == "timeout":
            files.timeout = 0.3
        ctx = _file_context()
        async with asyncio.timeout(10):
            running = asyncio.create_task(files.invoke("", "x", context=ctx))
            await _wait_started(sdk)
            original, after_close = sdk.harness.close, []

            def slow_close():
                time.sleep(0.2)
                original()
                after_close.append(bool(received.left()))

            monkeypatch.setattr(sdk.harness, "close", slow_close)
            error: type[BaseException] = CancelledByAdapterError
            if stop == "cancel":
                await files.cancel(context=ctx)
            elif stop == "close":
                await files.close()
                error = RuntimeError
            elif stop == "abandon":
                running.cancel()
                error = asyncio.CancelledError
            else:
                error = AgentTimeoutError
            with pytest.raises(error):
                await running
        assert after_close == [True], "the files were removed while the runtime was closing"
        assert received.left() == []

    @pytest.mark.parametrize("stop", ["cancel", "close", "abandon", "timeout"])
    async def test_files_outlive_a_failed_runtime_stopped_while_closing(
        self, files, sdk, received, monkeypatch, stop
    ):
        harness = await files._ensure_harness()
        sdk.run_error = FakeTransportClosedError("runtime broke")
        entered, original, after_close = threading.Event(), harness.close, []

        def slow_close():
            entered.set()
            time.sleep(0.5)
            original()
            after_close.append(bool(received.left()))

        monkeypatch.setattr(harness, "close", slow_close)
        if stop == "timeout":
            files.timeout = 0.2
        ctx = _file_context()
        errors = {"cancel": CancelledByAdapterError, "close": RuntimeError}
        errors |= {"abandon": asyncio.CancelledError, "timeout": AgentTimeoutError}
        async with asyncio.timeout(10):
            running = asyncio.create_task(files.invoke("", "x", context=ctx))
            assert await asyncio.to_thread(entered.wait, 5)
            if stop == "cancel":
                await files.cancel(context=ctx)
            elif stop == "close":
                await files.close()
            elif stop == "abandon":
                running.cancel()
            with pytest.raises(errors[stop]):
                await running
        assert after_close == [True], "the files were removed while the runtime was closing"
        assert received.left() == []

    async def test_queued_turn_writes_nothing_until_it_runs(self, files, sdk, received):
        gate = threading.Event()
        sdk.gates = [gate]
        first = asyncio.create_task(files.invoke("", "a", context=_file_context(task_id="a")))
        try:
            await _wait_started(sdk)
            ctx = _file_context(task_id="b")
            queued = asyncio.create_task(files.invoke("", "b", context=ctx))
            await asyncio.sleep(0.05)
            assert len(received.left()) == 1
            await files.cancel(context=ctx)
            with pytest.raises(CancelledByAdapterError):
                await queued
            assert len(received.left()) == 1 and not sdk.harness.closed
        finally:
            gate.set()
            assert await first == "hello world"
        assert received.left() == [] and not files._attachment_turns

    async def test_cancel_while_saving_never_sends_the_prompt(
        self, files, sdk, received, monkeypatch
    ):
        loop, entered, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
        real_open = os.open

        def slow_open(path, *args, **kwargs):
            if str(path).endswith("0.txt"):
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr("a2a_adapter._file_input.os.open", slow_open)
        ctx = _file_context()
        async with asyncio.timeout(10):
            running = asyncio.create_task(files.invoke("", context=ctx))
            await entered.wait()
            loop.call_later(0.05, release.set)
            await files.cancel(context=ctx)
            assert received.left() == []
            with pytest.raises(CancelledByAdapterError):
                await running
        assert not sdk.run_calls


class TestSessionKey:
    def test_safe_context_id_is_used_verbatim(self):
        assert DeepSeekHarnessAdapter._session_key("ctx-1.a_b") == "a2a-ctx-1.a_b"

    @pytest.mark.parametrize("context_id", ["has space", "-leading", "trailing.", "a/b", "x" * 101])
    def test_unsafe_context_id_is_hashed(self, context_id):
        digest = hashlib.sha256(context_id.encode("utf-8")).hexdigest()[:16]
        assert DeepSeekHarnessAdapter._session_key(context_id) == f"a2ah-{digest}"

    def test_ids_differing_only_in_case_stay_distinct_after_case_folding(self):
        # dsh names session directories after the id, and macOS and Windows
        # filesystems are case-insensitive by default.
        upper = DeepSeekHarnessAdapter._session_key("Foo")
        lower = DeepSeekHarnessAdapter._session_key("foo")
        assert lower == "a2a-foo"
        assert upper.startswith("a2ah-")
        assert upper.lower() != lower.lower()

    def test_hashed_ids_cannot_collide_with_verbatim_ids(self):
        context_id = "has space"
        digest = hashlib.sha256(context_id.encode("utf-8")).hexdigest()[:16]
        assert DeepSeekHarnessAdapter._session_key(digest) != DeepSeekHarnessAdapter._session_key(
            context_id
        )

    def test_missing_context_id_gets_a_one_off_id(self):
        first = DeepSeekHarnessAdapter._session_key(None)
        second = DeepSeekHarnessAdapter._session_key(None)
        assert re.fullmatch(r"a2a-[0-9a-f]{12}", first)
        assert first != second


class TestConfiguration:
    def test_dsh_home_argument_wins_and_is_absolute(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DSH_HOME", str(tmp_path / "env-home"))
        monkeypatch.chdir(tmp_path)
        adapter = DeepSeekHarnessAdapter(working_dir=str(tmp_path), dsh_home="rel-home")
        assert adapter.dsh_home == str(tmp_path / "rel-home")

    def test_dsh_home_env_is_used_when_set(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DSH_HOME", str(tmp_path / "env-home"))
        adapter = DeepSeekHarnessAdapter(working_dir=str(tmp_path))
        assert adapter.dsh_home == str(tmp_path / "env-home")

    @pytest.mark.parametrize("env_value", [None, "", "   "])
    def test_dsh_home_defaults_to_state_dir(self, tmp_path, monkeypatch, env_value):
        if env_value is None:
            monkeypatch.delenv("DSH_HOME", raising=False)
        else:
            monkeypatch.setenv("DSH_HOME", env_value)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
        adapter = DeepSeekHarnessAdapter(working_dir=str(tmp_path / "ws"))
        assert adapter.dsh_home == default_state_dir("deepseek-harness", str(tmp_path / "ws"))
        assert not os.path.exists(adapter.dsh_home)

    @pytest.mark.asyncio
    async def test_sdk_receives_cwd_home_and_timeouts(self, tmp_path, sdk):
        adapter = DeepSeekHarnessAdapter(
            working_dir=str(tmp_path / "ws"),
            dsh_home=str(tmp_path / "home"),
            timeout=42,
            startup_timeout=7,
            profile="sdk-minimal",
            patches=["p.yml"],
            dsh_bin="/opt/dsh",
            reasoning_effort="high",
            max_tokens=1000,
            base_url="https://example.invalid",
        )
        await adapter.invoke("hi", context_id="ctx-1", context=_context("t1"))

        kwargs = sdk.harness.kwargs
        assert kwargs["cwd"] == str(tmp_path / "ws")
        assert kwargs["dsh_home"] == str(tmp_path / "home")
        assert kwargs["request_timeout_seconds"] == 42
        assert kwargs["initialize_timeout_seconds"] == 7
        assert kwargs["profile"] == "sdk-minimal"
        assert kwargs["patches"] == ("p.yml",)
        assert kwargs["dsh_bin"] == "/opt/dsh"
        assert kwargs["reasoning_effort"] == "high"
        assert kwargs["max_tokens"] == 1000
        assert kwargs["base_url"] == "https://example.invalid"
        assert os.path.isdir(tmp_path / "home")
        await adapter.close()

    @pytest.mark.asyncio
    async def test_bare_dsh_bin_is_found_on_path(self, tmp_path, sdk, monkeypatch):
        monkeypatch.setattr(
            "a2a_adapter.integrations.deepseek_harness.shutil.which",
            lambda name: f"/usr/local/bin/{name}",
        )
        adapter = DeepSeekHarnessAdapter(
            working_dir=str(tmp_path), dsh_home=str(tmp_path / "h"), dsh_bin="dsh"
        )
        await adapter.invoke("hi", context_id="ctx-1", context=_context("t1"))
        assert sdk.harness.kwargs["dsh_bin"] == "/usr/local/bin/dsh"
        await adapter.close()

    @pytest.mark.asyncio
    async def test_bare_dsh_bin_missing_from_path_raises(self, tmp_path, sdk, monkeypatch):
        monkeypatch.setattr(
            "a2a_adapter.integrations.deepseek_harness.shutil.which", lambda name: None
        )
        adapter = DeepSeekHarnessAdapter(
            working_dir=str(tmp_path), dsh_home=str(tmp_path / "h"), dsh_bin="dsh"
        )
        with pytest.raises(FileNotFoundError, match="'dsh' not found on PATH"):
            await adapter.invoke("hi", context_id="ctx-1", context=_context("t1"))
        await adapter.close()

    def test_full_access_profile_logs_a_warning(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING):
            DeepSeekHarnessAdapter(working_dir=str(tmp_path), profile="sdk-minimal")
        assert "danger-full-access" in caplog.text

    def test_default_profile_logs_no_warning(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING):
            DeepSeekHarnessAdapter(working_dir=str(tmp_path))
        assert caplog.text == ""

    @pytest.mark.asyncio
    async def test_unset_options_keep_sdk_defaults(self, adapter, sdk):
        await adapter.invoke("hi", context_id="ctx-1", context=_context("t1"))
        for key in ("provider", "model", "reasoning_effort", "max_tokens", "api_key", "base_url"):
            assert key not in sdk.harness.kwargs

    @pytest.mark.asyncio
    async def test_provider_and_model_are_forwarded(self, tmp_path, sdk):
        adapter = DeepSeekHarnessAdapter(
            working_dir=str(tmp_path), dsh_home=str(tmp_path / "h"), provider="p", model="m"
        )
        await adapter.invoke("hi", context_id="ctx-1", context=_context("t1"))
        assert sdk.harness.kwargs["provider"] == "p"
        assert sdk.harness.kwargs["model"] == "m"
        await adapter.close()

    @pytest.mark.asyncio
    async def test_api_key_reaches_sdk_but_not_logs_or_metadata(self, tmp_path, sdk, caplog):
        secret = "sk-test-not-a-real-key"
        adapter = DeepSeekHarnessAdapter(
            working_dir=str(tmp_path), dsh_home=str(tmp_path / "h"), api_key=secret
        )
        with caplog.at_level(logging.DEBUG):
            await adapter.invoke("hi", context_id="ctx-1", context=_context("t1"))
        assert sdk.harness.kwargs["api_key"] == secret
        assert secret not in caplog.text
        assert secret not in repr(adapter.get_metadata())
        await adapter.close()

    @pytest.mark.asyncio
    async def test_missing_sdk_raises_install_hint(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "deepseek_harness", None)
        adapter = DeepSeekHarnessAdapter(working_dir=str(tmp_path), dsh_home=str(tmp_path / "h"))
        with pytest.raises(ImportError) as raised:
            await adapter.invoke("hi", context_id="ctx-1", context=_context("t1"))
        await adapter.close()
        for command in [
            'uv tool install "a2a-adapter[deepseek-harness]"',
            'pipx install --force "a2a-adapter[deepseek-harness]"',
            'pip install "a2a-adapter[deepseek-harness]"',
        ]:
            assert command in str(raised.value)


class TestTurns:
    @pytest.mark.asyncio
    async def test_first_turn_resumes_then_starts_and_caches_handle(self, adapter, sdk):
        first = await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        second = await adapter.invoke("two", context_id="ctx-1", context=_context("t2"))

        assert first == second == "hello world"
        assert sdk.harness.resume_calls == ["a2a-ctx-1"]
        assert sdk.harness.start_calls == ["a2a-ctx-1"]
        assert sdk.run_calls == [("a2a-ctx-1", "one"), ("a2a-ctx-1", "two")]
        assert len(sdk.harnesses) == 1

    @pytest.mark.asyncio
    async def test_persisted_session_is_resumed(self, adapter, sdk):
        sdk.persisted.add("a2a-ctx-1")
        await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        assert sdk.harness.resume_calls == ["a2a-ctx-1"]
        assert sdk.harness.start_calls == []

    @pytest.mark.asyncio
    async def test_other_resume_errors_propagate(self, adapter, sdk, monkeypatch):
        def occupied(session_id):
            raise FakeJsonRpcError(-32603, f"SDK session is already open or opening: {session_id}")

        await adapter.invoke("warm", context_id="other", context=_context("t0"))
        monkeypatch.setattr(sdk.harness, "resume_session", occupied)
        with pytest.raises(FakeJsonRpcError, match="already open"):
            await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        assert sdk.harness.closed is False

    @pytest.mark.asyncio
    async def test_other_not_found_errors_do_not_start_a_new_session(
        self, adapter, sdk, monkeypatch
    ):
        def missing_workspace(session_id):
            raise FakeJsonRpcError(-32603, "workspace directory not found")

        await adapter.invoke("warm", context_id="other", context=_context("t0"))
        monkeypatch.setattr(sdk.harness, "resume_session", missing_workspace)
        with pytest.raises(FakeJsonRpcError, match="workspace"):
            await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        assert "a2a-ctx-1" not in sdk.harness.start_calls

    @pytest.mark.asyncio
    async def test_one_off_session_starts_directly(self, adapter, sdk):
        await adapter.invoke("one", context=_context("t1"))
        assert sdk.harness.resume_calls == []
        assert len(sdk.harness.start_calls) == 1
        assert adapter._session_handles == {}

    @pytest.mark.asyncio
    async def test_handle_acquisition_runs_off_the_event_loop(self, adapter, sdk):
        await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        assert sdk.harness.handle_threads
        assert threading.get_ident() not in sdk.harness.handle_threads

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["error", "max-tokens", None])
    async def test_empty_response_without_completion_raises(self, adapter, sdk, reason):
        sdk.final_response = ""
        sdk.finish_reason = reason
        with pytest.raises(RuntimeError, match="DeepSeek Harness"):
            await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))

    @pytest.mark.asyncio
    async def test_failed_turn_reports_the_runtime_error(self, adapter, sdk, caplog):
        sdk.final_response = ""
        sdk.finish_reason = "error"
        sdk.events = [
            {"type": "turn/start", "data": {}},
            {
                "type": "turn/end",
                "data": {
                    "reason": {
                        "kind": "error",
                        "error": {
                            "message": "DeepSeek Messages transport failed",
                            "code": "TRANSPORT",
                        },
                    }
                },
            },
        ]
        with caplog.at_level(logging.WARNING):
            with pytest.raises(RuntimeError, match="TRANSPORT: DeepSeek Messages transport failed"):
                await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        assert "TRANSPORT: DeepSeek Messages transport failed" in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "events",
        [
            [],
            [{"type": "turn/end", "data": {"reason": {"kind": "error"}}}],
            [{"type": "turn/end", "data": {"reason": {"kind": "error", "error": "oops"}}}],
        ],
    )
    async def test_failed_turn_without_error_detail_still_raises(self, adapter, sdk, events):
        sdk.final_response = ""
        sdk.finish_reason = "error"
        sdk.events = events
        with pytest.raises(RuntimeError, match=r"finish reason: 'error'\)$"):
            await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))

    @pytest.mark.asyncio
    async def test_empty_completed_response_returns_empty(self, adapter, sdk):
        sdk.final_response = ""
        assert await adapter.invoke("one", context_id="ctx-1", context=_context("t1")) == ""

    @pytest.mark.asyncio
    async def test_partial_response_is_returned_with_warning(self, adapter, sdk, caplog):
        sdk.final_response = "partial"
        sdk.finish_reason = "max-tokens"
        with caplog.at_level(logging.WARNING):
            result = await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        assert result == "partial"
        assert "max-tokens" in caplog.text


class TestRuntimeLoss:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            FakeSdkProtocolError("bad frame"),
            FakeTransportClosedError("exited"),
            TimeoutError("session/prompt timed out"),
        ],
    )
    async def test_runtime_error_drops_harness_and_next_turn_relaunches(self, adapter, sdk, error):
        await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        old = sdk.harness
        sdk.run_error = error

        with pytest.raises(type(error)):
            await adapter.invoke("two", context_id="ctx-1", context=_context("t2"))
        assert old.closed is True
        assert adapter._harness is None
        assert adapter._session_handles == {}

        await adapter.invoke("three", context_id="ctx-1", context=_context("t3"))
        assert sdk.harness is not old
        assert sdk.harness.resume_calls == ["a2a-ctx-1"]

    @pytest.mark.asyncio
    async def test_runtime_that_died_while_idle_is_replaced_before_the_turn(self, adapter, sdk):
        await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        old = sdk.harness
        old.die()

        assert await adapter.invoke("two", context_id="ctx-1", context=_context("t2"))
        assert len(sdk.harnesses) == 2
        assert old.close_calls == 1
        assert sdk.run_calls[-1] == ("a2a-ctx-1", "two")

    @pytest.mark.asyncio
    async def test_runtime_dead_twice_in_a_row_fails(self, adapter, sdk, monkeypatch):
        original = sdk.create

        def dead_on_arrival(**kwargs):
            harness = original(**kwargs)
            harness.die()
            return harness

        monkeypatch.setattr(sys.modules["deepseek_harness"], "DeepSeekHarness", dead_on_arrival)
        with pytest.raises(RuntimeError, match="exited"):
            await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        assert len(sdk.harnesses) == 2

    @pytest.mark.asyncio
    async def test_drop_of_old_harness_leaves_current_alone(self, adapter, sdk):
        await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        current = sdk.harness
        stale = FakeHarness(sdk)

        await adapter._drop_harness(stale)

        assert adapter._harness is current
        assert current.closed is False
        assert adapter._session_handles

    @pytest.mark.asyncio
    async def test_turn_timeout_drops_harness(self, tmp_path, sdk):
        sdk.gates = [threading.Event()]
        adapter = DeepSeekHarnessAdapter(
            working_dir=str(tmp_path), dsh_home=str(tmp_path / "h"), timeout=0.2
        )
        with pytest.raises(AgentTimeoutError, match="timed out"):
            await adapter.invoke("slow", context_id="ctx-1", context=_context("t1"))
        assert sdk.harnesses[0].closed is True
        assert adapter._harness is None
        assert await adapter.invoke("next", context_id="ctx-1", context=_context("t2"))
        assert len(sdk.harnesses) == 2
        await adapter.close()

    @pytest.mark.asyncio
    async def test_cancelled_coroutine_drops_harness(self, adapter, sdk):
        sdk.gates = [threading.Event()]
        task = asyncio.create_task(
            adapter.invoke("work", context_id="ctx-1", context=_context("t1"))
        )
        await _wait_started(sdk)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert sdk.harness.closed is True
        assert adapter._harness is None


class TestCancel:
    @pytest.mark.asyncio
    async def test_cancel_active_task_drops_harness(self, adapter, sdk):
        sdk.gates = [threading.Event()]
        running = asyncio.create_task(
            adapter.invoke("work", context_id="ctx-1", context=_context("t1"))
        )
        await _wait_started(sdk)

        await adapter.cancel(context=_context("t1"))

        with pytest.raises(CancelledByAdapterError):
            await running
        assert sdk.harnesses[0].closed is True
        assert await adapter.invoke("after", context_id="ctx-1", context=_context("t2"))
        assert len(sdk.harnesses) == 2

    @pytest.mark.asyncio
    async def test_cancel_during_runtime_launch_leaves_no_orphan(self, adapter, sdk):
        await adapter._ensure_harness()
        harness = sdk.harness
        harness.launch_gate = threading.Event()
        running = asyncio.create_task(
            adapter.invoke("work", context_id="ctx-1", context=_context("t1"))
        )
        assert await asyncio.to_thread(harness.launch_entered.wait, 5)

        # A hung launch must not delay the cancel itself.
        await asyncio.wait_for(adapter.cancel(context=_context("t1")), 1)
        harness.launch_gate.set()

        with pytest.raises(CancelledByAdapterError):
            await running
        assert harness.running is False
        assert harness.launches == 1
        assert sdk.run_calls == []

    @pytest.mark.asyncio
    async def test_close_during_runtime_launch_leaves_no_orphan(self, adapter, sdk):
        await adapter._ensure_harness()
        harness = sdk.harness
        harness.launch_gate = threading.Event()
        running = asyncio.create_task(
            adapter.invoke("work", context_id="ctx-1", context=_context("t1"))
        )
        assert await asyncio.to_thread(harness.launch_entered.wait, 5)

        await asyncio.wait_for(adapter.close(), 1)
        harness.launch_gate.set()

        with pytest.raises(Exception):
            await running
        assert harness.running is False
        assert sdk.run_calls == []

    @pytest.mark.asyncio
    async def test_close_during_launch_then_failed_resume_leaves_no_orphan(
        self, adapter, sdk, monkeypatch
    ):
        await adapter._ensure_harness()
        harness = sdk.harness
        harness.launch_gate = threading.Event()

        def occupied(session_id):
            harness.start()
            raise FakeJsonRpcError(-32603, f'session "{session_id}" is already owned')

        monkeypatch.setattr(harness, "resume_session", occupied)
        running = asyncio.create_task(
            adapter.invoke("work", context_id="ctx-1", context=_context("t1"))
        )
        assert await asyncio.to_thread(harness.launch_entered.wait, 5)

        await asyncio.wait_for(adapter.close(), 1)
        harness.launch_gate.set()

        with pytest.raises(Exception):
            await running
        assert harness.running is False

    @pytest.mark.asyncio
    async def test_retired_harness_is_never_relaunched(self, adapter, sdk):
        await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        old = sdk.harness
        await adapter._drop_harness(old)

        with pytest.raises(RuntimeError, match="closed"):
            adapter._turn_job(old, {}, "a2a-ctx-2", "late", True)
        assert old.launches == 1
        assert old.running is False

    @pytest.mark.asyncio
    async def test_cancel_after_turn_finished_reports_cancelled(self, adapter, sdk, monkeypatch):
        original = adapter._run_turn

        async def run_then_cancel(*args, **kwargs):
            result = await original(*args, **kwargs)
            adapter._cancelled_tasks.add("t1")
            return result

        monkeypatch.setattr(adapter, "_run_turn", run_then_cancel)
        with pytest.raises(CancelledByAdapterError):
            await adapter.invoke("work", context_id="ctx-1", context=_context("t1"))
        assert adapter._cancelled_tasks == set()

    @pytest.mark.asyncio
    async def test_failed_close_replaces_the_worker(self, adapter, sdk, monkeypatch):
        sdk.gates = [threading.Event()]
        running = asyncio.create_task(
            adapter.invoke("work", context_id="ctx-1", context=_context("t1"))
        )
        await _wait_started(sdk)
        harness = sdk.harness
        old_executor = adapter._executor

        def broken_close():
            harness.gate.set()
            raise OSError("wait failed")

        monkeypatch.setattr(harness, "close", broken_close)
        await adapter.cancel(context=_context("t1"))

        with pytest.raises(CancelledByAdapterError):
            await running
        assert adapter._executor is not old_executor
        assert await adapter.invoke("next", context_id="ctx-1", context=_context("t2"))

    @pytest.mark.asyncio
    async def test_cancel_queued_task_leaves_harness_alone(self, adapter, sdk):
        gate = threading.Event()
        sdk.gates = [gate]
        first = asyncio.create_task(
            adapter.invoke("first", context_id="ctx-a", context=_context("t1"))
        )
        await _wait_started(sdk)
        second = asyncio.create_task(
            adapter.invoke("second", context_id="ctx-b", context=_context("t2"))
        )
        await asyncio.sleep(0)

        await adapter.cancel(context=_context("t2"))
        assert sdk.harness.closed is False

        gate.set()
        assert await first == "hello world"
        with pytest.raises(CancelledByAdapterError):
            await second
        assert sdk.run_calls == [("a2a-ctx-a", "first")]

    @pytest.mark.asyncio
    async def test_cancel_before_invoke_skips_the_turn(self, adapter, sdk):
        await adapter.cancel(context=_context("t1"))
        with pytest.raises(CancelledByAdapterError):
            await adapter.invoke("work", context_id="ctx-1", context=_context("t1"))
        assert sdk.run_calls == []

    @pytest.mark.asyncio
    async def test_cancel_without_context_is_a_no_op(self, adapter, sdk):
        await adapter.cancel()

    @pytest.mark.asyncio
    async def test_release_task_forgets_a_queued_cancel(self, adapter, sdk):
        await adapter.cancel(context=_context("t1"))
        assert "t1" in adapter._cancelled_tasks
        adapter._release_task("t1")
        assert adapter._cancelled_tasks == set()


class TestSerialization:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("second_context", ["ctx-a", "ctx-b"])
    async def test_turns_serialize_through_one_runtime(self, adapter, sdk, second_context):
        gate = threading.Event()
        sdk.gates = [gate]
        first = asyncio.create_task(
            adapter.invoke("first", context_id="ctx-a", context=_context("t1"))
        )
        await _wait_started(sdk)
        second = asyncio.create_task(
            adapter.invoke("second", context_id=second_context, context=_context("t2"))
        )
        await asyncio.sleep(0.05)

        assert [prompt for _, prompt in sdk.run_calls] == ["first"]
        assert adapter._active_task_id == "t1"

        gate.set()
        await first
        await second
        assert [prompt for _, prompt in sdk.run_calls] == ["first", "second"]
        assert adapter._active_task_id is None


class TestClose:
    @pytest.mark.asyncio
    async def test_close_closes_harness_then_executor(self, adapter, sdk):
        await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        await adapter.close()
        assert sdk.harness.close_calls == 1
        assert adapter._executor._shutdown is True
        assert adapter._session_handles == {}

    @pytest.mark.asyncio
    async def test_invoke_after_close_raises(self, adapter):
        await adapter.close()
        with pytest.raises(RuntimeError, match="closed"):
            await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))

    @pytest.mark.asyncio
    async def test_close_is_idempotent(self, adapter, sdk):
        await adapter.invoke("one", context_id="ctx-1", context=_context("t1"))
        await adapter.close()
        await adapter.close()
        assert sdk.harness.close_calls == 1


async def _collect(stream):
    return [chunk async for chunk in stream]


class TestStream:
    @pytest.mark.asyncio
    async def test_streams_each_assistant_message_text(self, adapter, sdk):
        sdk.notifications = [
            _event({"type": "turn/start", "data": {}}),
            _assistant("Checking the tests.", reasoning="hidden thoughts"),
            _event({"type": "tool/call", "data": {}}),
            _event(_assistant("other session").payload["event"], session_id="a2a-other"),
            SimpleNamespace(method="session.status", payload={"status": "running"}),
            _assistant("All ", "tests pass."),
        ]
        sdk.final_response = "All tests pass."
        chunks = await _collect(
            adapter.stream("run tests", context_id="ctx-1", context=_context("t1"))
        )
        assert chunks == ["Checking the tests.", "\n\nAll tests pass."]
        assert chunks[1].messages == ("", "All tests pass.")
        assert sdk.run_calls == [("a2a-ctx-1", "run tests")]

    @pytest.mark.asyncio
    async def test_chunks_arrive_while_the_turn_runs(self, adapter, sdk):
        sdk.gates = [threading.Event()]
        sdk.notifications = [_assistant("first"), _assistant("second")]
        sdk.notify_before_gate = 1
        stream = adapter.stream("work", context_id="ctx-1", context=_context("t1"))
        first = await asyncio.wait_for(stream.__anext__(), 5)
        assert first == "first"
        assert sdk.harness.gate.is_set() is False
        sdk.harness.gate.set()
        rest = await _collect(stream)
        assert rest == ["\n\nsecond"]
        assert rest[0].messages == ("", "second")

    @pytest.mark.asyncio
    async def test_final_response_is_streamed_when_no_message_event_arrived(self, adapter, sdk):
        sdk.final_response = "hello world"
        assert await _collect(adapter.stream("hi", context_id="ctx-1", context=_context("t1"))) == [
            "hello world"
        ]

    @pytest.mark.asyncio
    async def test_failed_turn_with_no_text_raises_with_runtime_error(self, adapter, sdk):
        sdk.final_response = ""
        sdk.finish_reason = "error"
        sdk.events = [
            {
                "type": "turn/end",
                "data": {"reason": {"kind": "error", "error": {"code": "X", "message": "boom"}}},
            }
        ]
        with pytest.raises(RuntimeError, match="X: boom"):
            await _collect(adapter.stream("hi", context_id="ctx-1", context=_context("t1")))

    @pytest.mark.asyncio
    async def test_cancel_during_stream(self, adapter, sdk):
        sdk.gates = [threading.Event()]
        sdk.notifications = [_assistant("partial")]
        sdk.notify_before_gate = 1
        stream = adapter.stream("work", context_id="ctx-1", context=_context("t1"))
        assert await asyncio.wait_for(stream.__anext__(), 5) == "partial"
        harness = sdk.harness
        await adapter.cancel(context=_context("t1"))
        with pytest.raises(CancelledByAdapterError):
            await asyncio.wait_for(_collect(stream), 5)
        assert harness.running is False

    @pytest.mark.asyncio
    async def test_no_chunk_is_sent_after_cancel(self, adapter, sdk):
        sdk.gates = [threading.Event()]
        sdk.notifications = [_assistant("first"), _assistant("second")]
        sdk.notify_before_gate = 2
        stream = adapter.stream("work", context_id="ctx-1", context=_context("t1"))
        assert await asyncio.wait_for(stream.__anext__(), 5) == "first"
        await adapter.cancel(context=_context("t1"))
        with pytest.raises(CancelledByAdapterError):
            await asyncio.wait_for(stream.__anext__(), 5)

    @pytest.mark.asyncio
    async def test_cancel_after_the_turn_finished_stops_queued_chunks(self, adapter, sdk):
        sdk.notifications = [_assistant("first"), _assistant("second")]
        stream = adapter.stream("work", context_id="ctx-1", context=_context("t1"))
        assert await asyncio.wait_for(stream.__anext__(), 5) == "first"
        for _ in range(100):  # let the turn finish while "second" stays queued
            if adapter._active_task_id is None:
                break
            await asyncio.sleep(0.01)
        await adapter.cancel(context=_context("t1"))
        with pytest.raises(CancelledByAdapterError):
            await asyncio.wait_for(stream.__anext__(), 5)
        assert adapter._cancelled_tasks == set()

    @pytest.mark.asyncio
    async def test_cancel_after_the_last_chunk_still_stops_the_stream(self, adapter, sdk):
        sdk.notifications = [_assistant("only")]
        stream = adapter.stream("work", context_id="ctx-1", context=_context("t1"))
        assert await asyncio.wait_for(stream.__anext__(), 5) == "only"
        for _ in range(100):
            if adapter._active_task_id is None:
                break
            await asyncio.sleep(0.01)
        await adapter.cancel(context=_context("t1"))
        with pytest.raises(CancelledByAdapterError):
            await asyncio.wait_for(stream.__anext__(), 5)
        assert adapter._cancelled_tasks == set()

    @pytest.mark.asyncio
    async def test_cancelling_the_consumer_drops_the_turn_and_leaves_no_task(self, adapter, sdk):
        sdk.gates = [threading.Event()]
        consumer = asyncio.create_task(
            _collect(adapter.stream("work", context_id="ctx-1", context=_context("t1")))
        )
        await _wait_started(sdk)
        harness = sdk.harness
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        await asyncio.sleep(0)
        assert harness.running is False
        assert not [task for task in asyncio.all_tasks() if "Queue.get" in repr(task)]
        assert (
            await asyncio.wait_for(
                adapter.invoke("next", context_id="ctx-1", context=_context("t2")), 5
            )
            == "hello world"
        )

    @pytest.mark.asyncio
    async def test_failed_turn_after_consumer_left_is_not_logged_as_unhandled(self, adapter, sdk):
        adapter.timeout = 0.2
        sdk.gates = [threading.Event()]
        sdk.notifications = [_assistant("partial")]
        sdk.notify_before_gate = 1
        loop = asyncio.get_running_loop()
        unhandled = []
        loop.set_exception_handler(lambda _loop, ctx: unhandled.append(ctx["message"]))
        try:
            stream = adapter.stream("work", context_id="ctx-1", context=_context("t1"))
            assert await asyncio.wait_for(stream.__anext__(), 5) == "partial"
            await asyncio.sleep(0.5)  # the turn times out while the consumer is away
            await stream.aclose()
            del stream
            gc.collect()
            await asyncio.sleep(0)
        finally:
            loop.set_exception_handler(None)
        assert unhandled == []

    @pytest.mark.asyncio
    async def test_stream_and_invoke_take_turns(self, adapter, sdk):
        sdk.gates = [threading.Event()]
        sdk.notifications = [_assistant("streamed")]
        consumer = asyncio.create_task(
            _collect(adapter.stream("first", context_id="ctx-1", context=_context("t1")))
        )
        await _wait_started(sdk)
        second = asyncio.create_task(
            adapter.invoke("second", context_id="ctx-2", context=_context("t2"))
        )
        await asyncio.sleep(0.05)
        assert [call[1] for call in sdk.run_calls] == ["first"]
        sdk.harness.gate.set()
        assert await asyncio.wait_for(consumer, 5) == ["streamed"]
        await asyncio.wait_for(second, 5)
        assert [call[1] for call in sdk.run_calls] == ["first", "second"]

    @pytest.mark.asyncio
    async def test_timeout_during_stream(self, adapter, sdk):
        adapter.timeout = 0.2
        sdk.gates = [threading.Event()]
        with pytest.raises(TimeoutError):
            await _collect(adapter.stream("work", context_id="ctx-1", context=_context("t1")))
        assert sdk.harnesses[0].running is False

    @pytest.mark.asyncio
    async def test_closing_the_stream_early_drops_the_turn(self, adapter, sdk):
        sdk.gates = [threading.Event()]
        sdk.notifications = [_assistant("partial")]
        sdk.notify_before_gate = 1
        stream = adapter.stream("work", context_id="ctx-1", context=_context("t1"))
        assert await asyncio.wait_for(stream.__anext__(), 5) == "partial"
        harness = sdk.harness
        await asyncio.wait_for(stream.aclose(), 5)
        assert harness.running is False
        # The turn lock is free again.
        assert (
            await asyncio.wait_for(
                adapter.invoke("next", context_id="ctx-1", context=_context("t2")), 5
            )
            == "hello world"
        )

    @pytest.mark.asyncio
    async def test_cancelled_before_start_streams_nothing(self, adapter, sdk):
        await adapter.cancel(context=_context("t1"))
        with pytest.raises(CancelledByAdapterError):
            await _collect(adapter.stream("hi", context_id="ctx-1", context=_context("t1")))
        assert sdk.run_calls == []


class TestMetadataAndRegistration:
    def test_metadata_defaults(self, adapter):
        metadata = adapter.get_metadata()
        assert metadata.name == "DeepSeek Harness"
        assert metadata.description
        assert metadata.streaming is True
        assert adapter.supports_streaming() is True

    def test_metadata_overrides(self, tmp_path):
        adapter = DeepSeekHarnessAdapter(
            working_dir=str(tmp_path),
            name="Coder",
            description="desc",
            skills=[{"id": "s", "name": "S", "description": "d"}],
            agent_provider={"organization": "Org", "url": "https://example.invalid"},
            documentation_url="https://docs.invalid",
            icon_url="https://icon.invalid",
        )
        metadata = adapter.get_metadata()
        assert metadata.name == "Coder"
        assert metadata.description == "desc"
        assert metadata.skills[0]["id"] == "s"
        assert metadata.provider["organization"] == "Org"
        assert metadata.documentation_url == "https://docs.invalid"
        assert metadata.icon_url == "https://icon.invalid"

    def test_flat_imports(self):
        from a2a_adapter import DeepSeekHarnessAdapter as Flat
        from a2a_adapter.integrations import DeepSeekHarnessAdapter as Integrations

        assert Flat is DeepSeekHarnessAdapter
        assert Integrations is DeepSeekHarnessAdapter

    def test_loader(self, tmp_path):
        loaded = load_adapter({"adapter": "deepseek-harness", "working_dir": str(tmp_path)})
        assert isinstance(loaded, DeepSeekHarnessAdapter)


class TestA2AIntegration:
    @pytest.mark.asyncio
    async def test_message_stream_sends_artifact_chunks(self, adapter, sdk):
        sdk.notifications = [_assistant("step one"), _assistant("done")]
        sdk.final_response = "done"
        app = to_a2a(adapter)
        payload = {
            "jsonrpc": "2.0",
            "id": "request-1",
            "method": "message/stream",
            "params": {
                "message": {
                    "role": "user",
                    "messageId": "message-1",
                    "parts": [{"kind": "text", "text": "hello dsh"}],
                }
            },
        }
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            response = await client.post("/", json=payload)

        assert response.status_code == 200
        events = [
            json.loads(line[len("data:") :])
            for line in response.text.splitlines()
            if line.startswith("data:")
        ]
        chunks = [
            part["text"]
            for event in events
            for part in event.get("result", {}).get("artifact", {}).get("parts", [])
            if "text" in part
        ]
        assert chunks == ["step one", "done", ""]
        assert events[-1]["result"]["status"]["state"] == "completed"

    @pytest.mark.asyncio
    async def test_message_send_completes_through_real_a2a_stack(self, adapter, sdk):
        app = to_a2a(adapter)
        payload = {
            "jsonrpc": "2.0",
            "id": "request-1",
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "messageId": "message-1",
                    "parts": [{"kind": "text", "text": "hello dsh"}],
                }
            },
        }

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            response = await client.post("/", json=payload)

        assert response.status_code == 200
        result = response.json()["result"]
        assert result["status"]["state"] == "completed"
        artifact_text = "".join(
            part["text"]
            for artifact in result["artifacts"]
            for part in artifact["parts"]
            if part.get("kind") == "text"
        )
        assert artifact_text == "hello world"
        assert sdk.run_calls[0][1] == "hello dsh"


class TestSessionHandleCap:
    @pytest.fixture
    def capped(self, adapter, monkeypatch):
        monkeypatch.setattr(DeepSeekHarnessAdapter, "_MAX_SESSION_HANDLES", 2)
        return adapter

    @pytest.mark.asyncio
    async def test_runtime_is_recycled_at_the_cap_and_contexts_resume(self, capped, sdk):
        await capped.invoke("one", context_id="ctx-1", context=_context("t1"))
        await capped.invoke("two", context_id="ctx-2", context=_context("t2"))
        assert len(sdk.harnesses) == 1
        assert sdk.harnesses[0].close_calls == 0

        await capped.invoke("three", context_id="ctx-3", context=_context("t3"))
        assert len(sdk.harnesses) == 2
        assert sdk.harnesses[0].close_calls == 1
        assert list(capped._session_handles) == ["a2a-ctx-3"]

        await capped.invoke("again", context_id="ctx-1", context=_context("t4"))
        assert sdk.harnesses[1].resume_calls[-1] == "a2a-ctx-1"
        assert "a2a-ctx-1" not in sdk.harnesses[1].start_calls
        await capped.close()

    @pytest.mark.asyncio
    async def test_open_sessions_stay_bounded(self, capped, sdk):
        for index in range(7):
            await capped.invoke("hi", context_id=f"ctx-{index}", context=_context(f"t{index}"))
            assert len(capped._session_handles) <= 2
        assert all(h.close_calls == 1 for h in sdk.harnesses[:-1])
        await capped.close()
