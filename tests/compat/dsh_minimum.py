"""Exercise dsh-v0.2.1-rc.2 python/sdk/src/deepseek_harness/{api,client}.py.

Only Popen is replaced. The real Session.run, JSON-RPC reader and notification
subscription must agree on the accepted prompt before an idle can end a turn.
"""

import asyncio
import base64
import json
import os
import re
import threading
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from a2a.types import Message, Part
from deepseek_harness import client
from PIL import Image

from a2a_adapter import DeepSeekHarnessAdapter


def _notifications(session_id, message_id):
    def event(kind, **data):
        payload = {"sessionId": session_id, "event": {"type": kind, "data": data}}
        return {"method": "session.event", "params": payload}

    # Another turn in this same session settles before our prompt is spliced.
    for receipt, texts in [("unrelated", ["wrong turn"]), (message_id, ["step", "answer"])]:
        yield event("agent/inbox/spliced", inserted=[{"id": receipt}])
        for text in texts:
            content = [{"type": "text", "text": text}]
            yield event("assistant/message", message={"content": content})
        yield event("turn/end", reason={"kind": "completed"})
        yield {"method": "session.status", "params": {"sessionId": session_id, "status": "idle"}}


class _Runtime:
    """The SDK reader consumes replies directly, without a separate server thread."""

    def __init__(self, requests, stdin):
        self.stdin = stdin
        self.stdout = self._replies(requests)
        self.stderr = ()
        self.threads = []
        self.prompts = []
        self.route = None

    def launch(self, args, **kwargs):
        self.threads.append(threading.current_thread())
        return self

    def poll(self):
        return 0 if self.stdin.closed else None

    def wait(self, timeout=None):
        assert self.stdin.closed
        return 0

    def _replies(self, requests):
        self.threads.append(threading.current_thread())
        for line in requests:
            request = json.loads(line)
            method = request["method"]
            params = request.get("params")
            result = {}
            if method == "initialize":
                self.route = params["provider"], params["model"]
            elif method == "session/prompt":
                self.prompts.append(params)
                last = params["contentBlocks"][-1].get("text", "")
                match = re.search(r"`([^`]+\.a2a-out-[^`]+)`", last)
                if match:
                    folder = Path(match[1])
                    assert folder.is_absolute() and folder.parent.parent == self.cwd
                    (folder / "report.txt").write_text("from runtime")
                result = {"messageId": f"prompt-{len(self.prompts)}"}
            else:
                assert method in {"session/resume", "shutdown"}
            response = {"jsonrpc": "2.0", "id": request["id"], "result": result}
            yield json.dumps(response) + "\n"
            if method == "session/prompt":
                for notice in _notifications(params["sessionId"], result["messageId"]):
                    yield json.dumps({"jsonrpc": "2.0", **notice}) + "\n"


@pytest.fixture
def runtime(monkeypatch):
    read_fd, write_fd = os.pipe()
    with (
        os.fdopen(read_fd, encoding="utf-8") as requests,
        os.fdopen(write_fd, "w", encoding="utf-8") as stdin,
    ):
        proc = _Runtime(requests, stdin)
        monkeypatch.setattr(client.subprocess, "Popen", proc.launch)
        try:
            yield proc
        finally:
            # EOF makes the real reader fail any blocked subscription, even on timeout.
            stdin.close()
            for thread in proc.threads:
                thread.join(timeout=2)
                assert not thread.is_alive(), thread.name


def _picture(color, fmt):
    buf = BytesIO()
    Image.new("RGB", (2, 3), color).save(buf, format=fmt)
    return Part(raw=buf.getvalue(), media_type=f"image/{fmt.lower()}")


def _assert_image(block, part):
    assert block.keys() == {"type", "mimeType", "data"}
    assert block["type"] == "image"
    assert block["mimeType"] == part.media_type
    assert base64.b64decode(block["data"], validate=True) == part.raw


async def test_rc2_output_prompt(tmp_path, runtime):
    runtime.cwd = tmp_path
    async with DeepSeekHarnessAdapter(
        working_dir=str(tmp_path),
        dsh_home=str(tmp_path / "home"),
        dsh_bin=str(tmp_path / "dsh"),
        provider="deepseek-official",
        model="deepseek-flash",
        file_output=True,
        file_input=True,
    ) as adapter:
        async with asyncio.timeout(5):
            result = await adapter.invoke("Export", "output")
            assert result == "answer" and result.files[0].raw == b"from runtime"
            msg = Message(parts=[Part(text="Copy"), Part(raw=b"file", media_type="text/plain")])
            ctx = SimpleNamespace(task_id="copy", message=msg)
            chunks = [c async for c in adapter.stream("", "output", context=ctx)]
            assert chunks[:2] == ["step", "\n\nanswer"]
            assert chunks[2].filename == "report.txt" and chunks[2].raw == b"from runtime"
    assert not list(tmp_path.glob(".a2a-*"))


async def test_rc2_session_prompts(tmp_path, runtime):
    assert version("deepseek-harness-sdk") == "0.2.1rc2"
    adapter = DeepSeekHarnessAdapter(
        working_dir=str(tmp_path),
        dsh_home=str(tmp_path / "home"),
        dsh_bin=str(tmp_path / "dsh"),
        image_input=True,
        file_input=True,
        provider="deepseek-official",
        model="deepseek-flash",
    )
    png = _picture("red", "PNG")
    jpeg = _picture("blue", "JPEG")
    mixed = Message(parts=[Part(text="A"), png, Part(text="B"), jpeg])
    first = SimpleNamespace(task_id="mixed", message=mixed)
    second = SimpleNamespace(task_id="image", message=Message(parts=[jpeg]))
    note = Part(raw=b"# note", media_type="text/markdown")
    third = SimpleNamespace(task_id="file", message=Message(parts=[Part(text="Read"), note]))
    try:
        # Session.run waits indefinitely on subscription.next(), even with an RPC timeout.
        async with asyncio.timeout(5):
            assert await adapter.invoke("A\nB", "vision", context=first) == "answer"
            stream = adapter.stream("", "vision", context=second)
            assert [chunk async for chunk in stream] == ["step", "\n\nanswer"]
            assert await adapter.invoke("  text only\n", "vision") == "answer"
            assert await adapter.invoke("Read", "vision", context=third) == "answer"
    finally:
        await adapter.close()

    assert runtime.route == ("deepseek-official", "deepseek-flash")
    mixed_prompt, image_prompt, text_prompt, file_prompt = runtime.prompts
    assert {prompt["sessionId"] for prompt in runtime.prompts} == {"a2a-vision"}
    a, image_one, b, image_two = mixed_prompt["contentBlocks"]
    assert a == {"type": "text", "text": "A"}
    _assert_image(image_one, png)
    assert b == {"type": "text", "text": "B"}
    _assert_image(image_two, jpeg)
    (only_image,) = image_prompt["contentBlocks"]
    _assert_image(only_image, jpeg)
    assert text_prompt["contentBlocks"] == [{"type": "text", "text": "  text only\n"}]
    (listed,) = file_prompt["contentBlocks"]
    assert listed["type"] == "text" and listed["text"].startswith("Read\n\n")
    assert listed["text"].endswith(f"{os.sep}0.md") and str(tmp_path) in listed["text"]
