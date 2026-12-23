"""Files sent to an adapter that can't read them, through the real in-process ASGI app."""

from contextlib import AsyncExitStack

import httpx
import pytest

from a2a_adapter import (
    AntigravityAdapter,
    BaseA2AAdapter,
    CallableAdapter,
    CrewAIAdapter,
    DeepSeekHarnessHeadlessAdapter,
    HermesAdapter,
    LangChainAdapter,
    LangGraphAdapter,
    N8nAdapter,
    OllamaAdapter,
    OpenClawAdapter,
    to_a2a,
)
from a2a_adapter.loader import _BUILTIN_MAP
from tests.e2e.contracts import expect_reply, raw_part
from tests.e2e.harness import final_status, send, status_text, stream

TEXT = {"text": "Summarise this"}
RAW = raw_part(b"%PDF-1.4", "application/pdf")
URL = {"url": "https://example.com/report.pdf", "mediaType": "application/pdf"}
MESSAGES = {
    "text and raw": [TEXT, RAW],
    "text and url": [TEXT, URL],
    "raw only": [RAW],
    "url only": [URL],
    # Presence counts, not content: an empty file is still an unread file.
    "empty raw": [TEXT, raw_part(b"", "application/pdf")],
}
REJECTED = "Agent execution failed: Attachment input is not enabled."

# Real adapters; the recorder below replaces only what would start the agent.
UNSUPPORTED = {
    "antigravity": lambda path: AntigravityAdapter(
        working_dir=path, session_store_path=f"{path}/sessions.json"
    ),
    "callable": lambda path: CallableAdapter(func=lambda inputs: "", streaming=True),
    "crewai": lambda path: CrewAIAdapter(crew=object()),
    "deepseek-harness-headless": lambda path: DeepSeekHarnessHeadlessAdapter(
        working_dir=path, dsh_home=path
    ),
    "hermes": lambda path: HermesAdapter(),
    "langchain": lambda path: LangChainAdapter(runnable=object(), streaming=True),
    "langgraph": lambda path: LangGraphAdapter(graph=object(), streaming=True),
    "n8n": lambda path: N8nAdapter(webhook_url="http://n8n.test/webhook"),
    "ollama": lambda path: OllamaAdapter(),
    "openclaw": lambda path: OpenClawAdapter(working_directory=path),
}


@pytest.fixture
async def serve():
    async with AsyncExitStack() as stack:

        async def start(adapter):
            app = to_a2a(adapter)
            await stack.enter_async_context(app.router.lifespan_context(app))
            transport = httpx.ASGITransport(app=app)
            return await stack.enter_async_context(
                httpx.AsyncClient(transport=transport, base_url="http://testserver")
            )

        yield start


def _record_runs(monkeypatch, adapter):
    runs = []

    async def invoke(user_input, context_id=None, **kwargs):
        runs.append(user_input)
        return "ran"

    async def stream(user_input, context_id=None, **kwargs):
        runs.append(user_input)
        yield "ran"

    monkeypatch.setattr(adapter, "invoke", invoke)
    monkeypatch.setattr(adapter, "stream", stream)
    return runs


async def _final(client, parts, streaming):
    if not streaming:
        return (await send(client, parts))["status"]
    events = []
    await stream(client, parts, events)
    return final_status(events)


@pytest.mark.parametrize("name", UNSUPPORTED)
async def test_file_fails_the_task_before_the_agent_runs(serve, monkeypatch, tmp_path, name):
    adapter = UNSUPPORTED[name](str(tmp_path))
    runs = _record_runs(monkeypatch, adapter)
    client = await serve(adapter)

    # The server refuses SendStreamingMessage when the card has no streaming.
    for streaming in (False, True) if adapter.supports_streaming() else (False,):
        for label, parts in MESSAGES.items():
            status = await _final(client, parts, streaming)
            assert runs == [], f"{label}: the agent ran"
            assert status["state"] == "TASK_STATE_FAILED", label
            assert status_text(status) == REJECTED, label

    # Text-only turns, data parts included, still reach the agent.
    await expect_reply(client, "hello", "ran")
    await expect_reply(client, [TEXT, {"data": {"page": 1}}], "ran")
    assert runs == ["hello", "Summarise this"]


@pytest.mark.parametrize(
    ("parts", "error"),
    [
        ([TEXT, URL], "URL attachments are not supported. Send inline files instead."),
        ([TEXT, RAW], "Missing or unsupported file MIME type."),
        (
            [TEXT, raw_part(b"x" * (3 * 1024 * 1024 + 1), "text/plain")],
            "Each file is limited to 3145728 bytes.",
        ),
        (
            [raw_part(b"hello", "text/plain")],
            "Antigravity requires a text prompt alongside files.",
        ),
    ],
    ids=["url", "type", "oversized", "file only"],
)
async def test_enabled_antigravity_tells_the_client_why(serve, monkeypatch, tmp_path, parts, error):
    spawns = []

    async def spawn(*argv, **kwargs):
        spawns.append(argv)
        raise OSError("no agent here")

    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", spawn)
    adapter = AntigravityAdapter(
        str(tmp_path), session_store_path=f"{tmp_path}/sessions.json", file_input=True
    )
    client = await serve(adapter)
    for streaming in (False, True):
        status = await _final(client, parts, streaming)
        assert status["state"] == "TASK_STATE_FAILED"
        assert status_text(status) == f"Agent execution failed: {error}"
    assert spawns == [] and list(tmp_path.iterdir()) == []


def test_every_builtin_adapter_is_covered():
    """A new built-in must reject files (add it above) or handle them itself."""
    handles_files = {"claude-code", "codex", "deepseek-harness", "omp", "pi"}
    assert set(UNSUPPORTED) | handles_files == set(_BUILTIN_MAP)


@pytest.mark.parametrize("parts", [[TEXT, RAW], [RAW], [URL]], ids=["text", "raw", "url"])
async def test_custom_adapter_still_reads_file_parts(serve, parts):
    class Reader(BaseA2AAdapter):
        async def invoke(self, user_input, context_id=None, **kwargs):
            sent = kwargs["context"].message.parts
            return ",".join(part.WhichOneof("content") for part in sent)

    client = await serve(Reader())
    await expect_reply(client, parts, ",".join(next(iter(part)) for part in parts))


@pytest.mark.parametrize("name", ["callable", "n8n"])
async def test_builtin_subclass_can_opt_out(serve, tmp_path, name):
    builtin = type(UNSUPPORTED[name](str(tmp_path)))
    config = {"n8n": {"webhook_url": "http://n8n.test/webhook"}, "callable": {"func": str}}

    class Reader(builtin):
        _rejects_attachments = False

        async def invoke(self, user_input, context_id=None, **kwargs):
            return str(len(kwargs["context"].message.parts))

    client = await serve(Reader(**config[name]))
    await expect_reply(client, [TEXT, RAW], "2")


async def test_n8n_multimodal_mode_still_sends_files(serve):
    payloads = []

    def webhook(request):
        payloads.append(request.read())
        return httpx.Response(200, json={"output": "done"})

    adapter = N8nAdapter(webhook_url="http://n8n.test/webhook", multimodal_mode=True)
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(webhook))
    client = await serve(adapter)

    await expect_reply(client, [TEXT, RAW], "done")
    await expect_reply(client, [URL], "done")
    assert RAW["raw"].encode() in payloads[0]
    assert URL["url"].encode() in payloads[1]
