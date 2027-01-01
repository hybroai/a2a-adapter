"""Files sent to an adapter that can't read them, through the real in-process ASGI app."""

from contextlib import AsyncExitStack
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest

from a2a_adapter import (
    AntigravityAdapter,
    BaseA2AAdapter,
    CallableAdapter,
    ClaudeCodeAdapter,
    CodexAdapter,
    CrewAIAdapter,
    DeepSeekHarnessAdapter,
    DeepSeekHarnessHeadlessAdapter,
    HermesAdapter,
    LangChainAdapter,
    LangGraphAdapter,
    N8nAdapter,
    OllamaAdapter,
    OmpAdapter,
    OpenClawAdapter,
    PiAdapter,
    to_a2a,
)
from a2a_adapter.loader import _BUILTIN_MAP
from tests.e2e.contracts import expect_refused, expect_reply, raw_part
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

# Real adapters with image and file input off; the recorder below replaces only what would start the agent.
UNSUPPORTED = {
    "antigravity": lambda path: AntigravityAdapter(
        working_dir=path, session_store_path=f"{path}/sessions.json"
    ),
    "callable": lambda path: CallableAdapter(func=lambda inputs: "", streaming=True),
    "claude-code": lambda path: ClaudeCodeAdapter(
        working_dir=path, session_store_path=f"{path}/sessions.json"
    ),
    "codex": lambda path: CodexAdapter(
        working_dir=path, session_store_path=f"{path}/sessions.json"
    ),
    "crewai": lambda path: CrewAIAdapter(crew=object()),
    "deepseek-harness": lambda path: DeepSeekHarnessAdapter(working_dir=path, dsh_home=path),
    "deepseek-harness-headless": lambda path: DeepSeekHarnessHeadlessAdapter(
        working_dir=path, dsh_home=path
    ),
    "hermes": lambda path: HermesAdapter(),
    "langchain": lambda path: LangChainAdapter(runnable=object(), streaming=True),
    "langgraph": lambda path: LangGraphAdapter(graph=object(), streaming=True),
    "n8n": lambda path: N8nAdapter(webhook_url="http://n8n.test/webhook"),
    "ollama": lambda path: OllamaAdapter(),
    "omp": lambda path: OmpAdapter(working_dir=path),
    "openclaw": lambda path: OpenClawAdapter(working_directory=path),
    "pi": lambda path: PiAdapter(working_dir=path),
}


def _hermes(path, **options):
    """Hermes whose agents would write to ``path``, if one were made to run."""

    def run(**call):
        with open(f"{path}/ran", "a") as log:
            log.write("x")
        return {"final_response": "ran"}

    adapter = HermesAdapter(**options)
    adapter._session_db = SimpleNamespace(get_messages_as_conversation=lambda session: [])
    adapter._make_agent = lambda session: SimpleNamespace(
        run_conversation=run, interrupt=lambda: None
    )
    return adapter


# Text files on. State is created when the agent first runs, so a refused message leaves none.
TEXT_FILES = {
    "Antigravity": lambda path: AntigravityAdapter(
        path, file_input=True, session_store_path=f"{path}/state"
    ),
    "Codex": lambda path: CodexAdapter(path, file_input=True, session_store_path=f"{path}/state"),
    "DeepSeek Harness": lambda path: DeepSeekHarnessAdapter(
        path, file_input=True, dsh_home=f"{path}/state"
    ),
    "DeepSeek Harness headless": lambda path: DeepSeekHarnessHeadlessAdapter(
        path, file_input=True, dsh_home=f"{path}/state"
    ),
    "Hermes": lambda path: _hermes(path, file_input=True),
    "OpenClaw": lambda path: OpenClawAdapter(working_directory=path, file_input=True),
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
async def test_file_is_refused_before_a_task_exists(serve, monkeypatch, tmp_path, name):
    adapter = UNSUPPORTED[name](str(tmp_path))
    runs = _record_runs(monkeypatch, adapter)
    client = await serve(adapter)

    # The server refuses SendStreamingMessage when the card has no streaming.
    streaming = ["SendStreamingMessage"] if adapter.supports_streaming() else []
    for method in ["SendMessage", *streaming]:
        for parts in MESSAGES.values():
            error = await expect_refused(client, parts, -32005, method)
            assert error == f"Attachment input is not enabled (part {len(parts)})."
    assert runs == [], "the agent ran"

    # Text-only turns, data parts included, still reach the agent.
    await expect_reply(client, "hello", "ran")
    await expect_reply(client, [TEXT, {"data": {"page": 1}}], "ran")
    assert runs == ["hello", "Summarise this"]


@pytest.mark.parametrize(
    ("parts", "error"),
    [
        ([TEXT, URL], "URL attachments are not supported. Send inline files instead."),
        ([TEXT, raw_part(b"PK", "application/zip")], "Missing or unsupported file MIME type."),
        (
            [TEXT, raw_part(b"x" * (3 * 1024 * 1024 + 1), "text/plain")],
            "Each file is limited to 3145728 bytes.",
        ),
        (
            [raw_part(b"hello", "text/plain")],
            "{agent} requires a text prompt alongside files.",
        ),
    ],
    ids=["url", "type", "oversized", "file only"],
)
@pytest.mark.parametrize("name", TEXT_FILES)
async def test_enabled_text_files_tell_the_client_why(
    serve, monkeypatch, tmp_path, name, parts, error
):
    spawns = []

    async def spawn(*argv, **kwargs):
        spawns.append(argv)
        raise OSError("no agent here")

    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", spawn)
    adapter = TEXT_FILES[name](str(tmp_path))
    error = error.format(agent=name.removesuffix(" headless"))
    client = await serve(adapter)
    for streaming in (False, True) if adapter.supports_streaming() else (False,):
        status = await _final(client, parts, streaming)
        assert status["state"] == "TASK_STATE_FAILED"
        assert status_text(status) == f"Agent execution failed: {error}"
    assert spawns == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("parts", "error"),
    [
        ([TEXT, URL], "URL attachments are not supported. Send inline files instead."),
        ([TEXT, RAW], "Invalid, truncated, or incorrectly labeled PDF."),
        ([TEXT, raw_part(b"PK", "application/zip")], "Missing or unsupported file MIME type."),
        (
            [raw_part(b"%PDF-1.7" + b" " * (10 * 1024 * 1024) + b"%%EOF", "application/pdf")],
            "Each PDF is limited to 10485760 bytes.",
        ),
        # Nothing wrong with these: they get as far as starting Claude Code.
        ([raw_part(b"%PDF-1.7\n%%EOF", "application/pdf")], None),
        ([TEXT, raw_part(b"a,b", "text/csv")], None),
    ],
    ids=["url", "truncated", "type", "oversized", "pdf", "text file"],
)
async def test_claude_with_only_files_on(serve, monkeypatch, tmp_path, parts, error):
    spawns = []

    async def spawn(*argv, **kwargs):
        spawns.append(argv)
        raise OSError("no agent here")

    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", spawn)
    adapter = ClaudeCodeAdapter(
        str(tmp_path), session_store_path=f"{tmp_path}/sessions.json", file_input=True
    )
    client = await serve(adapter)
    for streaming in (False, True):
        status = await _final(client, parts, streaming)
        assert status["state"] == "TASK_STATE_FAILED"
        if error is not None:
            assert status_text(status) == f"Agent execution failed: {error}"
    assert len(spawns) == (0 if error else 2)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("option", ["file_input", "image_input"])
async def test_antigravity_with_one_option_on(serve, monkeypatch, tmp_path, option, streaming):
    spawns = []

    async def spawn(*argv, **kwargs):
        spawns.append(argv)
        raise OSError("no agent here")

    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", spawn)
    pdf = raw_part(b"%PDF-1.7\n%%EOF", "application/pdf")
    good, bad, error = pdf, RAW, "Invalid, truncated, or incorrectly labeled PDF."
    if option == "image_input":
        image = pytest.importorskip("PIL.Image")
        buffer = BytesIO()
        image.new("RGB", (3, 2)).save(buffer, "PNG")
        good, bad = raw_part(buffer.getvalue(), "image/png"), pdf
        error = "Missing or unsupported image MIME type."
    adapter = AntigravityAdapter(
        str(tmp_path), session_store_path=f"{tmp_path}/sessions.json", **{option: True}
    )
    client = await serve(adapter)
    status = await _final(client, [TEXT, bad], streaming)
    assert status["state"] == "TASK_STATE_FAILED"
    assert status_text(status) == f"Agent execution failed: {error}"
    assert spawns == []
    # Nothing wrong with this one: it gets as far as starting agy.
    assert (await _final(client, [TEXT, good], streaming))["state"] == "TASK_STATE_FAILED"
    assert len(spawns) == 1 and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "build",
    [
        lambda path: DeepSeekHarnessHeadlessAdapter(
            f"{path}/project", dsh_home=f"{path}/home", image_input=True
        ),
        lambda path: OpenClawAdapter(working_directory=f"{path}/project", image_input=True),
    ],
    ids=["deepseek-harness-headless", "openclaw"],
)
async def test_saved_images_with_only_images_on(serve, monkeypatch, tmp_path, build):
    image = pytest.importorskip("PIL.Image")
    buffer = BytesIO()
    image.new("RGB", (3, 2)).save(buffer, "PNG")
    spawns = []

    async def spawn(*argv, **kwargs):
        spawns.append([path.name for path in (tmp_path / "project").glob(".a2a-files-*/[0-9]*")])
        raise OSError("no agent here")

    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", spawn)
    (tmp_path / "project").mkdir()
    client = await serve(build(tmp_path))
    status = await _final(client, [TEXT, raw_part(b"a,b", "text/csv")], streaming=False)
    assert status["state"] == "TASK_STATE_FAILED" and spawns == []
    error = "Missing or unsupported image MIME type."
    assert status_text(status) == f"Agent execution failed: {error}"
    # Nothing wrong with this one: it gets as far as starting the agent.
    png = raw_part(buffer.getvalue(), "image/png")
    status = await _final(client, [TEXT, png], streaming=False)
    assert status["state"] == "TASK_STATE_FAILED" and spawns == [["0.png"]]
    assert list((tmp_path / "project").iterdir()) == []


@pytest.mark.parametrize("streaming", [False, True])
async def test_hermes_with_only_images_on(serve, tmp_path, streaming):
    image = pytest.importorskip("PIL.Image")
    buffer = BytesIO()
    image.new("RGB", (3, 2)).save(buffer, "PNG")
    client = await serve(_hermes(str(tmp_path), image_input=True))
    status = await _final(client, [TEXT, raw_part(b"a,b", "text/csv")], streaming)
    assert status["state"] == "TASK_STATE_FAILED"
    error = "Missing or unsupported image MIME type."
    assert status_text(status) == f"Agent execution failed: {error}"
    assert list(tmp_path.iterdir()) == []
    # Nothing wrong with this one: it reaches the agent.
    status = await _final(client, [TEXT, raw_part(buffer.getvalue(), "image/png")], streaming)
    assert status["state"] == "TASK_STATE_COMPLETED"
    assert (tmp_path / "ran").read_text() == "x"


def test_every_builtin_adapter_is_covered():
    """A new built-in must refuse files unless an option turns them on: add it above."""
    assert set(UNSUPPORTED) == set(_BUILTIN_MAP)


@pytest.mark.parametrize("parts", [[TEXT, RAW], [RAW], [URL]], ids=["text", "raw", "url"])
async def test_custom_adapter_still_reads_file_parts(serve, parts):
    class Reader(BaseA2AAdapter):
        async def invoke(self, user_input, context_id=None, **kwargs):
            sent = kwargs["context"].message.parts
            return ",".join(part.WhichOneof("content") for part in sent)

    client = await serve(Reader())
    await expect_reply(client, parts, ",".join(next(iter(part)) for part in parts))


@pytest.mark.parametrize("name", ["callable", "claude-code", "n8n"])
async def test_builtin_subclass_can_opt_out(serve, tmp_path, name):
    builtin = type(UNSUPPORTED[name](str(tmp_path)))
    config = {
        "callable": {"func": str},
        "claude-code": {"working_dir": str(tmp_path)},
        "n8n": {"webhook_url": "http://n8n.test/webhook"},
    }

    class Reader(builtin):
        _rejects_attachments = False

        def supports_streaming(self):
            return False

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
