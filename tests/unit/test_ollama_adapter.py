"""Tests for OllamaClient and OllamaAdapter (v0.2)."""

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from a2a_adapter.integrations.ollama import OllamaAdapter, OllamaClient

# ══════════════════════════════════════════════════════════════
# OllamaClient tests
# ══════════════════════════════════════════════════════════════


@pytest.fixture
def client():
    return OllamaClient(
        model="llama3.2",
        system_prompt="You are helpful.",
        temperature=0.5,
    )


@pytest.fixture
def client_no_system():
    return OllamaClient(model="mistral")


class TestBuildPayload:
    def test_basic_payload(self, client_no_system):
        payload = client_no_system._build_payload("Hello", stream=False)
        assert payload["model"] == "mistral"
        assert payload["stream"] is False
        assert len(payload["messages"]) == 1
        assert payload["messages"][0] == {"role": "user", "content": "Hello"}
        assert "options" not in payload

    def test_payload_with_system_prompt(self, client):
        payload = client._build_payload("Hi", stream=True)
        assert payload["stream"] is True
        assert len(payload["messages"]) == 2
        assert payload["messages"][0]["role"] == "system"
        assert payload["messages"][0]["content"] == "You are helpful."
        assert payload["messages"][1] == {"role": "user", "content": "Hi"}

    def test_payload_with_temperature(self, client):
        payload = client._build_payload("test", stream=False)
        assert payload["options"]["temperature"] == 0.5

    def test_payload_with_keep_alive(self):
        c = OllamaClient(model="x", keep_alive="10m")
        payload = c._build_payload("test", stream=False)
        assert payload["keep_alive"] == "10m"


class TestClientChat:
    @pytest.mark.asyncio
    async def test_chat_success(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "message": {"role": "assistant", "content": "Hello there!"},
            "done": True,
        }

        mock_http = AsyncMock()
        mock_http.post = AsyncMock(return_value=mock_response)
        client._client = mock_http

        result = await client.chat("Hi")
        assert result == "Hello there!"
        mock_http.post.assert_called_once()
        call_kwargs = mock_http.post.call_args
        assert call_kwargs[1]["json"]["stream"] is False

    @pytest.mark.asyncio
    async def test_chat_connection_error(self, client):
        mock_http = AsyncMock()
        mock_http.post = AsyncMock(side_effect=httpx.ConnectError("refused"))
        client._client = mock_http

        with pytest.raises(RuntimeError, match="Cannot connect to Ollama"):
            await client.chat("Hi")

    @pytest.mark.asyncio
    async def test_chat_http_error(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.text = '{"error": "model not found"}'
        mock_response.json.return_value = {"error": "model not found"}
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Not Found", request=MagicMock(), response=mock_response
        )

        mock_http = AsyncMock()
        mock_http.post = AsyncMock(return_value=mock_response)
        client._client = mock_http

        with pytest.raises(RuntimeError, match="Ollama error for model.*model not found"):
            await client.chat("Hi")


class TestClientStream:
    @pytest.mark.asyncio
    async def test_chat_stream_success(self, client):
        lines = [
            json.dumps({"message": {"content": "Hello"}, "done": False}) + "\n",
            json.dumps({"message": {"content": " world"}, "done": False}) + "\n",
            json.dumps({"message": {"content": ""}, "done": True}),
        ]

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.aiter_text = MagicMock(return_value=_async_iter(lines))
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_http = AsyncMock()
        mock_http.stream = MagicMock(return_value=mock_response)
        client._client = mock_http

        chunks = []
        async for chunk in client.chat_stream("Hi"):
            chunks.append(chunk)
        assert chunks == ["Hello", " world"]

    @pytest.mark.asyncio
    async def test_chat_stream_connection_error(self, client):
        mock_response = AsyncMock()
        mock_response.__aenter__ = AsyncMock(side_effect=httpx.ConnectError("refused"))
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_http = AsyncMock()
        mock_http.stream = MagicMock(return_value=mock_response)
        client._client = mock_http

        with pytest.raises(RuntimeError, match="Cannot connect to Ollama"):
            async for _ in client.chat_stream("Hi"):
                pass


class TestClientClose:
    @pytest.mark.asyncio
    async def test_close(self, client):
        mock_http = AsyncMock()
        client._client = mock_http
        await client.close()
        mock_http.aclose.assert_called_once()
        assert client._client is None

    @pytest.mark.asyncio
    async def test_close_no_client(self, client):
        await client.close()  # Should not raise


# ══════════════════════════════════════════════════════════════
# OllamaAdapter tests
# ══════════════════════════════════════════════════════════════


@pytest.fixture
def mock_client():
    """OllamaClient with mocked methods."""
    c = MagicMock(spec=OllamaClient)
    c.chat = AsyncMock(return_value="Hello there!")
    c.close = AsyncMock()
    return c


@pytest.fixture
def adapter(mock_client):
    return OllamaAdapter(
        client=mock_client,
        name="Test Ollama",
        description="Test adapter",
    )


class TestAdapterWithClient:
    """Test that OllamaAdapter correctly delegates to OllamaClient."""

    @pytest.mark.asyncio
    async def test_invoke_delegates_to_client(self, adapter, mock_client):
        result = await adapter.invoke("Hi")
        assert result == "Hello there!"
        mock_client.chat.assert_called_once_with("Hi")

    @pytest.mark.asyncio
    async def test_stream_delegates_to_client(self, adapter, mock_client):
        mock_client.chat_stream = MagicMock(return_value=_async_iter(["Hello", " world"]))
        chunks = []
        async for chunk in adapter.stream("Hi"):
            chunks.append(chunk)
        assert chunks == ["Hello", " world"]
        mock_client.chat_stream.assert_called_once_with("Hi")

    @pytest.mark.asyncio
    async def test_close_delegates_to_client(self, adapter, mock_client):
        await adapter.close()
        mock_client.close.assert_called_once()


class TestAdapterConvenienceConstructor:
    """Test that OllamaAdapter can be created with convenience params."""

    def test_creates_client_from_params(self):
        adapter = OllamaAdapter(
            model="codellama",
            base_url="http://custom:11434",
            system_prompt="Be concise.",
            temperature=0.3,
        )
        assert isinstance(adapter.client, OllamaClient)
        assert adapter.client.model == "codellama"
        assert adapter.client.base_url == "http://custom:11434"
        assert adapter.client.system_prompt == "Be concise."
        assert adapter.client.temperature == 0.3

    def test_explicit_client_takes_precedence(self):
        explicit = OllamaClient(model="phi3")
        adapter = OllamaAdapter(client=explicit, model="ignored")
        assert adapter.client is explicit
        assert adapter.client.model == "phi3"


class TestAdapterMetadata:
    def test_default_metadata(self):
        a = OllamaAdapter(model="codellama")
        meta = a.get_metadata()
        assert meta.name == "OllamaAdapter"
        assert meta.streaming is True

    def test_custom_metadata(self):
        a = OllamaAdapter(
            model="x",
            name="Test Ollama",
            description="Test adapter",
        )
        meta = a.get_metadata()
        assert meta.name == "Test Ollama"
        assert meta.description == "Test adapter"
        assert meta.streaming is True

    def test_supports_streaming(self, adapter):
        assert adapter.supports_streaming() is True

    def test_model_not_leaked_in_metadata(self):
        a = OllamaAdapter(model="llama3.2")
        meta = a.get_metadata()
        assert "llama3.2" not in meta.name
        assert "llama3.2" not in meta.description


class TestLoading:
    def test_load_adapter(self):
        from a2a_adapter import load_adapter

        adapter = load_adapter({"adapter": "ollama", "model": "phi3"})
        assert isinstance(adapter, OllamaAdapter)
        assert adapter.client.model == "phi3"


# ──── Helpers ────


async def _async_iter(items):
    for item in items:
        yield item


# ══════════════════════════════════════════════════════════════
# chat_stream error handling
# ══════════════════════════════════════════════════════════════


def _streaming_client(body: bytes, status: int = 200) -> OllamaClient:
    client = OllamaClient(model="llama3.2")
    client._client = httpx.AsyncClient(
        # stream=, not content=: like the network, the body starts unread.
        transport=httpx.MockTransport(
            lambda request: httpx.Response(status, stream=httpx.ByteStream(body))
        )
    )
    return client


def _ndjson(*lines) -> bytes:
    return b"".join(
        (line if isinstance(line, bytes) else json.dumps(line).encode()) + b"\n" for line in lines
    )


_TOKEN = {"message": {"content": "partial"}, "done": False}
_DONE = {"message": {"content": ""}, "done": True}


class TestChatStreamErrors:
    async def _collect(self, client):
        return [token async for token in client.chat_stream("hi")]

    async def test_a_mid_stream_error_line_raises(self):
        client = _streaming_client(_ndjson(_TOKEN, {"error": "model crashed"}))
        tokens = []
        with pytest.raises(RuntimeError, match="Ollama error for model 'llama3.2': model crashed"):
            async for token in client.chat_stream("hi"):
                tokens.append(token)
        assert tokens == ["partial"]

    async def test_a_mid_stream_error_fails_the_task(self):
        from a2a.server.context import ServerCallContext
        from a2a.server.request_handlers import DefaultRequestHandler
        from a2a.server.tasks import InMemoryTaskStore
        from a2a.types import GetTaskRequest, Message, Part, Role, SendMessageRequest, TaskState

        from a2a_adapter.executor import AdapterAgentExecutor
        from a2a_adapter.server import build_agent_card

        adapter = OllamaAdapter(client=_streaming_client(_ndjson(_TOKEN, {"error": "crashed"})))
        handler = DefaultRequestHandler(
            AdapterAgentExecutor(adapter),
            InMemoryTaskStore(),
            build_agent_card(adapter),
        )
        call = ServerCallContext()
        message = Message(role=Role.ROLE_USER, message_id="m1", parts=[Part(text="hi")])
        result = await handler.on_message_send(SendMessageRequest(message=message), call)
        stored = await handler.on_get_task(GetTaskRequest(id=result.id), call)
        assert stored.status.state == TaskState.TASK_STATE_FAILED

    @pytest.mark.parametrize("line", [[1, 2], "text", 7, None])
    async def test_non_dict_lines_are_skipped(self, line):
        client = _streaming_client(_ndjson(_TOKEN, line, _DONE))
        assert await self._collect(client) == ["partial"]

    @pytest.mark.parametrize("char", ["\u2028", "\u2029", "\x85"])
    @pytest.mark.parametrize("size", [1, 1000])
    async def test_unicode_line_breaks_do_not_cut_a_record(self, char, size):
        records = [{"message": {"content": f"a{char}b"}, "done": False}, _DONE]
        # No newline after the last record; size 1 also cuts inside a character.
        body = "\r\n".join(json.dumps(r, ensure_ascii=False) for r in records).encode()

        async def network():
            for start in range(0, len(body), size):
                yield body[start : start + size]

        client = OllamaClient(model="llama3.2")
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=network()))
        )
        assert await self._collect(client) == [f"a{char}b"]

    async def test_a_null_message_is_skipped(self):
        client = _streaming_client(_ndjson({"message": None}, _TOKEN, _DONE))
        assert await self._collect(client) == ["partial"]

    async def test_an_all_garbage_stream_raises(self):
        client = _streaming_client(b"not json\nstill not\n")
        with pytest.raises(RuntimeError, match="ended before it was done"):
            await self._collect(client)

    async def test_eof_without_done_raises(self):
        client = _streaming_client(_ndjson(_TOKEN))
        with pytest.raises(RuntimeError, match="ended before it was done"):
            await self._collect(client)

    async def test_a_streaming_404_carries_ollamas_error_text(self):
        client = _streaming_client(_ndjson({"error": "model 'x' not found"}), status=404)
        with pytest.raises(RuntimeError, match="model 'x' not found"):
            await self._collect(client)
