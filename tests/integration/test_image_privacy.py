"""Exercise the SDK's real dispatchers, task workers and SSE response loggers."""

import asyncio
import io
import json
import logging

import httpx
import pytest

from a2a_adapter import BaseA2AAdapter, ClaudeCodeAdapter, N8nAdapter, build_agent_card, to_a2a
from a2a_adapter.server import serve_agent
from a2a_adapter.terminal import ActivityLog, Verbosity
from tests.e2e.contracts import expect_reply, expect_stream, raw_part
from tests.e2e.harness import V1, message, rpc

_MARKER = "PRIVATE_ATTACHMENT_SENTINEL"
_RAW = raw_part(_MARKER.encode(), "image/png")
_DISPATCHER = "a2a.server.routes.jsonrpc_dispatcher"


class _Reader(BaseA2AAdapter):
    def __init__(self):
        self.images = []

    async def invoke(self, user_input, context_id=None, **kwargs):
        for part in kwargs["context"].message.parts:
            if part.HasField("raw"):
                self.images.append(part.raw)
        return "model answer"

    async def stream(self, user_input, context_id=None, **kwargs):
        yield await self.invoke(user_input, context_id, **kwargs)


def _client(adapter, rail=None, **kwargs):
    activity = ActivityLog(rail, color=False, verbosity=Verbosity.DEBUG) if rail else None
    app = to_a2a(adapter, activity=activity, expose_error_details=True, **kwargs)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


@pytest.fixture
def diagnostics(caplog, capsys):
    rail = io.StringIO()
    direct = io.StringIO()
    handler = logging.StreamHandler(direct)
    loggers = [
        logging.getLogger(name)
        for name in (
            _DISPATCHER,
            "a2a.compat.v0_3.jsonrpc_adapter",
            "a2a.utils.error_handlers",
            "a2a.server.agent_execution.active_task",
            "sse_starlette.sse",
        )
    ]
    caplog.set_level(logging.DEBUG)
    for logger in loggers:
        logger.addHandler(handler)
    try:
        yield rail, direct
    finally:
        for logger in loggers:
            logger.removeHandler(handler)
    out, err = capsys.readouterr()
    for text in (caplog.text, direct.getvalue(), rail.getvalue(), out, err):
        assert _MARKER not in text
        assert _RAW["raw"] not in text


async def test_raw_input_and_sse_stay_on_the_wire_only(diagnostics):
    rail, _ = diagnostics
    adapter = _Reader()
    async with _client(adapter, rail) as client:
        await expect_reply(client, [_RAW], "model answer")
        await expect_stream(client, [_RAW], "model answer")
    assert adapter.images == [_MARKER.encode()] * 2
    assert "model answer" in rail.getvalue()


async def test_legacy_file_conversion_preserves_the_attachment(diagnostics):
    rail, _ = diagnostics
    adapter = _Reader()
    part = {"kind": "file", "file": {"bytes": _RAW["raw"], "mimeType": "image/png"}}
    params = {"message": {"role": "user", "messageId": "m", "parts": [part]}}
    async with _client(adapter, rail) as client:
        response = await client.post("/", json=rpc("message/send", params))
    assert response.json()["result"]["status"]["state"] == "completed"
    assert adapter.images == [_MARKER.encode()]


async def test_legacy_stream_preserves_non_json_control_events():
    from a2a_adapter._sdk_privacy import _legacy_events

    async def events():
        yield {"comment": "keepalive"}
        yield {"event": "ping", "data": b"ping"}

    assert [event async for event in _legacy_events(events(), rpc=True)] == [
        {"comment": "keepalive"},
        {"event": "ping", "data": b"ping"},
    ]


async def test_legacy_stream_attachment_conversion_failure_is_sanitized(diagnostics):
    rail, _ = diagnostics
    # Valid v0.3 envelope; conversion fails inside the iterator, after SSE headers.
    part = {"kind": "file", "file": {"bytes": "A", "name": _MARKER, "mimeType": "image/png"}}
    params = {"message": {"role": "user", "messageId": "m", "parts": [part]}}
    body = rpc("message/stream", params)
    adapter = _Reader()
    async with _client(adapter, rail) as client:
        response = await client.post("/", json=body)
    assert response.headers["content-type"].startswith("text/event-stream")
    (event,) = [
        json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")
    ]
    assert event["id"] == body["id"]
    assert event["error"] == {"code": -32603, "message": "Internal error"}
    assert _MARKER not in response.text and not adapter.images


# protobuf includes the metadata in its error, Pydantic all three.
_BAD_FIELDS = [{"role": _MARKER}, {"messageId": [_MARKER]}, {"metadata": _MARKER}]


@pytest.mark.parametrize("method", ["SendMessage", "SendStreamingMessage", "message/send"])
@pytest.mark.parametrize("file", [True, False], ids=["file", "text"])
@pytest.mark.parametrize("bad", _BAD_FIELDS, ids=lambda bad: next(iter(bad)))
async def test_invalid_params_keep_request_id_and_error_code(method, file, bad, diagnostics):
    rail, _ = diagnostics
    adapter = _Reader()
    legacy = method == "message/send"
    part = {"kind": "file", "file": {"bytes": [_MARKER]}} if legacy else _RAW
    params = message([part] if file else _MARKER)
    params["message"].update(bad)
    body = rpc(method, params)
    # The debug display shows the text of a message on purpose, but never a file.
    async with _client(adapter, rail if file else None) as client:
        response = await client.post("/", json=body, headers={} if legacy else V1)
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == body["id"]
    assert data["error"]["code"] == -32602
    assert data["error"]["message"]
    assert _MARKER not in response.text and _RAW["raw"] not in response.text
    assert adapter.images == []


@pytest.mark.parametrize("path", ["/message:send", "/message:stream", "/tenant/message:send"])
@pytest.mark.parametrize("bad", _BAD_FIELDS, ids=lambda bad: next(iter(bad)))
async def test_rest_parse_error_contains_no_untrusted_detail(path, bad, diagnostics):
    rail, _ = diagnostics
    params = message([_RAW])
    params["message"].update(bad)
    async with _client(_Reader(), rail) as client:
        response = await client.post(path, json=params, headers=V1)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == 400
    assert _MARKER not in response.text and _RAW["raw"] not in response.text


@pytest.mark.parametrize("code", [-32602, -32603])
def test_only_a_text_written_for_the_client_is_kept(code):
    from a2a_adapter._sdk_privacy import _rpc_error

    data = {"error": {"code": code, "message": _MARKER, "data": [{"metadata": {}}]}}
    # The SDK uses -32603 for str(exception).
    assert _rpc_error(data, attachment=False) is (code == -32603)
    assert (_MARKER in data["error"]["message"]) is (code == -32602)


@pytest.mark.parametrize("path", ["/", "/v1/message:send", "/v1/message:stream"])
async def test_malformed_json_is_not_dumped(path, diagnostics):
    rail, _ = diagnostics
    async with _client(_Reader(), rail) as client:
        response = await client.post(path, content=b'{"raw":"' + _MARKER.encode())
    assert _MARKER not in response.text
    if path == "/":
        assert response.json()["error"]["code"] == -32700
    else:
        assert "error" in response.text


async def test_concurrent_apps_leave_other_logger_users_alone(diagnostics):
    _, direct = diagnostics
    entered = asyncio.Event()
    release = asyncio.Event()

    class WaitingReader(_Reader):
        async def invoke(self, *args, **kwargs):
            entered.set()
            await release.wait()
            return await super().invoke(*args, **kwargs)

    logger = logging.getLogger(_DISPATCHER)
    async with _client(WaitingReader()) as first, _client(_Reader()) as second:
        async with asyncio.timeout(5):
            pending = asyncio.create_task(expect_reply(first, [_RAW], "model answer"))
            try:
                await entered.wait()
                await expect_reply(second, [_RAW], "model answer")
                logger.debug("Request body: %s", {"other": "outside both apps"})
            finally:
                release.set()
                await pending
    assert "outside both apps" in direct.getvalue()


@pytest.mark.parametrize("mode", ["image/jpeg", "image/*", "*/*", "*", "*/png", "image"])
def test_disabled_card_cannot_claim_images(tmp_path, mode):
    adapter = ClaudeCodeAdapter(str(tmp_path), skills=[{"input_modes": [mode]}])
    with pytest.raises(ValueError, match="image input policy"):
        build_agent_card(adapter)


@pytest.mark.parametrize("entry", [to_a2a, serve_agent])
@pytest.mark.parametrize("skill", [True, False])
def test_prebuilt_card_cannot_exceed_enabled_policy(tmp_path, monkeypatch, entry, skill):
    monkeypatch.setattr("uvicorn.Server.run", lambda _self: pytest.fail("server started"))
    adapter = ClaudeCodeAdapter(str(tmp_path), image_input=True, image_mime_types=["image/png"])
    card = build_agent_card(adapter)
    modes = card.skills.add(id="bad").input_modes if skill else card.default_input_modes
    modes.append("image/gif")
    with pytest.raises(ValueError, match="image input policy"):
        entry(adapter, agent_card=card)


async def test_signed_card_can_advertise_a_subset_without_rewriting_skills(tmp_path):
    adapter = ClaudeCodeAdapter(
        str(tmp_path),
        image_input=True,
        image_mime_types=["image/png", "image/jpeg"],
        skills=[{"id": "inherit"}, {"id": "photo", "input_modes": ["image/jpeg"]}],
    )
    card = build_agent_card(adapter, signatures=[{"protected": "e30", "signature": "c2ln"}])
    card.default_input_modes[:] = ["text", "image/png"]
    before = card.SerializeToString()
    async with _client(adapter, agent_card=card) as client:
        served = (await client.get("/.well-known/agent-card.json")).json()
    assert served["defaultInputModes"] == ["text", "image/png"]
    assert served["skills"][1]["inputModes"] == ["image/jpeg"]
    assert served["signatures"][0]["signature"] == "c2ln"
    assert card.SerializeToString() == before


async def test_unrelated_adapters_can_still_serve_image_wildcards():
    adapter = N8nAdapter(
        webhook_url="https://example.invalid/hook",
        multimodal_mode=True,
        supported_input_types=["image/*"],
    )
    card = build_agent_card(adapter)
    async with _client(adapter, agent_card=card) as client:
        served = (await client.get("/.well-known/agent-card.json")).json()
    assert "image/*" in served["defaultInputModes"]
