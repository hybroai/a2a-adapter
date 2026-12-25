"""What the A2A 1.0 spec asks of the server beyond the SDK, through the real app."""

import asyncio
import json
import logging

import httpx
import pytest
from a2a.compat.v0_3.jsonrpc_adapter import JSONRPC03Adapter

from a2a_adapter import BaseA2AAdapter, InputRequired, server, to_a2a
from a2a_adapter.base_adapter import AgentMessages
from tests.e2e.contracts import raw_part
from tests.e2e.harness import V1, call, message, rpc, send, status_text, stream


class Agent(BaseA2AAdapter):
    def __init__(self) -> None:
        self.ran: list[str] = []

    async def invoke(self, user_input, context_id=None, **kwargs):
        self.ran.append(user_input)
        return "answer"

    async def stream(self, user_input, context_id=None, **kwargs):
        yield await self.invoke(user_input, context_id, **kwargs)


@pytest.fixture
async def serve():
    clients = []

    def start(agent: BaseA2AAdapter, **options) -> httpx.AsyncClient:
        transport = httpx.ASGITransport(app=to_a2a(agent, **options))
        clients.append(httpx.AsyncClient(transport=transport, base_url="http://testserver"))
        return clients[-1]

    yield start
    for client in clients:
        await client.aclose()


# ──── An inline push config while push is off ────


@pytest.mark.parametrize("config", [{"url": "https://example.com/hook"}, {}], ids=["url", "empty"])
@pytest.mark.parametrize("method", ["SendMessage", "SendStreamingMessage"])
async def test_inline_push_config_is_refused_when_push_is_off(serve, method, config):
    agent = Agent()
    client = serve(agent)
    params = message("hi") | {"configuration": {"taskPushNotificationConfig": config}}
    response = await client.post("/", json=rpc(method, params), headers=V1)
    assert response.json()["error"]["code"] == -32003
    assert agent.ran == []
    assert (await call(client, "ListTasks", {}))["tasks"] == []


async def test_a_server_without_streaming_says_so_first(serve):
    config = {"taskPushNotificationConfig": {"url": "https://example.com/hook"}}
    params = message("hi") | {"configuration": config}
    client = serve(Agent(), streaming=False)
    response = await client.post("/", json=rpc("SendStreamingMessage", params), headers=V1)
    assert response.json()["error"]["code"] == -32004


@pytest.mark.parametrize("path", ["/message:send", "/message:stream"])
async def test_rest_inline_push_config_is_refused(serve, path):
    agent = Agent()
    config = {"taskPushNotificationConfig": {"url": "https://example.com/hook"}}
    params = message("hi") | {"configuration": config}
    response = await serve(agent).post(path, json=params, headers=V1)
    assert response.status_code == 400
    assert response.json()["error"]["details"][0]["reason"] == "PUSH_NOTIFICATION_NOT_SUPPORTED"
    assert agent.ran == []


# ──── 0.3 method names in a 1.x request ────

OLD_NAMES = sorted(JSONRPC03Adapter.METHOD_TO_MODEL)
UNKNOWN = {"code": -32601, "message": "Method not found"}


def _v03_params(method: str) -> dict:
    if method.startswith("message/"):
        parts = [{"kind": "text", "text": "hi"}]
        return {"message": {"role": "user", "messageId": "m", "parts": parts}}
    return {"id": "t"}


@pytest.mark.parametrize(
    ("version", "method"),
    [("1.0", name) for name in OLD_NAMES]
    + [(version, "message/send") for version in ("1", "v1.0", "1.0.3")],
)
async def test_v03_names_under_a_1x_header_are_not_found(serve, version, method):
    agent = Agent()
    body = rpc(method, _v03_params(method))
    response = await serve(agent).post("/", json=body, headers={"A2A-Version": version})
    reply = response.json()
    assert reply["id"] == body["id"]
    assert {key: reply["error"][key] for key in UNKNOWN} == UNKNOWN
    assert agent.ran == []


async def test_unknown_method_is_not_found(serve):
    response = await serve(Agent()).post("/", json=rpc("NoSuchMethod", {}), headers=V1)
    assert response.json()["error"]["code"] == -32601


@pytest.mark.parametrize("headers", [{}, {"A2A-Version": "0.3"}], ids=["none", "0.3"])
@pytest.mark.parametrize("method", OLD_NAMES)
async def test_v03_names_are_found_for_v03_clients(serve, method, headers):
    response = await serve(Agent()).post(
        "/", json=rpc(method, _v03_params(method)), headers=headers
    )
    assert "-32601" not in response.text


# ──── JSON-RPC notifications: requests without an id ────


async def _notify(client, method: str, params, headers: dict = V1) -> httpx.Response:
    body = {"jsonrpc": "2.0", "method": method, "params": params}
    return await client.post("/", json=body, headers=headers)


@pytest.mark.parametrize(
    ("method", "params", "ran"),
    [
        ("GetTask", {"id": "t"}, []),
        ("ListTasks", {}, []),
        ("SendMessage", message("hi"), ["hi"]),
        ("SendMessage", {"message": "bad"}, []),
        ("NoSuchMethod", {}, []),
        ("message/send", _v03_params("message/send"), []),
    ],
    ids=["refused", "answered", "send", "bad-params", "unknown", "v03-name"],
)
async def test_notification_gets_no_body(serve, method, params, ran):
    agent = Agent()
    response = await _notify(serve(agent), method, params)
    assert (response.status_code, response.content) == (204, b"")
    assert agent.ran == ran


async def test_stream_notification_runs_and_frees_its_stream(caplog):
    class Slow(Agent):
        async def stream(self, user_input, context_id=None, **kwargs):
            await asyncio.sleep(0.02)  # still at work when the client has its 204
            yield InputRequired("?") if user_input == "ask" else "answer"

    app = to_a2a(Slow())
    caplog.clear()

    async def notify(method: str, params: dict) -> None:
        response = await _notify(client, method, params)
        assert (response.status_code, response.content) == (204, b"")

    async def reached(state: str) -> str:
        while True:
            (task,) = (await call(client, "ListTasks", {}))["tasks"]
            if task["status"]["state"] == state:
                return task["id"]
            await asyncio.sleep(0.01)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        async with asyncio.timeout(5):
            await notify("SendStreamingMessage", message("ask"))
            task_id = await reached("TASK_STATE_INPUT_REQUIRED")
            await notify("SubscribeToTask", {"id": task_id})
            while app.state.idle_streams():
                await asyncio.sleep(0.01)
            await notify("SendStreamingMessage", message("hi", task_id=task_id))
            await reached("TASK_STATE_COMPLETED")
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []


@pytest.mark.parametrize(
    ("method", "params", "logged"),
    [
        ("GetTask", {"id": "SECRET"}, "GetTask, code -32001"),
        ("SubscribeToTask", {"id": "SECRET"}, "SubscribeToTask, code -32001"),
        ("SECRET", {}, "unknown method, code -32601"),
    ],
)
async def test_failed_notification_is_logged(serve, caplog, method, params, logged):
    await _notify(serve(Agent()), method, params)
    (record,) = [r for r in caplog.records if r.name.startswith("a2a_adapter")]
    assert record.levelno == logging.WARNING
    assert logged in record.getMessage()
    assert "SECRET" not in caplog.text


async def test_null_id_still_gets_a_reply(serve):
    body = rpc("ListTasks", {}) | {"id": None}
    response = await serve(Agent()).post("/", json=body, headers=V1)
    assert response.json()["result"]["tasks"] == []


async def test_a_body_that_is_not_json_rpc_2_still_gets_a_reply(serve):
    body = {"jsonrpc": "1.0", "method": "ListTasks", "params": {}}
    response = await serve(Agent()).post("/", json=body, headers=V1)
    assert response.json()["error"]["code"] == -32600


async def test_v03_request_without_id_keeps_its_error(serve):
    agent = Agent()
    response = await _notify(serve(agent), "message/send", _v03_params("message/send"), {})
    assert response.json()["error"]["code"] == -32602
    assert agent.ran == []


# ──── Files for an agent that reads only text ────


class TextOnly(Agent):
    _rejects_attachments = True


FILE = [{"text": "read this"}, raw_part(b"%PDF-1.4", "application/pdf")]


@pytest.mark.parametrize("path", ["/message:send", "/message:stream"])
async def test_rest_file_is_refused(serve, path):
    agent = TextOnly()
    response = await serve(agent).post(path, json=message(FILE), headers=V1)
    assert response.status_code == 400
    assert response.json()["error"]["details"][0]["reason"] == "CONTENT_TYPE_NOT_SUPPORTED"
    assert agent.ran == []


@pytest.mark.parametrize("method", ["message/send", "message/stream"])
async def test_v03_file_is_refused(serve, method):
    agent = TextOnly()
    params = _v03_params(method)
    params["message"]["parts"].append({"kind": "file", "file": {"uri": "https://SECRET/a.pdf"}})
    response = await serve(agent).post("/", json=rpc(method, params))
    (line,) = [line for line in response.text.splitlines() if "error" in line]
    error = json.loads(line.removeprefix("data:"))["error"]
    assert error["code"] == -32005
    assert error["message"] == "Attachment input is not enabled (part 2)."
    assert "SECRET" not in response.text
    assert agent.ran == []


# ──── Task history ────


class Talks(BaseA2AAdapter):
    """Says one thing before its answer; the answer to "ask" is a question."""

    def __init__(self) -> None:
        self.contents: list = []

    async def invoke(self, user_input, context_id=None, **kwargs):
        raise NotImplementedError

    async def stream(self, user_input, context_id=None, **kwargs):
        self.contents = [part.raw or part.url for part in kwargs["context"].message.parts]
        yield f"working on {user_input}"
        if user_input == "ask":
            yield AgentMessages("", "still on it")
            yield InputRequired("which one?")
        else:
            yield AgentMessages("", "answer")


def _said(task: dict) -> list[str]:
    return ["".join(part["text"] for part in said["parts"]) for said in task.get("history", [])]


HI = ["hi", "working on hi"]


async def test_history_is_returned(serve, monkeypatch):
    pushed: list[dict] = []

    def receive(request):
        pushed.append(json.loads(request.content))
        return httpx.Response(200)

    def push_client(**_):
        return httpx.AsyncClient(transport=httpx.MockTransport(receive))

    monkeypatch.setattr(server, "_make_push_client", push_client)
    client = serve(Talks(), push_notifications=True, allow_private_push_urls=True)

    push = {"configuration": {"taskPushNotificationConfig": {"url": "http://receiver/"}}}
    sent = (await call(client, "SendMessage", message("hi") | push))["task"]
    assert _said(sent) == HI
    assert sent["history"][0]["role"] == "ROLE_USER"
    assert _said(pushed[0]["task"]) == ["hi"]

    assert _said(await call(client, "GetTask", {"id": sent["id"]})) == HI
    assert _said((await call(client, "ListTasks", {}))["tasks"][0]) == HI
    assert _said((await client.get(f"/tasks/{sent['id']}", headers=V1)).json()) == HI
    old = await client.post("/", json=rpc("tasks/get", {"id": sent["id"]}))
    assert _said(old.json()["result"]) == HI

    events: list = []
    await stream(client, "hi", events)
    assert _said(events[0][1]["task"]) == ["hi"]


@pytest.mark.parametrize(("length", "kept"), [(0, []), (1, HI[1:]), (2, HI), (9, HI)])
async def test_history_length(serve, length, kept):
    client = serve(Talks())
    limit = {"historyLength": length}
    sent = await call(client, "SendMessage", message("hi") | {"configuration": limit})
    got = await call(client, "GetTask", {"id": sent["task"]["id"]} | limit)
    listed = await call(client, "ListTasks", limit)
    for task in (sent["task"], got, listed["tasks"][0]):
        assert _said(task) == kept
        assert ("history" in task) == bool(kept)


async def test_history_after_a_question(serve):
    client = serve(Talks())
    asked = await send(client, "ask")
    before = ["ask", "working on ask"]
    assert _said(asked) == before
    assert status_text(asked["status"]) == "which one?"
    done = await send(client, "that one", task_id=asked["id"])
    assert _said(done) == [*before, "which one?", "that one", "working on that one"]


@pytest.mark.parametrize("kind", ["raw", "url"])
async def test_file_content_is_not_kept(serve, kind):
    agent = Talks()
    client = serve(agent)
    content = {"raw": "U0VDUkVU", "url": "https://files.example/a?sig=SECRET"}[kind]
    names = {"filename": "a.pdf", "mediaType": "application/pdf"}
    sent = await send(client, [{"text": "read"}, {kind: content, **names}])
    assert sent["history"][0]["parts"] == [{"text": "read"}, {kind: "", **names}]
    assert agent.contents[1] == (b"SECRET" if kind == "raw" else content)
