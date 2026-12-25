"""What the A2A 1.0 spec asks of the server beyond the SDK, through the real app."""

import httpx
import pytest
from a2a.compat.v0_3.jsonrpc_adapter import JSONRPC03Adapter

from a2a_adapter import BaseA2AAdapter, to_a2a
from tests.e2e.harness import V1, call, message, rpc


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
