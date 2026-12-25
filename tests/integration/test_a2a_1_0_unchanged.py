"""A2A 1.0 answers that clients rely on and that our wrappers around the SDK must not change."""

import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest

from a2a_adapter import BaseA2AAdapter, to_a2a
from tests.e2e.harness import V1, call, final_status, message, read_stream, rpc, send


class Agent(BaseA2AAdapter):
    """Answers at once, or works on "hold" until it is canceled."""

    def __init__(self) -> None:
        self.ran: list[str] = []

    async def invoke(self, user_input, context_id=None, **kwargs):
        raise NotImplementedError

    async def stream(self, user_input, context_id=None, **kwargs):
        self.ran.append(user_input)
        yield "answer"
        if user_input == "hold":
            await asyncio.Event().wait()


@asynccontextmanager
async def serve(agent: BaseA2AAdapter):
    transport = httpx.ASGITransport(app=to_a2a(agent))
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        async with asyncio.timeout(5):
            yield client


async def error(client, method: str, params: dict, headers: dict = V1) -> dict:
    response = await client.post("/", json=rpc(method, params), headers=headers)
    return response.json()["error"]


@pytest.mark.parametrize("headers", [{}, {"A2A-Version": "9.9"}], ids=["none", "9.9"])
async def test_a_1_0_method_needs_a_1_0_header(headers):
    agent = Agent()
    async with serve(agent) as client:
        refused = await error(client, "SendMessage", message("hi"), headers)
    assert refused["code"] == -32009
    assert agent.ran == []


async def test_a_patch_version_is_accepted():
    async with serve(Agent()) as client:
        task = await call(client, "SendMessage", message("hi"), **{"A2A-Version": "1.0.3"})
    assert task["task"]["status"]["state"] == "TASK_STATE_COMPLETED"


async def test_cancel_ends_the_live_stream():
    async with serve(Agent()) as client:
        events: list = []
        body = rpc("SendStreamingMessage", message("hold"))
        # httpx.ASGITransport gives the events only once the stream has ended.
        streaming = asyncio.create_task(read_stream(client, body, events))
        while not (tasks := (await call(client, "ListTasks", {}))["tasks"]):
            await asyncio.sleep(0.01)
        canceled = await call(client, "CancelTask", {"id": tasks[0]["id"]})
        await streaming
    assert canceled["status"]["state"] == "TASK_STATE_CANCELED"
    assert final_status(events)["state"] == "TASK_STATE_CANCELED"


async def test_a_finished_task_takes_nothing_more():
    agent = Agent()
    async with serve(agent) as client:
        task_id = (await send(client, "hi"))["id"]
        again = await error(client, "SendMessage", message("again", task_id=task_id))
        cancel = await error(client, "CancelTask", {"id": task_id})
        subscribe = await error(client, "SubscribeToTask", {"id": task_id})
    assert (again["code"], cancel["code"], subscribe["code"]) == (-32004, -32002, -32004)
    assert "terminal state" in subscribe["message"]
    assert agent.ran == ["hi"]


@pytest.mark.parametrize(
    ("method", "params", "code"),
    [
        ("CreateTaskPushNotificationConfig", {"taskId": "t", "url": "https://a.example/"}, -32003),
        ("GetTaskPushNotificationConfig", {"taskId": "t", "id": "c"}, -32003),
        ("ListTaskPushNotificationConfigs", {"taskId": "t"}, -32003),
        ("DeleteTaskPushNotificationConfig", {"taskId": "t", "id": "c"}, -32003),
        ("GetExtendedAgentCard", {}, -32004),
        ("GetTask", {"id": "unknown"}, -32001),
        ("CancelTask", {"id": "unknown"}, -32001),
        ("SendMessage", message("hi", task_id="unknown"), -32001),
    ],
)
async def test_error_codes(method, params, code):
    async with serve(Agent()) as client:
        assert (await error(client, method, params))["code"] == code


async def test_a_context_that_is_not_the_tasks_own_is_refused():
    async with serve(Agent()) as client:
        task_id = (await send(client, "hi", context_id="mine"))["id"]
        params = message("again", task_id=task_id, context_id="other")
        assert (await error(client, "SendMessage", params))["code"] == -32602


async def test_list_tasks():
    async with serve(Agent()) as client:
        sent = []
        for _ in range(3):
            sent.append((await send(client, "hi"))["id"])
            await asyncio.sleep(0.002)  # the order is by time, in milliseconds on the wire
        listed = await call(client, "ListTasks", {})
        full = await call(client, "ListTasks", {"includeArtifacts": True})
    assert [task["id"] for task in listed["tasks"]] == sent[::-1]
    assert listed["nextPageToken"] == ""
    assert not any("artifacts" in task for task in listed["tasks"])
    assert all(task["artifacts"] for task in full["tasks"])
