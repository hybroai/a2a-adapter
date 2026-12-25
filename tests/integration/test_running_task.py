"""Messages and cancels that reach a task which already exists, through the real app."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from a2a.server.cluster.task_store import LegacyTaskStoreAdapter
from a2a.server.context import ServerCallContext
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    Message,
    Part,
    Role,
    SendMessageRequest,
    SubscribeToTaskRequest,
    Task,
    TaskState,
    TaskStatus,
)
from starlette.authentication import AuthCredentials, SimpleUser

from a2a_adapter import BaseA2AAdapter, InputRequired, server, to_a2a
from a2a_adapter.exceptions import CancelledByAdapterError
from tests.e2e.harness import V1, artifact_text, call, message, rpc, send, task_id_of_running

REFUSED = -32004
CANCELED = "TASK_STATE_CANCELED"


class Agent(BaseA2AAdapter):
    """Answers "ask" with a question, "hold" once released, and the rest after a moment."""

    def __init__(self, cancel_delay: float = 0) -> None:
        self.ran: list[str] = []
        self.release = asyncio.Event()
        self.canceling = asyncio.Event()
        self.cancel_delay = cancel_delay

    async def invoke(self, user_input, context_id=None, **kwargs):
        self.ran.append(user_input)
        if user_input == "ask":
            return InputRequired("?")
        if user_input == "quit":  # ends the run without a final state
            raise CancelledByAdapterError("stopped")
        if user_input == "hold":
            await self.release.wait()
        await asyncio.sleep(0.05)
        return "answer to " + user_input

    async def cancel(self, context_id=None, **kwargs):
        self.canceling.set()
        await asyncio.sleep(self.cancel_delay)


class StreamingAgent(Agent):
    async def stream(self, user_input, context_id=None, **kwargs):
        yield await self.invoke(user_input, context_id, **kwargs)


class SlowStore(InMemoryTaskStore):
    def __init__(self, read: float = 0.03, write: float = 0) -> None:
        super().__init__()
        self.read, self.write = read, write
        self.refuse: tuple = ()  # states that cannot be saved

    async def save(self, task, context):
        await asyncio.sleep(self.write)
        if task.status.state in self.refuse:
            raise RuntimeError("store is down")
        await super().save(task, context)

    async def get(self, task_id, context):
        await asyncio.sleep(self.read)
        return await super().get(task_id, context)


@pytest.fixture(autouse=True)
def handlers(monkeypatch):
    """The request handlers of a test; none may keep a task reserved."""
    made = []

    class Recorded(server._RequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(server, "_RequestHandler", Recorded)
    yield made
    assert [claims(handler) for handler in made] == [{}] * len(made)


def claims(handler) -> dict:
    return handler.agent_executor._claims


@asynccontextmanager
async def serve(agent, **options):
    app = to_a2a(agent, **options)

    async def as_user(scope, receive, send):
        name = dict(scope["headers"]).get(b"x-user")
        if name:
            scope.update(user=SimpleUser(name.decode()), auth=AuthCredentials())
        await app(scope, receive, send)

    transport = httpx.ASGITransport(app=as_user)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        async with asyncio.timeout(4):
            yield client


async def reply(client, text: str, *, how: str = "send", user: str = "", **ids):
    """Send a message; return the answer's text, else the task's state or the error code."""
    params = message(text, **ids)
    if how == "immediately":
        params["configuration"] = {"returnImmediately": True}
    method = "SendStreamingMessage" if how == "stream" else "SendMessage"
    response = await client.post("/", json=rpc(method, params), headers={**V1, "X-User": user})
    if how != "stream" or not response.headers["content-type"].startswith("text/event-stream"):
        events = [response.json()]
    else:
        lines = response.text.splitlines()
        events = [json.loads(line[5:]) for line in lines if line.startswith("data:")]
    if "error" in events[-1]:
        return events[-1]["error"]["code"]
    if how == "stream":
        return "".join(
            part["text"]
            for event in events
            for part in event["result"]
            .get("artifactUpdate", {})
            .get("artifact", {})
            .get("parts", [])
        )
    task = events[-1]["result"]["task"]
    return artifact_text(task) or task["status"]["state"]


async def stored(client, task_id: str) -> dict:
    return await call(client, "GetTask", {"id": task_id})


async def only_task(client) -> str:
    (task,) = (await call(client, "ListTasks", {}))["tasks"]
    return task["id"]


@pytest.fixture
def slow_push(monkeypatch):
    """A push receiver that holds the pause of a task until ``go_on`` is set."""
    held = SimpleNamespace(pushed=asyncio.Event(), go_on=asyncio.Event())

    async def receive(request):
        if b"INPUT_REQUIRED" in request.content:
            held.pushed.set()
            await held.go_on.wait()
        return httpx.Response(200)

    def push_client(**_):
        return httpx.AsyncClient(transport=httpx.MockTransport(receive))

    monkeypatch.setattr(server, "_make_push_client", push_client)
    held.options = {"push_notifications": True, "allow_private_push_urls": True}
    return held


async def ask_with_push(client, held) -> tuple[asyncio.Task, str]:
    """A task whose question is stored, but still on its way to the push receiver."""
    params = message("ask")
    params["configuration"] = {"taskPushNotificationConfig": {"url": "http://receiver/"}}
    first = asyncio.create_task(call(client, "SendMessage", params))
    await held.pushed.wait()
    return first, await only_task(client)


# ──── A task that is still running ────


@pytest.mark.parametrize(
    ("path", "method", "headers"),
    [
        ("/", "SendMessage", V1),
        ("/", "SendStreamingMessage", V1),
        ("/", "message/send", {}),
        ("/", "message/stream", {}),
        ("/message:send", None, V1),
        ("/message:stream", None, V1),
    ],
)
async def test_a_message_to_a_running_task_is_refused(path, method, headers):
    agent = StreamingAgent()
    async with serve(agent) as client:
        first = asyncio.create_task(reply(client, "hold"))
        task_id = await task_id_of_running(client, first)
        params = message("two", task_id=task_id)
        if not headers:
            params["message"].update(role="user", parts=[{"kind": "text", "text": "two"}])
        body = rpc(method, params) if method else params
        response = await client.post(path, json=body, headers=headers)
        (line,) = [li for li in response.text.splitlines() if '"error"' in li]
        error = json.loads(line.removeprefix("data:"))["error"]
        assert error["message"] == server._TASK_RUNNING
        if method:
            assert error["code"] == REFUSED
        else:
            assert (response.status_code, error["code"]) == (400, 400)
        agent.release.set()
        assert await first == "answer to hold"
    assert agent.ran == ["hold"]


async def test_a_message_with_only_the_context_of_a_running_task_runs():
    agent = Agent()
    async with serve(agent) as client:
        first = asyncio.create_task(reply(client, "hold", context_id="c"))
        await task_id_of_running(client, first)
        assert await reply(client, "two", context_id="c") == "answer to two"
        agent.release.set()
        assert await first == "answer to hold"


# ──── Replies to a paused task ────


@pytest.mark.parametrize("how", ["send", "stream", "immediately"])
async def test_a_reply_to_a_paused_task_runs(how):
    agent = StreamingAgent()
    async with serve(agent) as client:
        task_id = (await send(client, "ask"))["id"]
        assert await reply(client, "two", how=how, task_id=task_id) != REFUSED
    assert agent.ran == ["ask", "two"]


@pytest.mark.parametrize("versioned", [False, True], ids=["plain-store", "versioned-store"])
@pytest.mark.parametrize("how", ["send", "stream", "immediately"])
async def test_two_replies_at_once(how, versioned):
    agent, store = StreamingAgent(), SlowStore()
    async with serve(agent, task_store=LegacyTaskStoreAdapter(store) if versioned else store) as c:
        task_id = (await send(c, "ask"))["id"]
        texts = ["a", "b", "c"]
        answers = await asyncio.gather(*(reply(c, t, how=how, task_id=task_id) for t in texts))
        (winner,) = [t for t, answer in zip(texts, answers) if answer != REFUSED]
        while (task := await stored(c, task_id))["status"]["state"] == "TASK_STATE_WORKING":
            await asyncio.sleep(0.01)
        assert artifact_text(task) == "answer to " + winner
        if how != "immediately":
            assert answers[texts.index(winner)] == "answer to " + winner
    assert agent.ran == ["ask", winner]


@pytest.mark.parametrize("store", [InMemoryTaskStore, SlowStore])
async def test_reply_while_the_pause_is_still_pushed(slow_push, monkeypatch, store):
    # Goes on as soon as the SDK frees the task: its old events may not be out yet.
    monkeypatch.setattr(server, "_BUSY_POLL", 0)
    agent = Agent()
    async with serve(agent, task_store=store(), **slow_push.options) as client:
        first, task_id = await ask_with_push(client, slow_push)
        two = asyncio.create_task(reply(client, "two", task_id=task_id))
        await asyncio.sleep(0.1)
        three = asyncio.create_task(reply(client, "three", task_id=task_id))
        await asyncio.sleep(0.1)
        slow_push.go_on.set()
        assert (await two, await three) == ("answer to two", REFUSED)
        await first
    assert agent.ran == ["ask", "two"]


@pytest.mark.parametrize(
    ("read", "write", "cancel_delay"),
    [(0, 0, 0), (0, 0, 0.1), (0, 0.05, 0), (0, 0.15, 0.1), (0.03, 0.05, 0.1)],
)
async def test_cancel_while_a_reply_waits_for_the_pause(slow_push, read, write, cancel_delay):
    agent, store = Agent(cancel_delay), SlowStore(read, write)
    async with serve(agent, task_store=store, **slow_push.options) as client:
        first, task_id = await ask_with_push(client, slow_push)
        two = asyncio.create_task(reply(client, "two", task_id=task_id))
        await asyncio.sleep(0.05)
        cancel = asyncio.create_task(call(client, "CancelTask", {"id": task_id}))
        await agent.canceling.wait()
        slow_push.go_on.set()
        assert (await cancel)["status"]["state"] == CANCELED
        assert await two == REFUSED
        await first
    assert agent.ran == ["ask"]


async def paused_stream(handler, task_id: str):
    """A streamed reply that paused the task again; its client has not closed the stream."""
    part = Part(text="ask")
    params = Message(message_id="m", role=Role.ROLE_USER, parts=[part], task_id=task_id)
    stream = handler.on_message_send_stream(SendMessageRequest(message=params), ServerCallContext())
    async for event in stream:
        if event.status.state == TaskState.TASK_STATE_INPUT_REQUIRED:
            return stream


async def test_a_reply_while_the_stream_of_the_last_one_is_open(handlers):
    async with serve(StreamingAgent()) as client:
        task_id = (await send(client, "ask"))["id"]
        stream = await paused_stream(handlers[0], task_id)
        assert await reply(client, "two", task_id=task_id) == "answer to two"
        await stream.aclose()


async def test_closing_an_old_stream_keeps_the_claim_of_the_next_reply(handlers):
    agent, store = StreamingAgent(), SlowStore(read=0)
    async with serve(agent, task_store=store) as client:
        task_id = (await send(client, "ask"))["id"]
        stream = await paused_stream(handlers[0], task_id)
        store.read = 0.05  # the next reply holds its claim for a while
        two = asyncio.create_task(reply(client, "two", task_id=task_id))
        while not claims(handlers[0]):
            await asyncio.sleep(0.001)
        await stream.aclose()
        assert await reply(client, "three", task_id=task_id) == REFUSED
        assert await two == "answer to two"
    assert agent.ran == ["ask", "ask", "two"]


async def test_a_cancel_at_the_same_moment_as_a_reply():
    agent = Agent()
    async with serve(agent) as client:
        task_id = (await send(client, "ask"))["id"]
        canceled, _ = await asyncio.gather(
            call(client, "CancelTask", {"id": task_id}), reply(client, "two", task_id=task_id)
        )
        assert canceled["status"]["state"] == CANCELED
        assert (await stored(client, task_id))["status"]["state"] == CANCELED


async def test_canceling_a_paused_task_leaves_nothing_running():
    async with serve(Agent()) as client:
        task_id = (await send(client, "ask"))["id"]
        canceled = await call(client, "CancelTask", {"id": task_id})
        assert canceled["status"]["state"] == CANCELED
        await asyncio.sleep(0.1)
    assert [t for t in asyncio.all_tasks() if task_id in t.get_name()] == []


# ──── Everything else goes on to the SDK ────


async def test_messages_for_tasks_that_do_not_run():
    async with serve(Agent()) as client:
        assert await reply(client, "two", task_id="unknown") == -32001
        finished = (await send(client, "one"))["id"]
        assert await reply(client, "two", task_id=finished) == REFUSED


async def test_another_callers_running_task_stays_unknown():
    agent = Agent()
    async with serve(agent) as client:
        first = asyncio.create_task(reply(client, "hold", user="ann"))
        while not agent.ran:
            await asyncio.sleep(0.01)
        listed = await call(client, "ListTasks", {}, **{"X-User": "ann"})
        task_id = listed["tasks"][0]["id"]
        assert await reply(client, "two", user="bob", task_id=task_id) == -32001
        assert await reply(client, "two", user="ann", task_id=task_id) == REFUSED
        agent.release.set()
        assert await first == "answer to hold"


async def test_a_task_that_an_earlier_process_left_working_goes_on():
    store = InMemoryTaskStore()
    status = TaskStatus(state=TaskState.TASK_STATE_WORKING)
    await store.save(Task(id="old", context_id="c", status=status), ServerCallContext())
    async with serve(Agent(), task_store=store) as client:
        assert await reply(client, "two", task_id="old") == "answer to two"


# ──── A run that ended badly must not block its task ────


async def test_failed_store_does_not_block_the_task():
    store = SlowStore()
    async with serve(Agent(), task_store=store) as client:
        store.refuse = (TaskState.TASK_STATE_COMPLETED, TaskState.TASK_STATE_FAILED)
        await reply(client, "one")
        store.refuse = ()
        task_id = await only_task(client)
        assert (await stored(client, task_id))["status"]["state"] == "TASK_STATE_WORKING"
        answers = await reply(client, "two", task_id=task_id)
        assert answers == "answer to oneanswer to two"


async def test_a_store_that_fails_while_a_reply_waits(handlers):
    """The SDK gives the first run up without ever marking its request as done."""
    agent, store = Agent(), SlowStore(read=0)
    async with serve(agent, task_store=store) as client:
        first = asyncio.create_task(reply(client, "hold"))
        task_id = await task_id_of_running(client, first)
        store.write = 0.1
        store.refuse = (TaskState.TASK_STATE_COMPLETED, TaskState.TASK_STATE_FAILED)
        agent.release.set()
        while task_id in handlers[0].agent_executor._runs:
            await asyncio.sleep(0.001)
        two = asyncio.create_task(reply(client, "two", task_id=task_id))
        await asyncio.sleep(0.02)
        assert list(claims(handlers[0])) == [task_id]
        await first
        await two  # ends, with an error or an answer


async def test_a_run_that_ends_without_a_state_does_not_block_the_task():
    async with serve(Agent()) as client:
        task_id = (await send(client, "quit"))["id"]
        assert await reply(client, "two", task_id=task_id) == "answer to two"


@pytest.mark.parametrize("ending", ["refused", "sdk-error", "client-left"])
@pytest.mark.parametrize("how", ["send", "stream"])
async def test_nothing_is_left_behind(slow_push, handlers, ending, how):
    """The ``handlers`` fixture checks the same after every test here."""
    agent = StreamingAgent()
    async with serve(agent, **slow_push.options) as client:
        first, task_id = await ask_with_push(client, slow_push)
        if ending == "sdk-error":
            slow_push.go_on.set()
            await first
            answer = await reply(client, "lost", how=how, task_id=task_id, context_id="other")
            assert answer == -32602
        else:
            waiting = asyncio.create_task(reply(client, "lost", how=how, task_id=task_id))
            await asyncio.sleep(0.05)
            assert list(claims(handlers[0])) == [task_id]
            if ending == "refused":
                assert await reply(client, "third", how=how, task_id=task_id) == REFUSED
                slow_push.go_on.set()
                assert await waiting == "answer to lost"
                return
            waiting.cancel()
            await asyncio.wait({waiting})
            slow_push.go_on.set()
            await first
        assert claims(handlers[0]) == {}
        assert await reply(client, "two", how=how, task_id=task_id) == "answer to two"
    assert agent.ran == ["ask", "two"]


async def test_a_reply_after_a_failed_start(handlers):
    """A subscription starts a left-over task and fails at that; a reply waits for it."""
    store = SlowStore(read=0.05)
    status = TaskStatus(state=TaskState.TASK_STATE_WORKING)
    await store.save(Task(id="old", context_id="c", status=status), ServerCallContext())
    subscriber, reads, get = None, 0, store.get

    async def get_or_fail(task_id, context):
        nonlocal reads
        if asyncio.current_task() is subscriber:
            reads += 1
            if reads == 2:  # the SDK holds the lock of the task here
                await asyncio.sleep(0.05)
                raise RuntimeError("secret database address")
        return await get(task_id, context)

    store.get = get_or_fail
    async with serve(StreamingAgent(), task_store=store) as client:
        events = handlers[0].on_subscribe_to_task(
            SubscribeToTaskRequest(id="old"), ServerCallContext()
        )
        subscriber = asyncio.create_task(anext(events))
        await asyncio.sleep(0.02)
        body = rpc("SendMessage", message("two", task_id="old"))
        response = await client.post("/", json=body, headers=V1)
        with pytest.raises(RuntimeError, match="secret"):
            await subscriber
    assert reads == 2
    assert "NoneType" not in response.text and "secret" not in response.text
