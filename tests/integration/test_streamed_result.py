"""How a streamed reply reaches a client, on both wire versions, through the real app."""

import asyncio
import json

import httpx
import pytest

from a2a_adapter import BaseA2AAdapter, server, to_a2a
from a2a_adapter.base_adapter import AgentMessages
from tests.e2e.harness import artifact_text, status_text, streamed_text


class Wire:
    """One A2A version as a client speaks it; answers come back in the 1.0 shape."""

    KINDS = {"task": "task", "status-update": "statusUpdate", "artifact-update": "artifactUpdate"}

    def __init__(self, version: str, client: httpx.AsyncClient) -> None:
        self.old = version == "0.3"
        self.client = client

    async def _post(self, method: str, params: dict) -> httpx.Response:
        body = {"jsonrpc": "2.0", "id": "1", "method": method, "params": params}
        headers = {} if self.old else {"A2A-Version": "1.0"}
        return await self.client.post("/", json=body, headers=headers)

    def _message(self, push: str = "", **configuration) -> dict:
        if push:
            name = "pushNotificationConfig" if self.old else "taskPushNotificationConfig"
            configuration[name] = {"url": push}
        message = {"messageId": "m-1", "role": "ROLE_USER", "parts": [{"text": "go"}]}
        if self.old:
            message["role"] = "user"
            message["parts"][0]["kind"] = "text"
        return {"message": message, "configuration": configuration}

    async def send(self, *, wait: bool = True, push: str = "") -> dict:
        if self.old:
            sent = await self._post("message/send", self._message(push, blocking=wait))
            return sent.json()["result"]
        sent = await self._post("SendMessage", self._message(push, returnImmediately=not wait))
        return sent.json()["result"]["task"]

    async def get(self, task_id: str) -> dict:
        method = "tasks/get" if self.old else "GetTask"
        return (await self._post(method, {"id": task_id})).json()["result"]

    async def stream(self) -> list[tuple[str, dict]]:
        """The events of one streamed message, as (kind, event)."""
        method = "message/stream" if self.old else "SendStreamingMessage"
        response = await self._post(method, self._message())
        lines = [line for line in response.text.splitlines() if line.startswith("data:")]
        results = [json.loads(line[5:])["result"] for line in lines]
        if self.old:
            return [(self.KINDS[result["kind"]], result) for result in results]
        return [next(iter(result.items())) for result in results]


@pytest.fixture(params=["1.0", "0.3"])
async def serve(request):
    clients = []

    def start(adapter: BaseA2AAdapter, **options) -> Wire:
        transport = httpx.ASGITransport(app=to_a2a(adapter, **options))
        clients.append(httpx.AsyncClient(transport=transport, base_url="http://testserver"))
        return Wire(request.param, clients[-1])

    yield start
    for client in clients:
        await client.aclose()


class Talks(BaseA2AAdapter):
    """Streams its pieces; ``more`` holds back all but the first."""

    def __init__(self, *pieces: str) -> None:
        self.pieces = pieces
        self.more = asyncio.Event()
        self.more.set()

    async def invoke(self, user_input, context_id=None, **kwargs):
        raise NotImplementedError

    async def stream(self, user_input, context_id=None, **kwargs):
        for piece in self.pieces:
            yield piece
            await self.more.wait()


async def test_polling_shows_the_text_while_the_agent_works(serve):
    adapter = Talks("I'll check the files.", " All good.")
    adapter.more.clear()
    wire = serve(adapter)
    task = await wire.send(wait=False)
    try:
        for _ in range(50):
            task = await wire.get(task["id"])
            if artifact_text(task):
                break
            await asyncio.sleep(0.01)
        assert artifact_text(task) == "I'll check the files."
        assert task["status"]["state"] in ("working", "TASK_STATE_WORKING")
    finally:
        adapter.more.set()


async def test_the_stream_closes_the_artifact(serve):
    wire = serve(Talks("I'll check ", "the files."))
    events = await wire.stream()

    updates = [event for kind, event in events if kind == "artifactUpdate"]
    assert [update.get("lastChunk", False) for update in updates] == [False, False, True]
    assert [part["text"] for part in updates[-1]["artifact"]["parts"]] == [""]
    task_id = next(event["id"] for kind, event in events if kind == "task")
    streamed = artifact_text({"artifacts": [update["artifact"] for update in updates]})
    assert streamed == artifact_text(await wire.get(task_id)) == "I'll check the files."


SAID = ["I'll check ", "the files.", AgentMessages("", "Almost."), AgentMessages("", '{"ok":')]


class AnswersAtOnce(BaseA2AAdapter):
    async def invoke(self, user_input, context_id=None, **kwargs):
        return AgentMessages("I'll check the files.", "Almost.", '{"ok": true}')


def _expect_only_the_last_message(task: dict) -> None:
    assert json.loads(artifact_text(task)) == {"ok": True}
    assert status_text(task["status"]) == artifact_text(task)
    history = ["".join(part["text"] for part in message["parts"]) for message in task["history"]]
    assert history[-2:] == ["I'll check the files.", "Almost."]


@pytest.mark.parametrize(
    "adapter", [Talks(*SAID, " true}"), AnswersAtOnce()], ids=["stream", "invoke"]
)
async def test_the_result_is_only_the_last_message(serve, adapter):
    wire = serve(adapter)
    task = await wire.send()
    _expect_only_the_last_message(task)
    _expect_only_the_last_message(await wire.get(task["id"]))


async def test_a_stream_sends_earlier_messages_as_progress(serve):
    wire = serve(Talks(*SAID, " true}"))
    events = await wire.stream()

    statuses = [event["status"] for kind, event in events if kind == "statusUpdate"]
    progress = [status_text(status) for status in statuses[:-1] if "message" in status]
    assert progress == ["I'll check the files.", "Almost."]
    assert streamed_text(events) == status_text(statuses[-1]) == '{"ok": true}'
    task_id = next(event["id"] for kind, event in events if kind == "task")
    _expect_only_the_last_message(await wire.get(task_id))


async def test_a_push_receiver_gets_the_progress(serve, monkeypatch):
    pushed: list[str] = []

    def receive(request):
        body = json.loads(request.content)
        event = body if "status" in body else next(iter(body.values()))
        pushed.append(status_text(event.get("status", {})))
        return httpx.Response(200)

    def push_client(**_):
        return httpx.AsyncClient(transport=httpx.MockTransport(receive))

    monkeypatch.setattr(server, "_make_push_client", push_client)
    options = {"push_notifications": True, "allow_private_push_urls": True}
    wire = serve(AnswersAtOnce(), **options)
    await wire.send(push="http://receiver/")
    for _ in range(100):
        if '{"ok": true}' in pushed:
            break
        await asyncio.sleep(0.01)
    assert "I'll check the files." in pushed
