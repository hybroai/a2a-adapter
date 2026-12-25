"""Messages and cancels that reach a task which already exists, through the real app."""

import asyncio

import httpx

from a2a_adapter import BaseA2AAdapter, InputRequired, to_a2a
from tests.e2e.harness import call, send


class Agent(BaseA2AAdapter):
    async def invoke(self, user_input, context_id=None, **kwargs):
        if user_input.startswith("ask"):
            return InputRequired("?")
        return "answer to " + user_input


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


async def test_canceling_a_paused_task_leaves_nothing_running():
    async with _client(to_a2a(Agent())) as client, asyncio.timeout(5):
        task_id = (await send(client, "ask"))["id"]
        canceled = await call(client, "CancelTask", {"id": task_id})
        assert canceled["status"]["state"] == "TASK_STATE_CANCELED"
        await asyncio.sleep(0.1)
    assert [t for t in asyncio.all_tasks() if task_id in t.get_name()] == []
