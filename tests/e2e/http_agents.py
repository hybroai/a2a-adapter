"""A2A over TCP with a loopback n8n webhook or Ollama NDJSON upstream."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from contextlib import asynccontextmanager
from http.client import parse_headers
from io import BytesIO

import httpx

from .contracts import (
    expect_card,
    expect_failure,
    expect_reply,
    expect_stream,
    expect_user_error,
    raw_part,
)
from .harness import (
    Server,
    Workspace,
    artifact_text,
    call,
    cancel_mid_stream,
    check,
    client_for,
    expect,
    send,
    task_id_of_running,
)

_TIMEOUT = 2


class _Upstream:
    """One HTTP request per connection, so EOF also tells us when a caller gave up."""

    def __init__(self, agent: str):
        self.agent = agent
        self.calls: list[str] = []
        self.payload: dict = {}
        self.cancel_started = asyncio.Event()
        self.cancel_closed = asyncio.Event()
        self.listener: asyncio.Server

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            path = "/webhook/test" if self.agent == "n8n" else "/api/chat"
            request = await asyncio.wait_for(reader.readline(), _TIMEOUT)
            if not request:  # A loopback port probe may disconnect without sending HTTP.
                return
            expect(request.startswith(f"POST {path} ".encode()), f"unexpected request: {request!r}")
            headers = parse_headers(BytesIO(await reader.readuntil(b"\r\n\r\n")))
            expect(headers.get_content_type() == "application/json", f"not JSON: {headers}")
            body = await reader.readexactly(int(headers["Content-Length"]))
            self.payload = json.loads(body)
            if self.agent == "n8n":
                text = self.payload["query"]
            else:
                text = self.payload["messages"][-1]["content"]
            self.calls.append(text)

            if text == "unavailable":
                writer.write(
                    b'HTTP/1.1 503 Unavailable\r\nConnection: close\r\n\r\n{"error":"private"}'
                )
                return
            if self.agent == "ollama":
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n"
                    b"Connection: close\r\n\r\n"
                )
                writer.write(b'{"message":{"content":"first"},"done":false}\n')
                if text == "error":
                    writer.write(b'{"error":"private model error"}\n')
                    return
                if text == "cancel":
                    # The executor holds one chunk back until the next arrives.
                    writer.write(b'{"message":{"content":" second"},"done":false}\n')
            if text == "drop":
                # No webhook response, or EOF before Ollama's done record.
                return
            if text in ("cancel", "timeout"):
                await writer.drain()
                if text == "cancel":
                    self.cancel_started.set()
                await reader.read()
                if text == "cancel":
                    self.cancel_closed.set()
                return
            if self.agent == "n8n":
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
                )
                if text == "error":
                    writer.write(b'{"error":{"message":"private workflow error"}}')
                else:
                    writer.write(b'[{"output":"first"},{"result":"second"}]')
            else:
                writer.write(b'{"message":{"content":" second"},"done":true}\n')
        finally:
            writer.close()
            await writer.wait_closed()


@asynccontextmanager
async def _running(ws: Workspace, agent: str):
    upstream = _Upstream(agent)
    async with asyncio.TaskGroup() as handlers:
        upstream.listener = await asyncio.start_server(
            lambda r, w: handlers.create_task(upstream.handle(r, w)), "127.0.0.1", 0
        )
        async with upstream.listener:
            port = upstream.listener.sockets[0].getsockname()[1]
            args = ["-m", "tests.e2e.http_agents", agent, str(port)]
            env = {"NO_PROXY": "*", "no_proxy": "*"}
            async with Server(ws, args, env) as server, client_for(server) as client:
                yield client, upstream


async def _failures(client: httpx.AsyncClient, upstream: _Upstream) -> None:
    async with check(f"{upstream.agent}: an unread file fails without calling the upstream"):
        before = len(upstream.calls)
        pdf = raw_part(b"%PDF-1.4", "application/pdf")
        for parts in ([{"text": "hello"}, pdf], [pdf]):
            await expect_user_error(client, parts, "Attachment input is not enabled.")
        expect(len(upstream.calls) == before, f"upstream called: {upstream.calls[before:]}")

    for text in ("error", "unavailable", "drop", "timeout"):
        async with check(f"{upstream.agent}: {text} fails without replaying the request"):
            before = len(upstream.calls)
            start = time.monotonic()
            async with asyncio.timeout(2 * _TIMEOUT):
                task = await expect_failure(client, text)
            calls = upstream.calls[before:]
            expect(calls == [text], f"expected one {text!r} request, got {calls}")
            if text == "timeout":
                expect(time.monotonic() - start >= _TIMEOUT * 0.9, "failed before read timeout")
            if upstream.agent == "ollama" and text != "unavailable":
                expect(artifact_text(task) == "first", f"unexpected partial reply: {task}")

    async with check(f"{upstream.agent}: connection refused fails the task"):
        upstream.listener.close()
        await upstream.listener.wait_closed()
        await expect_failure(client, "offline")


async def scenario_n8n(ws: Workspace) -> None:
    async with _running(ws, "n8n") as (client, upstream):
        async with check("n8n: webhook receives operator routing and real context; joins results"):
            await expect_card(client, streaming=False)
            text = json.dumps({"query": "hello", "route": "client", "context_id": "forged"})
            task = await expect_reply(client, text, "first\nsecond")
            expected = {"query": "hello", "route": "operator", "context_id": task["contextId"]}
            expect(upstream.payload == expected, f"webhook payload: {upstream.payload}")

        async with check("n8n: cancel closes the pending webhook request"):
            # Require EOF before the HTTP client's own timeout can cause it.
            async with asyncio.timeout(_TIMEOUT * 0.75), asyncio.TaskGroup() as group:
                sent = group.create_task(send(client, "cancel"))
                await upstream.cancel_started.wait()
                task_id = await task_id_of_running(client, sent)
                canceled = await call(client, "CancelTask", {"id": task_id})
                for task in (canceled, await sent):
                    expect(task["status"]["state"] == "TASK_STATE_CANCELED", f"cancel: {task}")
                await upstream.cancel_closed.wait()

        await _failures(client, upstream)


async def scenario_ollama(ws: Workspace) -> None:
    async with _running(ws, "ollama") as (client, upstream):
        async with check("ollama: chat payload and completed message"):
            await expect_card(client, streaming=True)
            await expect_reply(client, "hello", "first second")
            expected = {
                "model": "test-model",
                "messages": [
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": "hello"},
                ],
                "stream": True,
                "options": {"temperature": 0.25},
            }
            expect(upstream.payload == expected, f"chat payload: {upstream.payload}")

        async with check("ollama: cancel after first artifact disconnects NDJSON upstream"):
            async with asyncio.timeout(_TIMEOUT * 0.75):
                await cancel_mid_stream(ws, client, "cancel")
                await upstream.cancel_closed.wait()

        async with check("ollama: NDJSON streams through SSE after cancellation"):
            await expect_stream(client, "again", "first second")

        await _failures(client, upstream)


def _serve() -> None:
    from a2a_adapter import N8nAdapter, OllamaAdapter, serve_agent

    parser = argparse.ArgumentParser()
    parser.add_argument("agent", choices=("n8n", "ollama"))
    parser.add_argument("upstream_port", type=int)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.upstream_port}"
    if args.agent == "n8n":
        adapter = N8nAdapter(
            webhook_url=f"{url}/webhook/test",
            message_field="query",
            payload_template={"route": "operator"},
            backoff=0.01,
            timeout=_TIMEOUT,
            name=args.name,
        )
    else:
        adapter = OllamaAdapter(
            base_url=url,
            model="test-model",
            system_prompt="be brief",
            temperature=0.25,
            timeout=_TIMEOUT,
            name=args.name,
        )
    serve_agent(adapter, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    _serve()
