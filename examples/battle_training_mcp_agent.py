"""Battle.training Streamable HTTP MCP as an A2A server.

Connects to the public read-only Streamable HTTP MCP endpoint at
``https://api.battle.training/mcp`` over ``httpx`` (core dependency of
``a2a-adapter``) and exposes Season 3 arena telemetry (rules, ladders,
recent matches) as an A2A-compatible agent.

Security model:
    - Read-only allowlist (``READ_ONLY_TOOLS``) prevents calling write tools
      such as ``create_bot`` or ``upload_version``.
    - No credentials or ``Authorization`` headers are sent to the public
      endpoint.

Usage:
    python examples/battle_training_mcp_agent.py --port 9016
    python examples/battle_training_mcp_agent.py --probe
    python examples/battle_training_mcp_agent.py --mock
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any, Self
from urllib.parse import urlparse

import httpx
from a2a_adapter import AdapterMetadata, BaseA2AAdapter, serve_agent

DEFAULT_MCP_URL = "https://api.battle.training/mcp"
MCP_PROTOCOL_VERSION = "2025-03-26"
READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "get_rules",
        "get_ladder",
        "list_matches",
        "get_match",
        "get_bot",
        "list_bots",
        "list_ladders",
    }
)


def validate_mcp_url(url: str) -> str:
    """Ensure the remote MCP endpoint uses HTTPS (or localhost for testing)."""
    parsed = urlparse(url)
    if parsed.scheme == "https" and parsed.netloc:
        return url
    if parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}:
        return url
    raise ValueError(f"Unsupported MCP URL scheme or host: {url!r}")


def parse_mcp_payload(response: httpx.Response) -> dict[str, Any]:
    """Parse either an ``application/json`` or ``text/event-stream`` MCP reply."""
    content_type = response.headers.get("content-type", "").lower()
    if "text/event-stream" in content_type:
        data_lines: list[str] = []
        for raw_line in response.text.splitlines():
            line = raw_line.strip()
            if not line:
                if data_lines:
                    payload = json.loads("\n".join(data_lines))
                    if isinstance(payload, dict) and ("result" in payload or "error" in payload):
                        return payload
                    data_lines.clear()
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            payload = json.loads("\n".join(data_lines))
            if isinstance(payload, dict):
                return payload
        raise ValueError("Empty SSE response from MCP server")

    payload = response.json()
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object from MCP server, got {type(payload).__name__}")
    return payload


class StreamableHttpMcpClient:
    """Minimal keyless Streamable HTTP MCP client built on ``httpx``."""

    def __init__(
        self,
        mcp_url: str = DEFAULT_MCP_URL,
        timeout: float = 15.0,
        client_factory: Any = None,
    ) -> None:
        self.mcp_url = validate_mcp_url(mcp_url)
        self.timeout = timeout
        self._client_factory = client_factory or httpx.AsyncClient
        self._next_id = 1

    def _headers(self, session_id: str | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
        }
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        return headers

    async def _rpc(
        self,
        client: httpx.AsyncClient,
        method: str,
        params: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> tuple[dict[str, Any], str | None]:
        req_id = self._next_id
        self._next_id += 1
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            body["params"] = params

        resp = await client.post(
            self.mcp_url,
            json=body,
            headers=self._headers(session_id),
        )
        resp.raise_for_status()
        new_session = resp.headers.get("mcp-session-id") or session_id
        payload = parse_mcp_payload(resp)
        if "error" in payload and payload["error"] is not None:
            raise RuntimeError(f"MCP error on {method}: {payload['error']}")
        return payload.get("result", {}), new_session

    async def _notify_initialized(
        self,
        client: httpx.AsyncClient,
        session_id: str | None = None,
    ) -> None:
        resp = await client.post(
            self.mcp_url,
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=self._headers(session_id),
        )
        if resp.status_code >= 400:
            resp.raise_for_status()

    async def list_tools(self) -> list[dict[str, Any]]:
        """Initialize a session and return discovered MCP tools."""
        async with self._client_factory(timeout=self.timeout) as client:
            _, session_id = await self._rpc(
                client,
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "a2a-adapter-battle-training", "version": "0.1.0"},
                },
            )
            await self._notify_initialized(client, session_id)
            result, _ = await self._rpc(client, "tools/list", {}, session_id)
            tools = result.get("tools", [])
            return tools if isinstance(tools, list) else []

    async def call_read_only_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call an allowlisted read-only MCP tool."""
        if tool_name not in READ_ONLY_TOOLS:
            raise ValueError(
                f"Tool {tool_name!r} is not in READ_ONLY_TOOLS allowlist: {sorted(READ_ONLY_TOOLS)}"
            )
        async with self._client_factory(timeout=self.timeout) as client:
            _, session_id = await self._rpc(
                client,
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "a2a-adapter-battle-training", "version": "0.1.0"},
                },
            )
            await self._notify_initialized(client, session_id)
            result, _ = await self._rpc(
                client,
                "tools/call",
                {"name": tool_name, "arguments": arguments or {}},
                session_id,
            )
            if isinstance(result, dict) and result.get("isError"):
                raise RuntimeError(f"MCP tool {tool_name!r} returned an error: {result}")
            return result if isinstance(result, dict) else {"raw": result}


def extract_tool_payload(result: dict[str, Any]) -> Any:
    """Extract structured JSON or text content from an MCP ``tools/call`` result."""
    if "structuredContent" in result and result["structuredContent"] is not None:
        return result["structuredContent"]
    content = result.get("content")
    if isinstance(content, list):
        texts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        joined = "\n".join(t for t in texts if t)
        if joined:
            try:
                return json.loads(joined)
            except json.JSONDecodeError:
                return joined
    return result


class BattleTrainingMCPAdapter(BaseA2AAdapter):
    """A2A adapter exposing read-only battle.training MCP arena telemetry."""

    def __init__(
        self,
        mcp_url: str = DEFAULT_MCP_URL,
        timeout: float = 15.0,
        client_factory: Any = None,
    ) -> None:
        self.mcp = StreamableHttpMcpClient(
            mcp_url=mcp_url,
            timeout=timeout,
            client_factory=client_factory,
        )

    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs: Any) -> str:
        """Route a user prompt to read-only battle.training MCP tools."""
        del context_id, kwargs
        query = user_input.strip().lower()

        if "tool" in query:
            tools = await self.mcp.list_tools()
            names = [t.get("name", "") for t in tools if isinstance(t, dict)]
            return json.dumps({"tool_count": len(names), "tools": names}, indent=2)

        if "rule" in query:
            raw = await self.mcp.call_read_only_tool("get_rules", {})
            return json.dumps(extract_tool_payload(raw), indent=2)

        if "match" in query:
            raw = await self.mcp.call_read_only_tool("list_matches", {"limit": 5})
            return json.dumps(extract_tool_payload(raw), indent=2)

        raw = await self.mcp.call_read_only_tool("get_ladder", {"limit": 5})
        return json.dumps(extract_tool_payload(raw), indent=2)

    def get_metadata(self) -> AdapterMetadata:
        """Return A2A agent card metadata for this adapter."""
        return AdapterMetadata(
            name="Battle.training MCP Telemetry Agent",
            description=(
                "Read-only A2A agent querying Season 3 ladders, rules, and matches "
                "over Streamable HTTP MCP from https://api.battle.training/mcp"
            ),
            skills=["battle-training-ladder", "battle-training-rules", "battle-training-matches"],
        )


async def run_probe(mcp_url: str = DEFAULT_MCP_URL) -> dict[str, Any]:
    """Run a live keyless read-only probe against the remote MCP endpoint."""
    adapter = BattleTrainingMCPAdapter(mcp_url=mcp_url)
    tools = await adapter.mcp.list_tools()
    ladder_text = await adapter.invoke("Show top Season 3 ladder")
    return {
        "tool_count": len(tools),
        "ladder_preview": json.loads(ladder_text),
    }


def run_mock() -> dict[str, Any]:
    """Run an offline mock check without network access."""

    class _MockResponse:
        def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code
            self.headers = {"content-type": "application/json", "mcp-session-id": "mock-sess-1"}
            self.text = json.dumps(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _MockClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            del args

        async def post(
            self, url: str, json: dict[str, Any], headers: dict[str, str]
        ) -> _MockResponse:
            del url, headers
            method = json.get("method")
            if method == "initialize":
                return _MockResponse({"jsonrpc": "2.0", "id": json["id"], "result": {}})
            if method == "notifications/initialized":
                return _MockResponse({}, status_code=202)
            if method == "tools/list":
                return _MockResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": json["id"],
                        "result": {"tools": [{"name": "get_ladder"}, {"name": "get_rules"}]},
                    }
                )
            return _MockResponse(
                {
                    "jsonrpc": "2.0",
                    "id": json["id"],
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": '{"entries": [{"bot": "house-starter", "rating": 847}]}',
                            }
                        ]
                    },
                }
            )

    async def _exercise() -> dict[str, Any]:
        adapter = BattleTrainingMCPAdapter(client_factory=_MockClient)
        tools_json = json.loads(await adapter.invoke("list tools"))
        ladder_json = json.loads(await adapter.invoke("show ladder"))
        return {"tools": tools_json, "ladder": ladder_json}

    return asyncio.run(_exercise())


def main() -> None:
    """CLI entrypoint for serving, probing, or mock-checking the adapter."""
    parser = argparse.ArgumentParser(description="Battle.training MCP A2A adapter example")
    parser.add_argument("--port", type=int, default=9016, help="A2A HTTP server port")
    parser.add_argument("--mcp-url", default=DEFAULT_MCP_URL, help="Streamable HTTP MCP URL")
    parser.add_argument("--probe", action="store_true", help="Run a live keyless MCP probe")
    parser.add_argument("--mock", action="store_true", help="Run an offline mock check")
    args = parser.parse_args()

    if args.mock:
        print(json.dumps(run_mock(), indent=2))
        return
    if args.probe:
        print(json.dumps(asyncio.run(run_probe(args.mcp_url)), indent=2))
        return

    adapter = BattleTrainingMCPAdapter(mcp_url=args.mcp_url)
    serve_agent(adapter, port=args.port)


if __name__ == "__main__":
    main()
