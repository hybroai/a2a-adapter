"""Offline unit tests for examples/battle_training_mcp_agent.py."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any, Self

import pytest

EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples" / "battle_training_mcp_agent.py"


def load_example_module() -> ModuleType:
    """Load the battle.training example module directly by path."""
    spec = importlib.util.spec_from_file_location("battle_training_mcp_agent", EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    def __init__(
        self,
        payload: dict[str, Any] | str,
        *,
        status_code: int = 200,
        content_type: str = "application/json",
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self.headers = {"content-type": content_type, "mcp-session-id": "test-sess-42"}
        self.text = payload if isinstance(payload, str) else json.dumps(payload)

    def json(self) -> Any:
        if isinstance(self._payload, str):
            return json.loads(self._payload)
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _RecordingClient:
    def __init__(self, calls: list[dict[str, Any]], *, sse: bool = False) -> None:
        self.calls = calls
        self.sse = sse

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        del args

    async def post(
        self,
        url: str,
        json: dict[str, Any],
        headers: dict[str, str],
    ) -> _FakeResponse:
        self.calls.append({"url": url, "body": json, "headers": headers})
        method = json.get("method")
        if method == "initialize":
            return _FakeResponse({"jsonrpc": "2.0", "id": json["id"], "result": {}})
        if method == "notifications/initialized":
            return _FakeResponse({}, status_code=202)
        if method == "tools/list":
            return _FakeResponse(
                {
                    "jsonrpc": "2.0",
                    "id": json["id"],
                    "result": {"tools": [{"name": "get_ladder"}, {"name": "get_rules"}]},
                }
            )
        if method == "tools/call":
            tool_name = json["params"]["name"]
            payload = {
                "jsonrpc": "2.0",
                "id": json["id"],
                "result": {
                    "structuredContent": {"tool": tool_name, "ok": True},
                    "isError": False,
                },
            }
            if self.sse:
                sse_body = f"event: message\ndata: {json_dumps(payload)}\n\n"
                return _FakeResponse(sse_body, content_type="text/event-stream")
            return _FakeResponse(payload)
        raise AssertionError(f"Unexpected method: {method}")


def json_dumps(obj: dict[str, Any]) -> str:
    return json.dumps(obj)


def test_adapter_routes_ladder_rules_and_matches_over_sse() -> None:
    mod = load_example_module()
    calls: list[dict[str, Any]] = []
    adapter = mod.BattleTrainingMCPAdapter(
        client_factory=lambda **kw: _RecordingClient(calls, sse=True),
    )

    meta = adapter.get_metadata()
    assert "Battle.training" in meta.name

    async def _run() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        ladder = json.loads(await adapter.invoke("Show the Season 3 ladder"))
        rules = json.loads(await adapter.invoke("What are the arena rules?"))
        matches = json.loads(await adapter.invoke("List recent matches"))
        return ladder, rules, matches

    ladder, rules, matches = asyncio.run(_run())

    assert ladder == {"tool": "get_ladder", "ok": True}
    assert rules == {"tool": "get_rules", "ok": True}
    assert matches == {"tool": "list_matches", "ok": True}

    called_tools = [
        c["body"]["params"]["name"]
        for c in calls
        if c["body"].get("method") == "tools/call"
    ]
    assert called_tools == ["get_ladder", "get_rules", "list_matches"]
    for call in calls:
        assert "authorization" not in {k.lower() for k in call["headers"]}


def test_adapter_blocks_non_read_only_tools_and_bad_urls() -> None:
    mod = load_example_module()
    with pytest.raises(ValueError, match="Unsupported MCP URL"):
        mod.BattleTrainingMCPAdapter(mcp_url="http://example.com/mcp")

    adapter = mod.BattleTrainingMCPAdapter(
        client_factory=lambda **kw: _RecordingClient([]),
    )

    async def _run() -> None:
        with pytest.raises(ValueError, match="READ_ONLY_TOOLS"):
            await adapter.mcp.call_read_only_tool("create_bot", {})
        with pytest.raises(ValueError, match="READ_ONLY_TOOLS"):
            await adapter.mcp.call_read_only_tool("upload_version", {})

    asyncio.run(_run())
