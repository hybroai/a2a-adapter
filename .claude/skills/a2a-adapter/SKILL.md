---
name: a2a-adapter
description: Use when asked to start, run or expose a local coding agent (Claude Code, Codex, Antigravity CLI, Pi, omp, OpenClaw, Hermes, DeepSeek Harness) as an A2A (Agent2Agent) server, or to turn an agent built with LangChain, LangGraph, CrewAI, n8n, Ollama or custom Python into one. Covers the a2a-adapter CLI and Python SDK.
---

# a2a-adapter SDK

Convert any AI agent into an A2A Protocol server. Adapters only answer "given text, return text" -- all protocol handling (JSON-RPC, task management, SSE streaming, push notifications) is delegated to the A2A SDK automatically.

## Install

To serve an installed agent from the command line, install the CLI as an isolated tool:

```bash
uv tool install a2a-adapter                             # or: pipx install a2a-adapter
uv tool install "a2a-adapter[images]"                   # for --image-input
uv tool install "a2a-adapter[deepseek-harness]"         # for dsh
uv tool install "a2a-adapter[deepseek-harness,images]"  # for dsh with --image-input
```

To use the Python SDK, install into the project's virtual environment (Python 3.11+):

```bash
pip install a2a-adapter                    # Core (n8n, callable, ollama, CLI-backed agents)
pip install a2a-adapter[crewai]            # + CrewAI
pip install a2a-adapter[langchain]         # + LangChain
pip install a2a-adapter[langgraph]         # + LangGraph
pip install a2a-adapter[all]               # CrewAI + LangChain + LangGraph
pip install a2a-adapter[deepseek-harness]  # + DeepSeek Harness SDK (not in [all])
pip install "a2a-adapter[images]"         # + inline image validation (Antigravity, Claude Code, Codex, Pi, omp, dsh, OpenClaw, Hermes)
pip install "a2a-adapter[deepseek-harness,images]"  # dsh with image input
```

## CLI Pattern

Expose an installed local agent without writing Python. The agent must already be installed and signed in (except dsh, whose runtime comes with its extra). Run the command from the directory the agent should work in, or pass `--cwd`; the server runs until it is stopped. Hermes has no CLI command; use `HermesAdapter` in Python.

```bash
a2a-adapter claude --port 9010
a2a-adapter codex --port 9011
a2a-adapter antigravity --port 9014
a2a-adapter pi --port 9012
a2a-adapter omp --port 9015
a2a-adapter dsh --port 9013    # needs [deepseek-harness] and DEEPSEEK_API_KEY
a2a-adapter openclaw --port 9008  # works in its own workspace; needs its Gateway running, or --local
```

Check that it is up with `curl http://127.0.0.1:<port>/.well-known/agent-card.json`.

Options for files and images:

```bash
a2a-adapter claude --image-input --image-mime-type image/png  # vision route, PNG only
a2a-adapter claude --file-input                               # inline PDFs, and text files next to text
a2a-adapter claude --file-output                              # files in replies, trusted clients only
a2a-adapter codex --image-input --image-mime-type image/png   # local vision route, text required
a2a-adapter codex --file-input --file-mime-type text/x-patch    # inline text files, text required
a2a-adapter codex --file-output -- --sandbox workspace-write   # files in replies, trusted clients only
a2a-adapter pi --image-input -- --no-extensions
a2a-adapter omp --image-input -- --no-extensions
a2a-adapter pi --file-input                                   # inline text files, text required
a2a-adapter omp --file-input --file-mime-type text/x-patch    # inline text files, text required
a2a-adapter pi --file-output                                  # files in replies, trusted clients only
a2a-adapter omp --file-output                                 # files in replies, trusted clients only
a2a-adapter dsh --provider deepseek-official --model deepseek-flash --image-input
a2a-adapter dsh --file-input --file-mime-type text/x-log      # inline text files, text required
a2a-adapter dsh --file-output                                 # files in replies, trusted clients only
a2a-adapter antigravity --file-input --file-mime-type text/csv  # inline text files, text required
a2a-adapter antigravity --image-input --file-input            # images and PDFs too, agy 1.6.1+, text required
a2a-adapter antigravity --file-output                         # files in replies, trusted clients only
```

The CLI binds to `127.0.0.1` by default (unauthenticated). The agent runs tools for anyone who can reach it, so pass `--host 0.0.0.0` only together with `--auth-token` (or `A2A_AUTH_TOKEN`), which requires `Authorization: Bearer <token>` on every request except the Agent Card. `auth_token` is a single shared secret for one trust boundary (not multi-user auth); all holders share one task store, one `contextId` session namespace, and the agent's workspace.

## Core Pattern (3 lines)

```python
from a2a_adapter import XxxAdapter, serve_agent

adapter = XxxAdapter(...)                         # Create adapter
serve_agent(adapter, host="127.0.0.1", port=9000) # Start A2A server
```

`serve_agent()` starts uvicorn with an auto-generated AgentCard at `/.well-known/agent-card.json`. Its default `host` is `127.0.0.1` (this machine only, unauthenticated); for remote clients pass `host="0.0.0.0"` and `auth_token=...` (single shared secret for one trust boundary; multi-user auth belongs in an upstream service).

## Decision Guide

| Scenario | Use |
|---|---|
| Wrap a function | `CallableAdapter(func=fn)` |
| n8n workflow | `N8nAdapter(webhook_url=...)` |
| LangChain chain | `LangChainAdapter(runnable=chain)` |
| LangGraph workflow | `LangGraphAdapter(graph=graph)` |
| CrewAI crew | `CrewAIAdapter(crew=crew)` |
| Claude Code CLI | `ClaudeCodeAdapter(working_dir=...)` |
| Claude Code with inline PDFs or text files | `ClaudeCodeAdapter(working_dir=..., file_input=True)` and trusted clients; text files need a nonblank text prompt |
| Claude Code returning files | `ClaudeCodeAdapter(working_dir=..., file_output=True)` with write access and trusted clients |
| Codex CLI | `CodexAdapter(working_dir=...)` |
| Codex with inline images | `CodexAdapter(working_dir=..., image_input=True)` with `[images]`, a local vision-capable Codex and a nonblank text prompt |
| Codex with inline text files | `CodexAdapter(working_dir=..., file_input=True)`, trusted clients and a nonblank text prompt |
| Codex returning files | `CodexAdapter(working_dir=..., file_output=True, cli_args=["--sandbox", "workspace-write"])` for trusted clients only |
| Antigravity CLI (agy) | `AntigravityAdapter(working_dir=...)` |
| Antigravity with inline PDFs or text files | `AntigravityAdapter(working_dir=..., file_input=True)`, trusted clients and a nonblank text prompt; PDFs need `agy` 1.6.1+ and must not be encrypted |
| Antigravity with inline images | `AntigravityAdapter(working_dir=..., image_input=True)` with `[images]`, `agy` 1.6.1+, a vision model and a nonblank text prompt |
| Antigravity returning files | `AntigravityAdapter(working_dir=..., file_output=True)` with write access and trusted clients |
| Pi coding agent | `PiAdapter(working_dir=...)` |
| omp (oh-my-pi) coding agent | `OmpAdapter(working_dir=...)` |
| Pi or omp with inline text files | `PiAdapter` or `OmpAdapter` with `file_input=True`, trusted clients and a nonblank text prompt |
| Pi or omp returning files | `PiAdapter` or `OmpAdapter` with `file_output=True`, write access and trusted clients |
| DeepSeek Harness (dsh) | `DeepSeekHarnessAdapter(working_dir=...)` |
| DeepSeek Harness with inline text files | `DeepSeekHarnessAdapter(working_dir=..., file_input=True)`, trusted clients and a nonblank text prompt |
| DeepSeek Harness returning files | `DeepSeekHarnessAdapter(working_dir=..., file_output=True)` with workspace write access and trusted clients |
| DeepSeek Harness with inline images | `DeepSeekHarnessAdapter(working_dir=..., provider="deepseek-official", model="deepseek-flash", image_input=True)` with a stock SDK profile and attachment store |
| DeepSeek Harness, one stateless task per request | `DeepSeekHarnessHeadlessAdapter(working_dir=...)` |
| The same with inline text files or images, or files in the reply | `DeepSeekHarnessHeadlessAdapter(working_dir=...)` with `file_input=True`, `image_input=True` (needs `[images]` and `deepseek-flash`) or `file_output=True`, trusted clients and a nonblank text prompt; tested with a fake CLI only |
| OpenClaw agent | `OpenClawAdapter(...)` |
| OpenClaw with inline text files or images | `OpenClawAdapter(working_directory=<the agent's workspace>)` with `file_input=True` or `image_input=True` (needs `[images]` and a vision model), a Gateway on this machine, an agent without a sandbox, trusted clients and a nonblank text prompt; tested with a fake CLI only |
| Hermes Agent | `HermesAdapter(...)` |
| Hermes with inline text files or images | `HermesAdapter(...)` with `file_input=True` (Hermes 1.0.8+, a nonblank text prompt) or `image_input=True` (needs `[images]`), trusted clients; tested with a fake Hermes only |
| Local Ollama model | `OllamaAdapter(model="llama3.2")` |
| Any other framework | Subclass `BaseA2AAdapter`, implement `invoke()` |
| Need streaming | Implement `stream()`, or use LangChain/LangGraph/Ollama/Claude Code/Pi/omp/Hermes/DeepSeek Harness |
| Send inline images to Claude Code, Pi or omp | `ClaudeCodeAdapter`, `PiAdapter` or `OmpAdapter` with `image_input=True`, `[images]`, a vision model; Pi/omp also need `cli_args=["--no-extensions"]` |
| Need multimodal output | Return `list[Part]` from `invoke()` |
| Production deploy | `to_a2a(adapter)` -> ASGI server |
| Config-driven | `load_adapter({"adapter": "n8n", ...})` |

## Custom Adapter Template

```python
from a2a_adapter import BaseA2AAdapter, AdapterMetadata, serve_agent

class MyAdapter(BaseA2AAdapter):
    # REQUIRED: the only method you must implement
    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs) -> str:
        # kwargs['context'] provides the full A2A RequestContext
        return await call_my_framework(user_input)

    # OPTIONAL: implement for streaming support (auto-detected)
    async def stream(self, user_input: str, context_id: str | None = None, **kwargs):
        async for chunk in my_framework_stream(user_input):
            yield str(chunk)

    # OPTIONAL: cancellation support; the bridge passes only context=ctx,
    # so find the work to stop by kwargs["context"].task_id.
    # Runs while invoke()/stream() is still going; they are interrupted after it.
    async def cancel(self, context_id: str | None = None, **kwargs) -> None:
        pass

    # OPTIONAL: resource cleanup (called by async with)
    async def close(self) -> None:
        pass

    # OPTIONAL: metadata for auto AgentCard generation
    def get_metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name="My Agent", description="Does something useful",
            version="1.0.0", streaming=True,
            skills=[{"id": "main", "name": "Main Skill", "description": "..."}],
        )

serve_agent(MyAdapter(), port=9000)
```

## Reference

See `api-reference.md` in this directory for full adapter parameters, CLI options, server function signatures, multimodal response patterns, and architecture details.
