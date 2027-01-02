# A2A Adapter

[![PyPI version](https://badge.fury.io/py/a2a-adapter.svg)](https://badge.fury.io/py/a2a-adapter)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

**Make any AI agent an A2A Protocol server: a few lines of Python for your own
agent, or one command for a local agent like Claude Code or Pi.**

`a2a-adapter` wraps agent CLIs, local agents, workflow engines, and Python agent
frameworks behind the [A2A (Agent-to-Agent) Protocol](https://github.com/a2aproject/A2A).
It handles AgentCard generation, JSON-RPC, task lifecycle, and streaming through
the official A2A SDK, so your adapter only needs to invoke the underlying agent.

Works with Claude Code, Codex, Antigravity CLI, Pi, omp, OpenClaw, n8n, LangGraph, LangChain,
CrewAI, Ollama, Hermes Agent, DeepSeek Harness, and custom Python functions.

## Two Ways to Use It

| | Python SDK | CLI |
|---|---|---|
| **Use it when** | You're writing an agent (or wrapping a framework) and want it to speak A2A | You want to put an existing local agent such as Claude Code or Pi on A2A, without writing code |
| **Install** | `pip install a2a-adapter` in your project's virtualenv | `uv tool install a2a-adapter` (or `pipx install a2a-adapter`) |
| **Run** | `serve_agent(adapter, port=9000)` in your code | `a2a-adapter claude --port 9010` |

Both need Python 3.11+ and serve the same A2A server, with an auto-generated
Agent Card at `/.well-known/agent-card.json`.

Or let your coding agent do it. Install the `a2a-adapter` skill in your project
(needs Node.js; add `-g` for all your projects), then ask for what you need,
such as "start Codex as an A2A server":

```bash
npx skills add hybroai/a2a-adapter
```

## 1. Use It as an SDK

Add A2A support to your own agent code. Install `a2a-adapter` into your
project's virtual environment, with extras for the framework you use:

```bash
pip install a2a-adapter              # core
pip install "a2a-adapter[langchain]" # or [crewai], [langgraph], [all] (all frameworks)
```

`[all]` leaves out `[deepseek-harness]`; install that extra on its own.

Wrap your agent in an adapter and serve it:

```python
from a2a_adapter import CallableAdapter, serve_agent

async def my_agent(inputs: dict) -> str:
    return f"Echo: {inputs['message']}"

adapter = CallableAdapter(func=my_agent, name="Echo Agent")
serve_agent(adapter, port=9000)
```

Your agent is now an A2A server at `http://localhost:9000`, with its Agent
Card at `http://localhost:9000/.well-known/agent-card.json`. To mount it in an
existing ASGI app instead, use `to_a2a(adapter)`.

`serve_agent()` binds `127.0.0.1` by default without authentication. To accept
remote connections, bind all interfaces and require a token:

```python
import os

serve_agent(adapter, host="0.0.0.0", auth_token=os.environ["A2A_AUTH_TOKEN"])
```

`a2a-adapter` is a single-tenant wrapper: `auth_token` is one shared secret for
a single trust boundary (one owner or a trusted upstream gateway), not
multi-user auth. Every caller who can access the server shares one task and
session namespace (including `ListTasks` and task history) and the agent's
workspace. Handle multi-user authentication and tenant isolation in an upstream
service or run separate instances per tenant.

Push notifications are off by default. Most built-in adapters read only
text; a message with a file is refused unless that adapter enables attachments.
A client can limit returned parts with `acceptedOutputModes`. Details are
in [docs/server.md](https://github.com/hybroai/a2a-adapter/blob/main/docs/server.md).

### Supported Adapters

| Framework or agent | Adapter | Streaming | Guide | Example |
|---|---|---:|---|---|
| Claude Code | `ClaudeCodeAdapter` | Yes | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/claude-code.md) | [claude_code_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/claude_code_agent.py) |
| Codex | `CodexAdapter` | No | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/codex.md) | [codex_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/codex_agent.py) |
| Antigravity CLI (`agy`) | `AntigravityAdapter` | Yes | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/antigravity.md) | [antigravity_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/antigravity_agent.py) |
| Pi | `PiAdapter` | Yes | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/pi.md) | [pi_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/pi_agent.py) |
| omp (oh-my-pi) | `OmpAdapter` | Yes | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/omp.md) | [omp_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/omp_agent.py) |
| OpenClaw | `OpenClawAdapter` | No | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/openclaw.md) | [openclaw_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/openclaw_agent.py) |
| n8n | `N8nAdapter` | No | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/n8n.md) | [n8n_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/n8n_agent.py) |
| LangGraph | `LangGraphAdapter` | Yes | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/langgraph.md) | [langgraph_server.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/langgraph_server.py) |
| LangChain | `LangChainAdapter` | Yes | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/langchain.md) | [langchain_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/langchain_agent.py) |
| CrewAI | `CrewAIAdapter` | No | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/crewai.md) | [crewai_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/crewai_agent.py) |
| Ollama | `OllamaAdapter` | Yes | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/ollama.md) | [ollama_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/ollama_agent.py) |
| Hermes Agent | `HermesAdapter` | Yes | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/hermes.md) | [hermes_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/hermes_agent.py) |
| DeepSeek Harness | `DeepSeekHarnessAdapter` | Yes | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/deepseek-harness.md) | [deepseek_harness_agent.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/deepseek_harness_agent.py) |
| DeepSeek Harness, headless CLI (stateless) | `DeepSeekHarnessHeadlessAdapter` | No | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/deepseek-harness.md) | — |
| Python callable | `CallableAdapter` | Optional | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/callable.md) | [quickstart.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/quickstart.py) |
| Custom class | `BaseA2AAdapter` | Optional | [docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/custom.md) | [custom_adapter.py](https://github.com/hybroai/a2a-adapter/blob/main/examples/custom_adapter.py) |

## 2. Use It as a CLI

Start a classic local agent as an A2A server with one command. Install the
CLI as an isolated tool, so `a2a-adapter` lands on your `PATH`:

```bash
uv tool install a2a-adapter    # or: pipx install a2a-adapter
```

Avoid a system-wide `pip install`: macOS's built-in `pip` runs Python 3.9,
which is too old, and Homebrew and many Linux distributions block it.
`a2a-adapter` wraps the agent you already have; it doesn't install it. For
example, install Claude Code and run `claude` once to sign in. If the agent
isn't on `PATH`, pass `--executable /path/to/agent`.

Start it from the project directory the agent should work in:

```bash
a2a-adapter claude --port 9010
a2a-adapter pi --port 9012
a2a-adapter omp --port 9015
a2a-adapter codex --port 9011
a2a-adapter antigravity --port 9014
a2a-adapter openclaw --port 9008
a2a-adapter dsh --port 9013
```

DeepSeek Harness needs its extra and `DEEPSEEK_API_KEY`. See
[the DeepSeek Harness guide](https://github.com/hybroai/a2a-adapter/blob/main/docs/adapters/deepseek-harness.md).

Options before `--` configure the A2A server. Options after `--` are passed
to the underlying agent CLI:

```bash
a2a-adapter claude --port 9010 -- --model <model>
```

Install notes, server options, and session storage are in
[docs/cli.md](https://github.com/hybroai/a2a-adapter/blob/main/docs/cli.md).
Image input is in
[docs/images.md](https://github.com/hybroai/a2a-adapter/blob/main/docs/images.md).
Per-agent caveats are on the adapter guides above.

## 3. Check It

Replace the port with the one you started. The SDK example uses `9000`;
the CLI examples above use the ports in those commands.

```bash
# Fetch the auto-generated Agent Card
curl http://127.0.0.1:9000/.well-known/agent-card.json

# Send a message
curl -X POST http://127.0.0.1:9000 \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "1",
    "method": "message/send",
    "params": {
      "message": {
        "role": "user",
        "messageId": "msg-1",
        "parts": [{"kind": "text", "text": "Hello!"}]
      }
    }
  }'
```

The JSON-RPC response includes the agent's reply. If install or startup
fails, see [docs/troubleshooting.md](https://github.com/hybroai/a2a-adapter/blob/main/docs/troubleshooting.md).

## Documentation

- [Docs](https://github.com/hybroai/a2a-adapter/blob/main/docs/README.md) - server, CLI, images, adapter guides, and troubleshooting
- [Examples](https://github.com/hybroai/a2a-adapter/blob/main/examples/README.md) - runnable examples for each adapter
- [Architecture](https://github.com/hybroai/a2a-adapter/blob/main/ARCHITECTURE.md) - SDK delegation, request flow, and internals
- [Changelog](https://github.com/hybroai/a2a-adapter/blob/main/CHANGELOG.md) - release notes and migration history
- [Contributing](https://github.com/hybroai/a2a-adapter/blob/main/CONTRIBUTING.md) - development setup and contribution guide
- [Security Policy](https://github.com/hybroai/a2a-adapter/blob/main/SECURITY.md) - reporting vulnerabilities and trust boundary

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=hybroai/a2a-adapter&type=Date&legend=top-left&v=2)](https://www.star-history.com/?repos=hybroai%2Fa2a-adapter&type=date&legend=top-left)

## License

Apache-2.0 - see [LICENSE](https://github.com/hybroai/a2a-adapter/blob/main/LICENSE).

Built by [HYBRO AI](https://hybro.ai). Powered by the
[A2A Protocol](https://github.com/a2aproject/A2A).
