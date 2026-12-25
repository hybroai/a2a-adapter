# Claude Code

`ClaudeCodeAdapter` runs Claude Code as an A2A server. Streaming is
supported. Example: [examples/claude_code_agent.py](../../examples/claude_code_agent.py).

The result is Claude Code's last message; earlier ones are sent as progress. See
[How the reply is sent](../server.md#how-the-reply-is-sent).

## CLI

```bash
a2a-adapter claude --port 9010
a2a-adapter claude --port 9010 -- --model <model>
```

Install Claude Code and run `claude` once to sign in. Shared CLI options
and session storage are in [../cli.md](../cli.md).

## Python

```python
from a2a_adapter import ClaudeCodeAdapter, serve_agent

adapter = ClaudeCodeAdapter(working_dir=".")
serve_agent(adapter, port=9010)
```

## Images

Image input is off by default. Enable it only with Claude Code
[streaming input](https://code.claude.com/docs/en/agent-sdk/streaming-vs-single-mode)
and a vision-capable model:

```bash
pip install "a2a-adapter[images]"
a2a-adapter claude --image-input --image-mime-type image/png --image-mime-type image/jpeg
```

Claude Code receives text and inline images in order, and accepts
image-only messages. Shared limits and failure cases are in
[../images.md](../images.md).

## Sessions

Each A2A conversation (`contextId`) resumes the same Claude Code session
after the server restarts. A request without a `contextId` starts a new
session. See [../cli.md](../cli.md#session-state).

A message that was canceled, timed out or crashed stays part of the
conversation, also when it was the first one. If it was stopped in its first
seconds, before Claude Code had saved it, the next message does not know it.

## Configuration

Claude Code reads `~/.claude/settings.json`, `CLAUDE.md`, and MCP
servers. It starts a fresh process for each request, so config changes
apply to the next request.
