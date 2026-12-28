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

## PDF files

File input is off by default. With `--file-input`, a message can carry PDFs,
with or without text:

```bash
a2a-adapter claude --file-input
```

The same in Python, and the parts an A2A client would send:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import ClaudeCodeAdapter

claude = ClaudeCodeAdapter(working_dir=".", file_input=True)
parts = [
    Part(text="Which numbers changed between these two reports?"),
    Part(raw=Path("q1.pdf").read_bytes(), media_type="application/pdf"),
    Part(raw=Path("q2.pdf").read_bytes(), media_type="application/pdf"),
]
```

Use Claude Code 2.1.284 or later and a model that reads PDFs. This does not
need the `images` extra. The Agent Card lists `application/pdf` while the
option is on. With `--image-input` as well, one message can hold text, images,
and PDFs; Claude Code gets them in the order you send them.

Send at most 10 files, 10 MiB per PDF and 16 MiB in total before base64.
Images count towards both. URLs, other types, and empty, truncated, or
mislabeled files fail the whole message before Claude Code runs. Claude does
not see your filenames, so refer to files by their order ("the second PDF").

Claude can still refuse a PDF, for example one with a password or too many
pages. The task then fails with "Claude Code could not process an attached
file.", and the conversation can go on. The task fails only when Claude has
finished its turn: until then it works without the file, and can still run
tools. If you cancel in that time, or it times out, the next message with a
file can fail with the same error; send it again. Limits on
[pages](https://platform.claude.com/docs/en/build-with-claude/pdf-support) and
[request size](https://platform.claude.com/docs/en/api/overview#request-size-limits)
depend on the model and provider; Amazon Bedrock takes 20 MB per request,
which is less than 16 MiB of files in base64.

Before you turn this on:

- A PDF can hold instructions the agent follows. Enable it only for clients
  you trust.
- The adapter does not write PDFs to disk, but Claude Code can keep them in its
  own session. Later messages can send them again, so a long conversation can
  reach a provider limit that one message does not.
- The server reads the whole request before these limits apply. Set a request
  size limit at your proxy.
- If you supply your own Agent Card, it is not checked against the enabled
  file types.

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
