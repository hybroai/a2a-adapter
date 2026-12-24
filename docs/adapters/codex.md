# Codex

`CodexAdapter` runs Codex as an A2A server. Streaming is not supported.
Example: [examples/codex_agent.py](../../examples/codex_agent.py).

## CLI

```bash
a2a-adapter codex --port 9011
a2a-adapter codex --port 9011 -- --model <model> --sandbox workspace-write
```

The adapter sends each prompt to Codex on stdin, so long prompts are not
limited by the OS command-line length. Shared CLI options and session
storage are in [../cli.md](../cli.md).

## Python

```python
from a2a_adapter import CodexAdapter, serve_agent

adapter = CodexAdapter(working_dir=".")
serve_agent(adapter, port=9011)
```

## Images

Image input is off by default. Use local Codex `exec` and `exec resume`
with `--image`, and a vision-capable model:

```bash
pip install "a2a-adapter[images]"
a2a-adapter codex --image-input --image-mime-type image/png
```

Codex receives the images first, then the text joined by newlines.
**Codex requires nonblank text.**

Codex is the only image-capable adapter here that needs temporary image
files. Run it locally, and use a private system temporary location
without commas. Codex treats a comma as a path separator. Don't pass
`--image`, `-i`, or remote options after `--` in image mode.

The adapter ignores client filenames and removes its task directory after
success, error, cancellation, or timeout. This does not remove Codex's
own history or protect against a hard server kill.

Shared limits and failure cases are in [../images.md](../images.md).

## Sessions

Each A2A conversation (`contextId`) resumes the same Codex session after
the server restarts. Requests without a `contextId` all share one saved
session. See [../cli.md](../cli.md#session-state).

## Configuration

Codex reads `~/.codex/config.toml` and `AGENTS.md`. It starts a fresh
process for each request, so config changes apply to the next request.
