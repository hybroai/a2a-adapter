# Pi

`PiAdapter` runs Pi as an A2A server. Streaming is supported. Example:
[examples/pi_agent.py](../../examples/pi_agent.py).

## CLI

```bash
a2a-adapter pi --port 9012
a2a-adapter pi --port 9012 -- --model <model> --thinking high
```

Pi source commands can be selected without a shell wrapper:

```bash
A2A_PI_COMMAND='npx tsx /path/to/pi/packages/coding-agent/src/cli.ts' \
  a2a-adapter pi --port 9012
```

Shared CLI options are in [../cli.md](../cli.md).

## Python

```python
from a2a_adapter import PiAdapter, serve_agent

adapter = PiAdapter(working_dir=".")
serve_agent(adapter, port=9012)
```

## Images

Image input is off by default. Use Pi 1.10 and a vision-capable model.
Pi requires `--no-extensions`:

```bash
pip install "a2a-adapter[images]"
a2a-adapter pi --image-input -- --no-extensions
```

Pi receives text joined by newlines first, then images, and accepts
image-only messages. Shared limits and failure cases are in
[../images.md](../images.md).

## Sessions

Pi keeps one long-lived process and its single session (`--session-id`)
for the working directory. See [../cli.md](../cli.md#session-state).

The server serves one A2A conversation: the first `contextId` it receives,
until it restarts. A message with another `contextId`, or with none, fails
with a message that the agent is already in use by another conversation.
After a restart, the next conversation continues the same saved session. For
a second conversation, run another server with its own `--session-id` or
`--session-dir`.

## Cancel

A cancel or a turn timeout stops Pi and the commands it runs. The next
message starts Pi again on the same session. It begins with a short note that
the previous request was stopped, so that Pi does not answer that request
again. This also happens after a crash. A message that starts with `/`, also a
path, is sent unchanged, and the note waits for the next other message. A
server restart forgets it.

A process keeps running if the
command that started it has already exited (for example `npm run dev &`).

## Configuration

Pi reads its own settings and installed extensions. It keeps one process
running, so restart the server after changing Pi's config.
