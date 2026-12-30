# OpenClaw

`OpenClawAdapter` runs OpenClaw as an A2A server. Streaming is not
supported. Example: [examples/openclaw_agent.py](../../examples/openclaw_agent.py).

## CLI

```bash
a2a-adapter openclaw --port 9008
a2a-adapter openclaw --port 9008 --agent-id main --thinking high
```

The adapter sends each prompt to OpenClaw on stdin, so long prompts are
not limited by the OS command-line length. OpenClaw itself rejects
prompts over 4 MiB. This needs an OpenClaw release that supports
`openclaw agent --message-file`.

Shared CLI options are in [../cli.md](../cli.md).

## Python

```python
from a2a_adapter import OpenClawAdapter, serve_agent

adapter = OpenClawAdapter(thinking="low", name="OpenClaw Agent")
serve_agent(adapter, port=9000)
```

## Sessions

Each A2A context gets its own OpenClaw session. When the context id is
valid as it is and the result fits in 64 characters, the session id is
`<session_id>-<context_id>`. Otherwise it is a readable head plus a
digest. Session IDs are keyed only by `session_id` and `contextId` within the
server's single trust boundary, so callers who share a server and `contextId`
share that session (see [../server.md](../server.md#single-tenant-trust-boundary)).

A saved session starts fresh on its next message in either of these
cases:

- Earlier releases altered its context id (mixed case, punctuation, or
  edge dashes).
- The id did not fit, including UUIDs with a `--session-id` over 27
  characters.

The old history stays on disk, unused, because it may mix several
conversations.

## Media output

OpenClaw replies can attach media (`mediaUrl` / `mediaUrls`). These are
dropped unless you start the server with `--media-output`
(`OpenClawAdapter(media_output=True)`).

With `--media-output`:

- Each media reference that is a public `https` URL is returned as an A2A
  URL part next to the text, in reply order and once per reference.
- The Agent Card lists the media types.
- The adapter never fetches or reads the media.

These references are not sent. The server log counts them without
showing them:

- Local paths (`/workspace/out.png`, `~/...`, `file:`,
  `media://inbound/...`)
- `http:` and `data:` URLs
- URLs with credentials
- Hosts on the client's own machine or network: single-label names such
  as `localhost`, `*.local`, `*.internal`, `*.localdomain`,
  `*.home.arpa`, private and loopback IPs

A reply that has text keeps it. A reply whose only content is media that
could not be sent fails:

- If OpenClaw gave a `message`, it goes to the server log and the client
  gets the generic error.
- Otherwise the client gets "OpenClaw returned media that A2A clients cannot access."

Without `--media-output`, the same reply completes empty.

Files ending in `.svg` are labelled `application/octet-stream`, since
inline SVG can carry script.

Media URL parts are also subject to the client's `acceptedOutputModes`.
See [../server.md](../server.md#output-modes).

## Configuration

OpenClaw starts a fresh process for each request, so config changes
apply to the next request.
