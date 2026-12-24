# Server

`serve_agent()` and `to_a2a()` share the same A2A server. The CLI uses
that server too. Adapter-specific behavior is on the
[adapter pages](README.md#adapters).

## Bind address and auth

`serve_agent()` binds `127.0.0.1` by default. To accept remote
connections, bind all interfaces and require a token:

```python
import os

serve_agent(adapter, host="0.0.0.0", auth_token=os.environ["A2A_AUTH_TOKEN"])
```

On the CLI, use `--host 0.0.0.0` with `--auth-token`. Prefer
`$A2A_AUTH_TOKEN`: argv is visible in `ps`. The token is required on
every request except the Agent Card.

Without `auth_token`, any client can make the server send requests.

## Push notifications

Push notifications are off by default. Turn them on with
`serve_agent(adapter, push_notifications=True)` or
`to_a2a(..., push_notifications=True)`. On the CLI, pass
`--push-notifications`.

Once they are on, push URLs on localhost, private networks, and
cloud-metadata addresses are rejected unless you also pass
`allow_private_push_urls=True` (`--allow-private-push-urls`). A request
that carries a rejected URL fails:

- JSON-RPC `-32602` on the A2A 1.0 methods
- HTTP 400 on REST
- `-32603` with the same "Rejected push notification URL" message on the
  v0.3 method names (a2a-sdk 1.0 reports all v0.3 handler errors that way)

Push targets are checked again when the connection opens, and the
connection goes to the checked address. Pushes do not use `HTTP(S)_PROXY`
unless `allow_private_push_urls=True`.

## Output modes

A client can limit what it receives with `acceptedOutputModes` in its
send request. With no list, every part is sent, as before.

- Text is always sent.
- URL, file, and data parts are sent only when their media type is in
  that list.

An entry matches in one of these ways:

- Exactly, such as `image/png`
- As a type wildcard, such as `image/*`
- As `*/*`
- As a bare token such as `text`, which means `text/*` (so a `text/html`
  or `text/csv` file part passes `["text"]`)

MIME parameters, including `q=0`, are ignored. Each entry is one type:
`"text/plain, image/png"` matches nothing.

A part with no media type is sent only for `*/*`. A data part without a
media type counts as `application/json`.

If filtering leaves nothing, the task fails after the agent has run:

"The agent's response has no parts in the accepted output modes."

## Attachments

Most built-in adapters read only text. If a message to one of them has a
file (a `raw` or `url` part), the task fails with "Attachment input is
not enabled." before the agent runs, even when the message also has
text.

A few paths accept more:

- Images: [images.md](images.md)
- Antigravity text files: [adapters/antigravity.md](adapters/antigravity.md)
- `N8nAdapter(multimodal_mode=True)`: [adapters/n8n.md](adapters/n8n.md)
- An adapter you write directly on `BaseA2AAdapter` receives every
  message and can read the files from `kwargs["context"].message.parts`.
  See [adapters/custom.md](adapters/custom.md).

## Errors

When a task fails, the client gets a generic message with the task id,
and the exception goes to the server log. Exception text can hold URLs,
paths, and tokens.

In your own adapter, raise `UserFacingError("...")` to show the client
that message. `--expose-error-details` (`expose_error_details=True` on
`to_a2a` / `serve_agent`) sends the raw text, for local debugging only.

The CLI's failed row always shows the error. The traceback needs
`--debug`.

## Cancel, timeout, and shutdown

On POSIX, cancel, timeout, and shutdown stop the agent and everything it
started (shells, MCP servers, tool processes). Ctrl+C or closing the
terminal stops running agents immediately. SIGTERM lets in-flight
requests finish (uvicorn's graceful timeout), then stops them.

Agents run detached from the server's terminal, so a tool that prompts on
`/dev/tty` (an SSH passphrase, a GPG pinentry) fails instead of prompting.

omp cancel is different: see [adapters/omp.md](adapters/omp.md).
