# Server

`serve_agent()` and `to_a2a()` share the same A2A server. The CLI uses
that server too. Adapter-specific behavior is on the
[adapter pages](README.md#adapters).

## ASGI deployment

`to_a2a()` returns a Starlette ASGI app:

```python
from a2a_adapter import N8nAdapter, to_a2a

adapter = N8nAdapter(webhook_url="http://localhost:5678/webhook/agent")
app = to_a2a(adapter)

# Deploy: gunicorn app:app -k uvicorn.workers.UvicornWorker
```

## Register a third-party adapter

```python
from a2a_adapter import register_adapter, BaseA2AAdapter

@register_adapter("my_framework")
class MyFrameworkAdapter(BaseA2AAdapter):
    async def invoke(self, user_input, context_id=None, **kwargs):
        return "Hello from my framework!"
```

## Call the server

The README shows the curl check. The same request from Python:

```python
import asyncio, httpx

async def main():
    async with httpx.AsyncClient(timeout=60) as client:
        card = (await client.get("http://localhost:9000/.well-known/agent-card.json")).json()
        print(f"Agent: {card['name']}")

        resp = await client.post("http://localhost:9000", json={
            "jsonrpc": "2.0",
            "id": "1",
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "messageId": "msg-1",
                    "parts": [{"kind": "text", "text": "Hello!"}],
                }
            },
        })
        print(resp.json())

asyncio.run(main())
```

You can also run `python examples/single_agent_client.py`.

## Bind address and auth

`serve_agent()` binds `127.0.0.1` by default and accepts requests without
credentials. To accept remote connections, bind all interfaces and require a
token:

```python
import os

serve_agent(adapter, host="0.0.0.0", auth_token=os.environ["A2A_AUTH_TOKEN"])
```

On the CLI, use `--host 0.0.0.0` with `--auth-token`. Prefer
`$A2A_AUTH_TOKEN`: argv is visible in `ps`. The token is required on
every request except the Agent Card.

Without a token on a non-loopback address, anyone who can reach the
port can run the agent (and `serve_agent()` logs a warning). On a shared
multi-user machine, set `auth_token` even on `127.0.0.1` (or bind a Unix
domain socket with restricted permissions), since other local users can reach
loopback ports.

### Single-tenant trust boundary

`a2a-adapter` is a single-tenant wrapper around an underlying agent.
`auth_token` is a single shared secret for one trust boundary (for example,
one operator or a trusted upstream gateway or control plane), not multi-user
authentication.

Every caller who can access a server instance — whether unauthenticated or
holding the shared `auth_token` — shares:

- **One task namespace:** any caller can list (`ListTasks`), read (including
  prompts in `history`, artifacts, and inline files), subscribe to, cancel, or
  manage push configs for any task in the store.
- **One conversation (`contextId`) namespace:** stateful adapters (such as
  OpenClaw, Claude Code, Codex, Antigravity, Pi, omp, DeepSeek Harness, Hermes,
  and LangGraph) key sessions by `contextId` without a per-caller prefix, so
  two callers sending the same `contextId` share that underlying session.
- **The agent's local environment:** CLI adapters run as one OS user in one
  working directory with shared files, tools, and credentials.

Multi-user authentication, per-caller authorization, and tenant isolation
belong in an upstream service, reverse proxy, or control plane — which should
also isolate `contextId`s or run separate `a2a-adapter` instances per tenant.

## Messages to a running task

A task takes one message at a time. A message whose `taskId` names a task
that is still running is refused, and the agent does not see it:

- JSON-RPC `-32004`, on the A2A 1.0 methods and the v0.3 names
- HTTP 400 on REST

The client can wait for the task to end, or send the message with only the
`contextId`: that starts a new task in the same conversation.

A reply to a task that waits for input runs as before. If two replies
arrive together, one runs and the other is refused.

## Requests without an id

In JSON-RPC, a request without an `id` is a notification. An A2A 1.0 one runs,
but the client gets HTTP 204 and no body, also when it fails. A failure is in the
server log. A v0.3 one does not run and gets an error. To get a reply, send an
`id`.

## How the reply is sent

The result of a task is its artifact, and the final status message repeats the
artifact's text. For Claude Code, Codex, DeepSeek Harness, Pi and omp the result
is only the agent's last message. What the agent says before it, such as "I'll check the
files.", is progress. If you ask for JSON only, the artifact holds the JSON and
nothing else, as long as the agent ends with it.

- With file output enabled for [Antigravity](adapters/antigravity.md#file-output),
  [Claude Code](adapters/claude-code.md#file-output),
  [Codex](adapters/codex.md#file-output),
  [DeepSeek Harness](adapters/deepseek-harness.md#file-output), also in
  [headless mode](adapters/deepseek-harness.md#headless-mode),
  [omp](adapters/omp.md#file-output) or [Pi](adapters/pi.md#file-output), inline files
  follow the final text in the same artifact, not in the status message.
- Progress is sent as a `working` status with a message, and stays in the
  task's `history`. A push receiver gets it too.
- An agent that gives its answer, runs one more command and ends with "Done."
  returns "Done.". Its answer is in `history`.
- A streamed task that fails or is canceled keeps the last message so far as its artifact.
- The text is what the agent wrote, unchanged. An agent can name a path on the
  server in it, also as a `file://` link, such as the private folder that held the
  message's files. Clients cannot open it, and that folder is already gone, but it
  shows where the project is on the server. Files are never sent as such a link,
  only as the parts above.

An adapter that streams (Codex and the headless DeepSeek Harness adapter do not)
sends text when the agent writes it, before anyone knows whether it is the last
message. So in a stream:

- `append: true` adds a piece to the artifact.
- `append` false or missing starts the artifact's text again: drop what came
  before.
- The last piece has `lastChunk: true` and an empty text. A canceled task has no
  such piece.

Other adapters send all their text as the result.

## Task history

A task's `history` holds, in this order:

1. The user's message.
2. The agent's progress messages.
3. If the agent asked a question: the question, the user's reply, and the
   progress messages after it.

The last answer, or the open question, is in `status.message` and not in
`history`. A client that sets `historyLength` gets only that many of the newest
messages, which can be progress messages. `0` leaves `history` out, but not for
a v0.3 client: there `0` means no limit.

Files in the first message are kept without their content or link, only with
their name and type. Files in a later message to the same task are kept as they
were sent. Use a new `messageId` for each message: one that repeats an earlier
id in the task is left out of `history`.

The server keeps the messages as long as the task: in memory, or in your own
`task_store`. The default store evicts the oldest finished tasks until at
most 1000 remain and their inline files total at most 256 MiB. It always
keeps the newest finished task, even if that one task exceeds the limit.
Files in artifacts, history and status messages all count. Anyone who can
read a task, for example with `ListTasks`, can read its messages and files.
The first push of a task carries the user's message to the receiver.

## Push notifications

Push notifications are off by default. Turn them on with
`serve_agent(adapter, push_notifications=True)` or
`to_a2a(..., push_notifications=True)`. On the CLI, pass
`--push-notifications`.

While they are off, a message that carries a push config is refused, and the
agent does not see it: JSON-RPC `-32003`, on the A2A 1.0 methods and the v0.3
names, or HTTP 400 on REST.

Once they are on, push URLs on localhost, private networks, and
cloud-metadata addresses are rejected unless you also pass
`allow_private_push_urls=True` (`--allow-private-push-urls`). A request
that carries a rejected URL fails:

- JSON-RPC `-32602`, on the A2A 1.0 methods and the v0.3 names
- HTTP 400 on REST

Push targets are checked again when the connection opens, and the
connection goes to the checked address. Pushes do not use `HTTP(S)_PROXY`
unless `allow_private_push_urls=True`.

With push on and no `auth_token`, any client can make the server send
requests.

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
file (a `raw` or `url` part), the message is refused, even when it also has
text. The agent does not run and no task is made:

- JSON-RPC `-32005`, on the A2A 1.0 methods and the v0.3 names
- HTTP 400 on REST

The error text is "Attachment input is not enabled (part 2)."; the number is
the file's place in the message. A task that waits for input goes on waiting,
and the client can still answer it.

A few paths accept more. They check each file themselves, and a wrong type or
size fails the task:

- Images: [images.md](images.md)
- Claude Code PDFs and text files:
  [adapters/claude-code.md](adapters/claude-code.md#pdf-files)
- Codex text files: [adapters/codex.md](adapters/codex.md#text-files)
- DeepSeek Harness text files:
  [adapters/deepseek-harness.md](adapters/deepseek-harness.md#text-files), also in
  [headless mode](adapters/deepseek-harness.md#headless-mode)
- Antigravity PDFs and text files:
  [adapters/antigravity.md](adapters/antigravity.md#text-files)
- Pi text files: [adapters/pi.md](adapters/pi.md#text-files)
- omp text files: [adapters/omp.md](adapters/omp.md#text-files)
- OpenClaw text files: [adapters/openclaw.md](adapters/openclaw.md#files-and-images)
- Hermes text files: [adapters/hermes.md](adapters/hermes.md#text-files)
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
started (shells, MCP servers, tool processes). Finding tool processes that
an agent runs outside its own process group needs `ps` from procps: slim Linux
images may lack it (Debian package `procps`). Ctrl+C or closing the
terminal stops running agents immediately; OpenClaw gets up to 5 seconds to stop
its work in the Gateway.

SIGTERM refuses new connections and lets in-flight requests and streams finish
before the server exits. Messages that still wait for their turn also start
after the signal, as long as a client is connected. An agent that does not
finish stops at its own timeout (`--timeout`), if it has one. So with waiting
messages the shutdown can take several agent timeouts.

There is no other limit: pass `timeout_graceful_shutdown` to `serve_agent` to
set one, or send SIGINT (Ctrl+C) after the SIGTERM to stop the agents and end
the server at once (with OpenClaw within about 5 seconds). A second SIGTERM also
stops the running agents. With Claude Code, Codex, Antigravity, Pi, omp, OpenClaw and
headless DeepSeek Harness no waiting message starts after either. Give a process
supervisor a stop timeout that is long enough: after a SIGKILL nothing stops the
agents. This applies to the CLI and `serve_agent`. If you serve `to_a2a()` with your own uvicorn,
SIGTERM cuts streams without a final state.

Hermes runs inside the server, so it is asked to stop and cannot be killed. Ctrl+C or a
second SIGTERM ends only streamed messages: the server waits for the others, also those
that still wait for their turn. A single SIGTERM gives messages with
[files](adapters/hermes.md#before-you-turn-this-on) up to 5 more seconds at the end to
remove them. Ctrl+C after the SIGTERM ends the server at once, and their files can stay
behind.

Agents run detached from the server's terminal, so a tool that prompts on
`/dev/tty` (an SSH passphrase, a GPG pinentry) fails instead of prompting.

A process can keep running if the command that started it has already exited
(for example `npm run dev &`). omp also stops a job that its own shell started
with `&`.
