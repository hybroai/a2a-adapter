# OpenClaw

`OpenClawAdapter` runs OpenClaw as an A2A server. Streaming is not
supported. Example: [examples/openclaw_agent.py](../../examples/openclaw_agent.py).

## CLI

```bash
a2a-adapter openclaw --port 9008
a2a-adapter openclaw --port 9008 --agent-id main --thinking high
a2a-adapter openclaw --port 9008 --local   # without OpenClaw's Gateway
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

## Gateway or `--local`

OpenClaw's Gateway must be running: it runs the messages, several
conversations at a time. A normal OpenClaw install starts it as a
background service; `openclaw gateway status` shows its state. When it is
not reachable, the task fails after about 20 seconds with "Could not reach
OpenClaw's Gateway. Start it, or start this server with --local."

The agent works in the Gateway's process, so it uses the workspace and
environment configured there. `--cwd`, `working_directory` and `env_vars`
only apply to the `openclaw` command that passes the message on. With
[files or images](#files-and-images), `--cwd` is also where they are saved, and
should be the agent's workspace.

With `--local` (`OpenClawAdapter(local=True)`) that command runs the message
itself. Use it when you have no Gateway. OpenClaw allows one such run at a
time and none next to a Gateway:

- Messages wait for each other, also those of different conversations. The
  wait does not count toward `--timeout`, except for a message with files.
- While a Gateway or another `openclaw agent --local` runs, tasks fail with
  "OpenClaw refused a --local run, usually because its Gateway or another
  OpenClaw command is running. Stop it, or start this server without
  --local."

Releases up to 0.5.0 always ran OpenClaw with `--local`. If you have no
Gateway, add `--local` when you upgrade.

## Cancel and timeout

On cancel, timeout or shutdown the adapter asks `openclaw` to stop the
message in the Gateway and gives it 5 seconds before killing it. The work
can go on in the Gateway in these cases:

- The Gateway does not confirm the stop within that time. On Linux it can
  have only 1 second: with some Node.js installs (such as nvm) `openclaw`
  starts itself a second time and gives that process no longer.
- The cancel arrives in the moment before the Gateway accepts the message.
- The agent already answered and waits for its subagents. They finish, and
  their result is added to the OpenClaw session.
- The adapter runs on Windows, where the command is killed at once.

With `--local`, the command and everything it started are killed at once.

[Files](#files-and-images) exist only until the `openclaw` command has ended. Work
that goes on after that, in the cases above, after the command lost its
connection to the Gateway, or in subagents and background commands the agent
left running, no longer finds them.

For a message with files, `--timeout` also covers the wait for earlier messages
of the conversation (with `--local`, of all conversations).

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

## Files and images

Both are off by default. With `--file-input`, a message can carry text files next to
its text, and with `--image-input` images. Images need the `images` extra
(`pip install "a2a-adapter[images]"`):

```bash
openclaw agents list   # shows the workspace of each agent
a2a-adapter openclaw --file-input --cwd ~/.openclaw/workspace --name "OpenClaw"
a2a-adapter openclaw --file-input --image-input --cwd ~/.openclaw/workspace --name "OpenClaw"
```

Without `--name` the Agent Card would say "OpenClaw (workspace)". The same in
Python, and the parts an A2A client would send:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import OpenClawAdapter

adapter = OpenClawAdapter(
    working_directory=str(Path("~/.openclaw/workspace").expanduser()),
    file_input=True,
    image_input=True,
)
parts = [
    Part(text="Does the chart match the table?"),
    Part(raw=Path("errors.csv").read_bytes(), media_type="text/csv"),
    Part(raw=Path("chart.png").read_bytes(), media_type="image/png"),
]
```

**Not checked with the real agent.** This follows the source of OpenClaw
2026.12.25 and is tested with a fake CLI only, not with the real one.

`openclaw agent` takes only text. So for each message with files the adapter saves
them in a new private folder, `.a2a-files-<random>`, in `--cwd`, adds their absolute
paths to the prompt, and removes the folder when the command has ended, also after
an error, cancel or timeout. Git ignores the folder. The agent opens the files with
its own tools. By its source, OpenClaw also loads an image into the message by itself
when the path has no spaces, quotes or brackets and is in the agent's workspace.

Types and limits of text files are those of
[Codex text files](codex.md#text-files): text, Markdown, CSV, JSON, logs, diffs and
patches, at most 10 files, 3 MiB each and 16 MiB in total. Images are static PNG, JPEG, WebP and GIF, with the limits in
[../images.md](../images.md#limits); they count towards the 10 files and 16 MiB.
`--file-mime-type` and `--image-mime-type` pick some of the types. The message must
include nonblank text. The agent does not see your filenames, so refer to files by
their order ("the second file"). PDFs are not supported.

**What OpenClaw needs.** The adapter cannot check any of this:

- The Gateway runs on the same machine and as the same user as the adapter: only
  that user can read the files.
- The agent is not sandboxed.
- `--cwd` is the workspace of the agent you serve, and the server can write there.
  By its source, OpenClaw reads files elsewhere too, but not for an agent that is limited to its
  workspace (`tools.fs.workspaceOnly` or a permission mode). On macOS, a Gateway
  that runs as a background service may have no access to folders such as
  `~/Documents`.
- The agent has a tool that can read files. In OpenClaw's built-in runtime that is
  `read`, which the `messaging` and `minimal` tool profiles leave out. A Codex
  runtime uses its own shell instead, which a sandbox or a restricted tool policy
  turns off.
- For images, the agent's model takes images.

If one of these is missing, the task can still complete: the prompt asks the agent to
say when it cannot read a file, and only its answer shows the problem. So test your
setup with one message: attach a small file that holds a made-up word, and ask for
the word. For images, do the same with a picture of a word.

Before you turn this on:

- **Trusted clients only.** A file can hold instructions the agent follows, and
  OpenClaw agents often have broad access, such as a shell and your messaging
  accounts.
- **OpenClaw keeps what the agent read, and the images it loaded**, in its transcript
  after the files are gone. It sends images again with later messages until it
  compacts the conversation.
- **A model provider can refuse an image** that passed the checks, for example for its
  content. The image could then stay in the conversation and make its later messages
  fail too. If that happens, start a new conversation (a new `contextId`).
- Other conversations of the agent can see the folder while the message runs.
- If the server is killed with `kill -9`, or the removal fails, the folder stays in
  the workspace. Delete `.a2a-files-*` there when no server is running.
- A reply can name the path of a file: see
  [How the reply is sent](../server.md#how-the-reply-is-sent).
- If you supply your own Agent Card, its image types must be ones that
  `--image-input` accepts, or the server does not start.

If OpenClaw fails while it works on a message with files, the client gets the generic
error, and the log only says "OpenClaw file request failed", because OpenClaw's own
error can quote a file.
To see that error, send a message without files, or run `openclaw logs --follow` for
the Gateway's log. "Could not save the files" in the log means that `--cwd` is
missing or not writable.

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

The Gateway keeps running between requests, so OpenClaw's own rules decide
when a config change applies. With `--local`, OpenClaw starts a fresh process
for each request, so changes apply to the next one.
