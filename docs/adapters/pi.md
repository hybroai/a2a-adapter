# Pi

`PiAdapter` runs Pi as an A2A server, with one Pi session per conversation.
Streaming is supported. Example:
[examples/pi_agent.py](../../examples/pi_agent.py).

The result is Pi's last message; earlier ones are sent as progress. See
[How the reply is sent](../server.md#how-the-reply-is-sent).

Pi repeats a failed model request by itself. If it still gets no answer, the
task fails, also when Pi had already said something. The client gets a generic
error. Pi's own message, which can hold provider URLs, goes to the server log;
with image, file input or file output on it is left out there too.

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

## Text files

File input is off by default. With `--file-input`, a message can carry text
files next to its text. It works with any model and does not need `[images]`:

```bash
a2a-adapter pi --file-input
a2a-adapter pi --file-input --file-mime-type text/x-patch --file-mime-type text/x-log
```

The same in Python, and the parts an A2A client would send:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import PiAdapter

pi = PiAdapter(
    working_dir=".", file_input=True, file_mime_types=["text/x-patch", "text/x-log"]
)
parts = [
    Part(text="Does the patch fix the error in the log?"),
    Part(raw=Path("fix.patch").read_bytes(), media_type="text/x-patch"),
    Part(raw=Path("server.log").read_bytes(), media_type="text/x-log"),
]
```

Without a type list, all supported types are accepted: `text/plain`,
`text/markdown`, `text/csv`, `application/json`, `text/x-log`, `text/x-diff`,
and `text/x-patch`. The Agent Card lists the enabled ones. With
`--image-input` as well, one message can hold both.

Send at most 10 files, 3 MiB each and 16 MiB in total before base64. Images
count towards the 10 and the 16 MiB. Files must be valid UTF-8 without NUL
bytes. The message must include nonblank text that does not start with `/`.
URLs, other types, and invalid files fail the whole message before it reaches
Pi.

For each message the adapter saves the files in a new private directory,
`.a2a-files-<random>`, in the working directory, adds their paths to the
prompt, and removes the directory when the turn ends, including after an
error, cancellation, or timeout. The working directory must be writable for
the server. Git ignores the directory, and your own `.gitignore` is not
changed. For a message with files, `--timeout` also covers waiting for the
conversation's earlier messages and for a free place.

Before you turn this on:

- A file can hold instructions the agent follows. Enable it only for clients
  you trust.
- Pi needs a tool that reads files. Its `read` tool is on unless you changed the
  tools, for example with `--no-tools`.
- Pi does not see your filenames, so refer to files by their order ("the
  second file"). If it cannot read one, the adapter does not notice; the prompt
  asks Pi to say so.
- The files exist only for that one message. Send a file again if a later
  message needs it.
- Another conversation or program working in the same directory can read the
  files while the turn runs. Pi can keep what it read in its session after
  the files are gone.
- If the server is killed with `kill -9`, or the removal fails, a
  `.a2a-files-*` directory can stay behind. Delete it when no server is running.
- Pi's own error messages, which can quote the request, are left out of the
  server log.

## File output

Use this only for **trusted clients**. A client can ask Pi to copy
anything it can read. The adapter doesn't change Pi's tools or grant
permissions.

```bash
a2a-adapter pi --file-output
```

In Python, use `PiAdapter(working_dir=".", file_output=True)`.
File output is off by default and independent of `--file-input` and
`--image-input`. It does not require the images extra.

Ask, for example, "Export this table as report.csv." The adapter tells
Pi to put files for you in a private, git-ignored folder for this
message. It does not search the workspace or turn paths in the reply into
attachments. If Pi leaves the folder empty, only text comes back.

- Text streams while Pi works. The adapter waits until Pi has settled,
  its own retries included. Then files follow the last message as inline `raw`
  parts in the same artifact. A file can also be the entire reply. In Python,
  `stream()` yields strings followed by `Part` objects; read `.files` on the
  string returned by `invoke()`.
- Files are considered in filename order: up to 10 regular files, 10 MiB
  each and 16 MiB total before base64. Links and subdirectories are skipped.
  You keep the reply and the other files. A note names up to ten skipped
  entries and explains why.
- Names and contents are untrusted. Types are inferred from extensions,
  with `application/octet-stream` for unknown types. The client's
  [output modes](../server.md#output-modes) can filter files separately.
- A turn that fails, times out or is canceled sends no files. Already
  streamed text may remain. `--timeout` also covers waiting for the
  conversation's earlier messages and for a free place.
- A message that starts with `/` is sent unchanged, so it cannot return files.
- Pi's own error messages, which can quote the request, are left out of the
  server log too.
- Pi receives an absolute path, which may remain in its session. Other
  processes with the same permissions can access the folder while it exists.
  The adapter removes it before sending files. After a hard kill or cleanup
  failure, remove leftover `.a2a-out-*` folders when no server is running.
  Anyone with access to the stored task can read the returned files.

## Sessions

Each A2A conversation (`contextId`) has its own Pi process and its own Pi
session. A new `contextId`, or none, starts a new session that knows nothing
of the others. A known one continues its session, also after a server
restart. The sessions of all conversations are in `--session-dir`; see
[../cli.md](../cli.md#session-state).

- At most 8 turns run at the same time. A message over that waits until one
  of them has ended. Messages of one conversation always run one by one.
- At most 4 processes without a running turn stay open, each for up to 10
  minutes. The next message of a closed one starts Pi again on the same
  session, which takes under a second.
- Closing an idle process also stops programs Pi started in the background
  that it still owns, for example a dev server.
- All conversations work in the same `--cwd` folder and as the same user.
  Separate sessions are not a security boundary.
- A Pi process takes about 150 to 200 MB of memory.
- Pi reads the start of every session file at each start, so it starts more
  slowly once there are thousands of conversations. The adapter never deletes
  a session.
- Two servers must not share a `--session-dir`.

With `--session-id <id>` the server has one fixed session and serves one
conversation: the first `contextId` it receives, until it restarts. A message
of another conversation fails with a message that the agent is already in use.

**After an upgrade from 0.4 or earlier**, conversations start with new
sessions. The old session is still there, and this continues it for one
conversation: `a2a-adapter pi --session-id a2a-pi-agent`. In Python,
`enforce_single_context=False` puts all conversations into that session.

## Cancel

A cancel or a turn timeout stops the Pi process of that conversation and the
commands it runs. Other conversations go on. The next message of the
conversation starts Pi again on the same session. It begins with a short
note that the previous request was stopped and is withdrawn, so that Pi does
not answer that request again. This also happens after a crash. A message that starts with
`/`, also a path, is sent unchanged, and the note waits for the next other
message. A server restart forgets it.

A message can also fail while Pi goes on running, for example because its model
cannot be reached. The next message then begins with a note that the previous
request failed, by the same rules, so that Pi does not run it unasked. To have
it done, send it again or ask Pi to try again.

A process keeps running if the command that started it has already exited
(for example `npm run dev &`).

## Configuration

Pi reads its own settings and installed extensions when a process starts.
Processes stay open between messages, so restart the server after changing
Pi's config.
