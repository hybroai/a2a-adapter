# omp

`OmpAdapter` runs omp (oh-my-pi) as an A2A server. Streaming is
supported. Example: [examples/omp_agent.py](../../examples/omp_agent.py).

Each A2A conversation has its own long-lived `omp --mode rpc` process and its
own omp session, like Pi. See [Sessions](#sessions).

The result is omp's last message; earlier ones are sent as progress. See
[How the reply is sent](../server.md#how-the-reply-is-sent). When a
background job reports after the answer, that report is the result.

## CLI

```bash
a2a-adapter omp --port 9015
a2a-adapter omp --port 9015 --model <model> -- --thinking high
```

Set `A2A_OMP_COMMAND` to run omp from a source command. Shared CLI
options are in [../cli.md](../cli.md).

`--model`, `--approval-mode`, and `--session-dir` are server options.
An omp subcommand such as `acp`, or a second `--`, is rejected.
`--provider` after `--` is rejected; give `--model` as `provider/id`.

## Python

```python
from a2a_adapter import OmpAdapter, serve_agent

adapter = OmpAdapter(working_dir=".")
serve_agent(adapter, port=9015)
```

## Before serving it

- omp runs tools without asking unless you pass `--approval-mode`
  (`always-ask`, `always-ask-cached`, `write`, or `yolo`). With an
  approval mode set, a tool call that needs approval is denied: the A2A
  client is not asked.
- omp's own settings stay in effect. `providers.cacheWarming` defaults to
  `idle`, which sends small paid requests between turns to keep the
  provider's prompt cache warm. Each open process does this: up to 4 idle
  ones, for up to 10 minutes. Turn it off in omp's settings or with
  `-- --config <overlay.yml>`.
- Messages starting with `/` run as omp slash commands, from any A2A
  client. That includes plugin installs and model switches. None of them go
  through `--approval-mode`. Commands that need omp's terminal, such as
  `/new`, `/fork`, and `/resume`, do not run: omp (19.8.14) sends them to the
  model as normal text. For a new session, send a message without a
  `contextId`.
- `/session delete` deletes the session of this conversation, and the next
  message starts a new one. The task itself can still be reported as failed.
  `/move` and `/wt` move the session out of the conversation's folder. The
  conversation continues in it until its process is closed (idle, a cancel, a
  timeout or a server restart); the next message then starts a new session in
  `--cwd`.
- Work omp keeps running after its reply (background jobs, goals)
  belongs to the task until omp settles, within `--timeout`. If the last
  of those runs fails, so does the task.
- A turn that ends with no text fails, unless it returns a
  [file](#file-output). A local slash command such as
  `/compact` may print nothing.
- When an omp turn fails, the client gets a generic error. At omp's cost
  cap, that message is the fixed "cost cap" text. omp's message, which
  can hold provider URLs, goes to the server log, but not with image input,
  file input or file output on.
  - omp goes on running. If the turn failed before omp had written any text
    or run a command, for example because its model could not be reached, the
    failed request is taken out of the conversation at once, so that omp does
    not do it with the next message. "Try again" and `/retry` then do not work:
    send the request again. The next message starts with a short note about this,
    so that "retry my last request" makes omp ask for it instead of doing an
    earlier job again. Only if the server was killed with SIGKILL in between,
    the note can be missing.
  - Otherwise, or if omp cannot take it out, omp still sees the failed request.
    The next message then starts with a short note that it failed, and omp
    does not run it unasked. To have it done, send it again or ask omp to try
    again. Once omp was started again, the rules for a stopped request below
    apply.
- A cancel aborts the turn, then stops the omp of that conversation with
  every job it still runs, also one that an earlier turn left running. Other
  conversations go on. The next message starts omp again on the same session.
  - omp gets the cancel grace period (10 seconds, `cancel_grace_timeout`
    in Python) to end the turn. It is killed without waiting longer after
    that, when the abort cannot be written, or on a second cancel.
  - A turn timeout does the same, but omp gets at most 2 seconds after
    `--timeout` to end the turn. Shutdown kills omp without an abort.
  - If omp had not finished an answer and had not run a command, the stopped
    request, with any text omp had begun to write, is taken out of the
    conversation when omp opens the session again, so that omp does not do it
    after all. This also happens after a crash (even one in the first
    command) and after a server restart. The request stays in the session
    file, on a side branch.
  - To have it done after all, or continued, send the request again: omp no
    longer sees it, and `/retry` finds nothing to retry. What a slash command
    changed after a failed request that stayed, such as the model or plan mode,
    can be lost with it at a later start of omp (not the model if `--model` is
    set).
  - The next message starts with a short note about this. A message that
    starts with `/`, also a path, is sent unchanged, and the note waits for
    the next other message.
  - A request stays when omp had run a command for it, also if that command was
    canceled, or had finished a message in its answer. So does an image
    without text, a request followed by `/compact` or `/clear`, and any
    request that omp cannot take out (an older omp, or more than 1 MiB in one
    reply, such as all user text of the session). The note then says that the
    request was stopped and is withdrawn, or that it failed. A server restart
    forgets this note.
- Processes run by omp's daemon (`omp ps`) are not stopped. Jobs are
  left running if omp exits on its own.
- `--model` wins over the model a resumed session recorded. Give it as
  `provider/id`.
- Do not share a `--session-dir` between working directories.

## Images

Image input is off by default. Use omp 19.4.1/19.6.1 RPC v1 and a
vision-capable model. omp requires `--no-extensions`:

```bash
pip install "a2a-adapter[images]"
a2a-adapter omp --image-input -- --no-extensions
```

omp receives text joined by newlines first, then images, and accepts
image-only messages. Shared limits and failure cases are in
[../images.md](../images.md).

## Text files

File input is off by default. With `--file-input`, a message can carry text
files next to its text. It works with any model and does not need `[images]`:

```bash
a2a-adapter omp --file-input
a2a-adapter omp --file-input --file-mime-type text/x-patch --file-mime-type text/x-log
```

The same in Python, and the parts an A2A client would send:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import OmpAdapter

omp = OmpAdapter(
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
omp.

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
- omp needs a tool that reads files, and permission to use it. The approval mode
  `always-ask-cached` asks before it reads a file, so the read is denied. The
  other [approval modes](https://github.com/can1357/oh-my-pi/blob/v19.8.15/docs/approval-mode.md)
  allow it.
- omp does not see your filenames, so refer to files by their order ("the
  second file"). If it cannot read one, the adapter does not notice; the prompt
  asks omp to say so.
- The files exist only for that one message, background jobs included. Send a
  file again if a later message needs it.
- Another conversation or program working in the same directory can read the
  files while the turn runs. omp can keep what it read in its session after
  the files are gone.
- If the server is killed with `kill -9`, or the removal fails, a
  `.a2a-files-*` directory can stay behind. Delete it when no server is running.
- omp's own error messages, which can quote the request, are left out of the
  server log.

## File output

Use this only for **trusted clients**. A client can ask omp to copy
anything it can read. omp must be allowed to write files: an
`--approval-mode` that asks before a write denies it. The adapter doesn't
grant permissions.

```bash
a2a-adapter omp --file-output
```

In Python, use `OmpAdapter(working_dir=".", file_output=True)`.
File output is off by default and independent of `--file-input` and
`--image-input`. It does not require the images extra.

Ask, for example, "Export this table as report.csv." The adapter tells
omp to put files for you in a private, git-ignored folder for this
message. It does not search the workspace or turn paths in the reply into
attachments. If omp leaves the folder empty, only text comes back.

- Text streams while omp works. The adapter waits until omp has settled,
  background jobs included. Then files follow the last message as inline `raw`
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
- omp's own error messages, which can quote the request, are left out of the
  server log too.
- omp receives an absolute path, which may remain in its session. Other
  processes with the same permissions can access the folder while it exists.
  The adapter removes it before sending files. After a hard kill or cleanup
  failure, remove leftover `.a2a-out-*` folders when no server is running.
  Anyone with access to the stored task can read the returned files.

## Sessions

Each A2A conversation (`contextId`) has its own omp process and its own
folder in `--session-dir` for its session. A new `contextId`, or none, starts
a new session that knows nothing of the others. A known one continues its
session, also after a server restart. See
[../cli.md](../cli.md#session-state).

- At most 8 turns run at the same time. A message over that waits until one
  of them has ended. Messages of one conversation always run one by one.
- At most 4 processes without a running turn stay open, each for up to 10
  minutes. The next message of a closed one starts omp again on the same
  session, which takes under a second.
- Closing an idle process also stops programs omp started in the background
  that it still owns, for example a dev server.
- All conversations work in the same `--cwd` folder and as the same user.
  Separate sessions are not a security boundary.
- An omp process takes about 300 MB of memory.
- Two servers must not share a `--session-dir`. The adapter never deletes a
  session.

**After an upgrade from 0.4 or earlier**, conversations start with new
sessions, and the command line cannot continue the old one. It stays on disk,
directly in `--session-dir`. In Python, `enforce_single_context=False` still
opens it and puts all conversations into that one session.

## Configuration

omp reads its own settings and installed extensions when a process starts.
Processes stay open between messages, so restart the server after changing
omp's config.
