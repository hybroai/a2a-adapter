# Codex

`CodexAdapter` runs Codex as an A2A server. Streaming is not supported.
Example: [examples/codex_agent.py](../../examples/codex_agent.py).

The result is Codex's last message; earlier ones are sent as progress. See
[How the reply is sent](../server.md#how-the-reply-is-sent).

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

## Text files

File input is off by default. With `--file-input`, a message can carry text
files next to its text:

```bash
a2a-adapter codex --file-input
a2a-adapter codex --file-input --file-mime-type text/x-patch --file-mime-type text/x-log
```

The same in Python, and the parts an A2A client would send:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import CodexAdapter

codex = CodexAdapter(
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
and `text/x-patch`. The Agent Card lists the enabled ones. PDFs are not
supported. With `--image-input` as well, one message can hold both.

Send at most 10 files, 3 MiB each and 16 MiB in total before base64. Images
count towards the 10 and the 16 MiB. Files must be valid UTF-8 without NUL
bytes, and the message must include nonblank text. URLs, other types, and
invalid files fail the whole message before Codex runs.

For each message the adapter saves the files in a new private directory,
`.a2a-files-<random>`, in the working directory, adds their paths to the
prompt, and removes the directory when the task ends, including after an
error, cancellation, or timeout. The working directory must be writable for
the server; Codex only needs to read, so every `--sandbox` mode works. Git
ignores the directory, and your own `.gitignore` is not changed.

Codex must run in the working directory: `-C`, `--cd`, `--worktree`, and remote
options after `--` are refused while file input is on.

Before you turn this on:

- A file can hold instructions the agent follows. Enable it only for clients
  you trust.
- Tasks in the same working directory can read each other's files while they
  run.
- If the server is killed with `kill -9`, or the removal fails, a
  `.a2a-files-*` directory can stay behind. Delete it when no server is running.
- Codex can keep what it read in its own session after the files are gone.
- Codex does not see your filenames, so refer to files by their order ("the
  second file"). If it cannot read one, the adapter does not notice; the prompt
  asks Codex to say so.

## File output

Codex needs write access to the working directory. `codex exec` is read-only
by default. The adapter never changes the sandbox. Enable file output only
for **trusted clients**: they can ask for a copy of any file Codex can read.

```bash
a2a-adapter codex --file-output -- --sandbox workspace-write
```

In Python:

```python
from a2a_adapter import CodexAdapter

codex = CodexAdapter(
    working_dir=".", file_output=True, cli_args=["--sandbox", "workspace-write"]
)
```

Ask, for example, "Export the results as a CSV file." The adapter tells
Codex to put files for the user in a new, private, git-ignored folder for
that message. It doesn't search the project or interpret paths in the reply.
If Codex leaves the folder empty, only its text comes back. `--file-input`
and `--image-input` are independent of `--file-output`, which is off by default.

- The `response` artifact holds the last message followed by inline `raw`
  parts with `filename` and `mediaType`. A file without a text reply is valid.
  Direct Python callers can read the parts from `(await codex.invoke(...)).files`.
- Files are considered in filename order, up to 10 files, 10 MiB each and
  16 MiB total before base64. Only regular files directly in the folder are
  sent. Links and subdirectories are skipped.
- If a file cannot be sent, you still get the reply and the other files.
  The reply names up to ten skipped entries and gives the remaining count,
  for example ``[Not sent: `dump.sql` (over 10 MiB)]``. If the directory
  itself cannot be read, the reply says so instead.
- Types are inferred from extensions, not verified. Unknown types use
  `application/octet-stream`. Treat names and contents as untrusted.
  The client's [output modes](../server.md#output-modes) filter the parts
  separately, without adding a warning.
- As for file input, Codex must run locally in the working directory.
  `--timeout` includes waiting for the previous message in the conversation.
  Failed, canceled or timed-out turns return no files.
- The adapter removes `.a2a-out-<random>` after each turn. Other processes
  with the same permissions can access it while the turn runs. After a hard
  kill or cleanup failure, remove leftover folders when no server is running.
  Returned files remain available to anyone who can read the stored task.

## Sessions

Each A2A conversation (`contextId`) resumes the same Codex session after
the server restarts. A request without a `contextId` starts a new
session. See [../cli.md](../cli.md#session-state).

A message that was canceled, timed out or crashed stays part of the
conversation, also when it was the first one. If it was stopped before Codex
finished its first step, such as a command, the next message may not know it.

## Configuration

Codex reads `~/.codex/config.toml` and `AGENTS.md`. It starts a fresh
process for each request, so config changes apply to the next request.
