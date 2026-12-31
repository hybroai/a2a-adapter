# Antigravity CLI

`AntigravityAdapter` runs the Antigravity CLI (`agy`) as an A2A server.
Streaming is supported. Example:
[examples/antigravity_agent.py](../../examples/antigravity_agent.py).

## CLI

```bash
a2a-adapter antigravity --port 9014
a2a-adapter antigravity --port 9014 -- --model <model> --mode accept-edits
```

The Antigravity CLI uses the credentials cached by an interactive `agy`
login (run `agy` once to sign in), or its Gemini API key / ADC setup.
Shared CLI options and session storage are in [../cli.md](../cli.md).

## Python

```python
from a2a_adapter import AntigravityAdapter, serve_agent

adapter = AntigravityAdapter(working_dir=".")
serve_agent(adapter, port=9014)
```

## Headless runs

Headless runs never stop to ask:

- agy's default headless mode (`auto`) runs shell commands and edits
  files in `--cwd` without asking
- An action its permission policy does not allow is skipped, and the run
  still succeeds
- The agent's questions to the user are skipped

Restrict tools in `~/.gemini/antigravity-cli/settings.json`, or pin a
mode after `--` (for example `-- --mode plan`). In trusted sandboxes
only, `--dangerously-skip-permissions` (or
`A2A_ANTIGRAVITY_SKIP_PERMISSIONS=1`) approves everything.

If a stored Antigravity conversation no longer exists, agy starts a new
one without the earlier history. The adapter logs a warning and uses the
new one from then on.

## Prompt length

The Antigravity CLI takes its headless prompt only as an argument
(`agy --print=<prompt>`). Prompts over about 128 KiB (131,063 bytes,
including any input file list and file output instructions) are rejected;
the client is told the limit and asked to shorten the message.

## Text files

File input is off by default. With `--file-input`, a message can carry
text files and [PDFs](#images-and-pdfs) next to its text:

```bash
a2a-adapter antigravity --file-input
a2a-adapter antigravity --file-input --file-mime-type text/markdown --file-mime-type text/csv
```

The same in Python, and the parts an A2A client would send:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import AntigravityAdapter

agy = AntigravityAdapter(
    working_dir=".", file_input=True, file_mime_types=["text/markdown", "text/csv"]
)
parts = [
    Part(text="Does the second file match the plan in the first?"),
    Part(raw=Path("plan.md").read_bytes(), media_type="text/markdown"),
    Part(raw=Path("results.csv").read_bytes(), media_type="text/csv"),
]
```

Without a type list, all supported types are accepted: `text/plain`,
`text/markdown`, `text/csv`, `application/json`, `text/x-log`,
`text/x-diff`, and `text/x-patch`, and also PDFs. The Agent Card lists the
enabled ones.

Send at most 10 files, 3 MiB per text file and 16 MiB in total before
base64. Text files must be valid UTF-8 without NUL bytes, and the message
must include nonblank text.

URLs, other types, and invalid files fail the whole message before
`agy` runs. Files are checked when it is the message's turn, after earlier
messages of the same conversation. The agent does not see your filenames, so refer to files by
their order ("the second file").

For each message the adapter:

1. Saves the files in a new private directory, `.a2a-files-<random>`, in
   the working directory
2. Adds their paths to the prompt
3. Removes the directory when the task ends, including after an error,
   cancellation, or timeout

The working directory must be writable. Git ignores the directory, and
your own `.gitignore` is not changed.

Before you turn this on:

- A file can hold instructions the agent follows. Enable it only for
  clients you trust.
- Tasks in the same working directory can read each other's files while
  they run. Other local users can see the paths in the process list, not
  the files.
- If the server crashes or is killed with `kill -9`, or the removal fails
  (the log has a warning), the directory stays. With no server running
  there, delete `.a2a-files-*` in the working directory.
- agy's `strict` tool permission asks before every read, and a headless
  run cannot answer, so files do not work with it.
- If agy skips a file for this or another reason, the task still
  completes. The prompt asks the agent to say when it cannot read a
  file, but the adapter does not detect it.
- agy's saved conversation can keep the content after the files are deleted.
  The server's [task history](../server.md#task-history) does not.
- The SDK parses the whole request before these limits apply. Set a
  request size limit at your proxy.
- agy can name a file's path on the server in its reply, also as a `file://` link:
  see [How the reply is sent](../server.md#how-the-reply-is-sent).
- If you supply your own Agent Card, its image types must be ones that
  `--image-input` accepts, or the server does not start. Other file types on
  it are not checked.

## Images and PDFs

`--file-input` also accepts PDFs. `--image-input` accepts static PNG, JPEG,
WebP, and GIF images, and needs the `images` extra:

```bash
pip install "a2a-adapter[images]"
a2a-adapter antigravity --image-input --file-input
a2a-adapter antigravity --image-input --image-mime-type image/png
```

```python
agy = AntigravityAdapter(working_dir=".", image_input=True, file_input=True)
parts = [
    Part(text="Does the chart in the screenshot match the report?"),
    Part(raw=Path("chart.png").read_bytes(), media_type="image/png"),
    Part(raw=Path("report.pdf").read_bytes(), media_type="application/pdf"),
]
```

Use `agy` 1.6.1 or later and a model that reads images and PDFs. This was
checked with `agy` 1.6.6, a personal Google account, and a Gemini model; other
accounts and models were not. The headless CLI takes no attachments, so these
files are saved and removed like [text files](#text-files): the message must
include nonblank text, and everything listed there applies.

Send at most 10 files of all kinds, 3 MiB per image, 10 MiB per PDF and
16 MiB in total before base64. More image limits are in
[../images.md](../images.md#limits).

- **Encrypted PDFs** are refused: "Encrypted PDFs are not supported. Send a
  copy without a password or restrictions." This includes PDFs that open
  without a password but restrict printing or copying, and the rare PDF that
  has the word `/Encrypt` in readable form. The conversation can go on.
- **A file the model refuses** ends the conversation's history. See
  [Sessions](#sessions).
- **Long PDFs** can be read in parts. If an answer misses something, name the
  pages to look at.
- **Large images** are scaled down by `agy` to at most 2,000 pixels per side.
- **Follow-up messages** may not see an earlier image or PDF. Send the file
  again if a later message needs it.

If you used an earlier version:

- `--file-input` now accepts PDFs too. Repeat `--file-mime-type` for each text
  type to keep them out.
- An Agent Card that lists image types, from you or from a subclass, stops the
  server at startup unless `--image-input` accepts each of those types.
  `image/*` and `*/*` are always refused.
- While a conversation is busy, a message with a bad file now fails when its
  turn comes, not at once. If it waits past the timeout, it gets the timeout
  error instead.

## File output

Enable this only for **trusted clients**. A client can ask the agent to copy
anything it can read. `agy` must have permission to write in the working
directory. The adapter does not change its mode or grant permissions.

```bash
a2a-adapter antigravity --file-output
```

In Python, use `AntigravityAdapter(working_dir=".", file_output=True)`.
File output is off by default. Add `--file-input` independently if you also
want to send files to the agent.

Ask, for example, "Export this table as report.csv." The adapter adds a
private, git-ignored outbox path to the prompt for that message. It sends
only files that `agy` puts there. If the tool policy skips a write, `agy`
can still report success. The adapter does not search the project or infer
a file from the reply.

- Text streams during the turn. After `agy` reports `SUCCESS` and exits
  with code zero, inline `raw` parts follow the text in the same artifact.
  Files without text are valid. Python `stream()` yields strings then
  `Part` objects; `invoke()` returns a string with `.files`.
- Up to 10 regular files are sent in filename order, at most 10 MiB each
  and 16 MiB in total before base64. Links and folders are skipped. The
  reply keeps the other files and names up to ten skipped entries with
  reasons, followed by the remaining count.
- Treat filenames and contents as untrusted. Types are inferred from
  extensions, with `application/octet-stream` for unknown types. The
  client's [output modes](../server.md#output-modes) apply separately.
- Failed, canceled or timed-out runs do not return files. Already streamed
  text may remain. The timeout includes waiting for the conversation lock.
- As with input files, the folder name is visible in the process list.
  Other processes with the same permissions can access it during the turn.
  The adapter removes it before delivery. After a hard kill or cleanup
  failure, remove leftover `.a2a-out-*` directories when no server is
  running. Anyone who can read the stored task can read the returned files.

## Sessions

Each A2A conversation (`contextId`) resumes the same Antigravity session
after the server restarts. A request without a `contextId` starts a new
session. See [../cli.md](../cli.md#session-state).

If the model refuses a file that is in the conversation, for example a PDF
with a password, `agy` sends that file again with every later message, so none
of them would work. The adapter then fails the task with "Antigravity could not
process a file in this conversation.", and the next message starts a new
session without the earlier history. It recognizes one known error text. If
every message of a conversation keeps failing for another reason, start a new
one with a new `contextId`.

## Configuration

The Antigravity CLI reads `~/.gemini/antigravity-cli/settings.json`. It
starts a fresh process for each request, so config changes apply to the
next request.
