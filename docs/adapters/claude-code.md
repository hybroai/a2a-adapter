# Claude Code

`ClaudeCodeAdapter` runs Claude Code as an A2A server. Streaming is
supported. Example: [examples/claude_code_agent.py](../../examples/claude_code_agent.py).

The result is Claude Code's last message; earlier ones are sent as progress. See
[How the reply is sent](../server.md#how-the-reply-is-sent).

## CLI

```bash
a2a-adapter claude --port 9010
a2a-adapter claude --port 9010 -- --model <model>
```

Install Claude Code and run `claude` once to sign in. Shared CLI options
and session storage are in [../cli.md](../cli.md).

## Python

```python
from a2a_adapter import ClaudeCodeAdapter, serve_agent

adapter = ClaudeCodeAdapter(working_dir=".")
serve_agent(adapter, port=9010)
```

## Images

Image input is off by default. Enable it only with Claude Code
[streaming input](https://code.claude.com/docs/en/agent-sdk/streaming-vs-single-mode)
and a vision-capable model:

```bash
pip install "a2a-adapter[images]"
a2a-adapter claude --image-input --image-mime-type image/png --image-mime-type image/jpeg
```

Claude Code receives text and inline images in order, and accepts
image-only messages. Shared limits and failure cases are in
[../images.md](../images.md).

## PDF files

File input is off by default. With `--file-input`, a message can carry PDFs,
with or without text, and [text files](#text-files):

```bash
a2a-adapter claude --file-input
```

The same in Python, and the parts an A2A client would send:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import ClaudeCodeAdapter

claude = ClaudeCodeAdapter(working_dir=".", file_input=True)
parts = [
    Part(text="Which numbers changed between these two reports?"),
    Part(raw=Path("q1.pdf").read_bytes(), media_type="application/pdf"),
    Part(raw=Path("q2.pdf").read_bytes(), media_type="application/pdf"),
]
```

Use Claude Code 2.1.284 or later and a model that reads PDFs. This does not
need the `images` extra. The Agent Card lists the enabled types while the
option is on. With `--image-input` as well, one message can hold text, images,
and PDFs; Claude Code gets them in the order you send them.

Send at most 10 files, 10 MiB per PDF and 16 MiB in total before base64.
Images and text files count towards both. URLs, other types, and empty, truncated, or
mislabeled files fail the whole message before Claude Code runs. Claude does
not see your filenames, so refer to files by their order ("the second PDF").

Claude can still refuse a PDF, for example one with a password or too many
pages. The task then fails with "Claude Code could not process an attached
file.", and the conversation can go on. The task fails only when Claude has
finished its turn: until then it works without the file, and can still run
tools. If you cancel in that time, or it times out, the next message with a
file can fail with the same error; send it again. Limits on
[pages](https://platform.claude.com/docs/en/build-with-claude/pdf-support) and
[request size](https://platform.claude.com/docs/en/api/overview#request-size-limits)
depend on the model and provider; Amazon Bedrock takes 20 MB per request,
which is less than 16 MiB of files in base64.

Before you turn this on:

- A file can hold instructions the agent follows. Enable it only for clients
  you trust.
- The adapter does not write PDFs to disk, but Claude Code can keep them in its
  own session. Later messages can send them again, so a long conversation can
  reach a provider limit that one message does not.
- The server reads the whole request before these limits apply. Set a request
  size limit at your proxy.
- If you supply your own Agent Card, it is not checked against the enabled
  file types.

## Text files

`--file-input` also accepts text files next to a text prompt. To accept only
some types, name each one:

```bash
a2a-adapter claude --file-input --file-mime-type text/x-patch --file-mime-type text/x-log
a2a-adapter claude --file-input --file-mime-type application/pdf    # PDFs only
```

In Python, use `file_mime_types=["text/x-patch", "text/x-log"]`. The supported
types are `text/plain`, `text/markdown`, `text/csv`, `application/json`,
`text/x-log`, `text/x-diff`, and `text/x-patch`.

Each file can have up to 3 MiB, and must be valid UTF-8 without NUL bytes. The
message must include nonblank text. The limits on count and total size, and the
rules for files that are refused, are those of PDFs.

Unlike a PDF, a text file is saved to disk: Claude can then search a long log
instead of taking all of it into the conversation. For each message the adapter
saves the files in a new private directory, `.a2a-files-<random>`, in the
working directory, adds their paths to the prompt, and removes the directory
when the turn ends, including after an error, cancellation, or timeout. The
working directory must be writable for the server. Git ignores the directory,
and your own `.gitignore` is not changed.

- Claude Code [reads files in the working directory](https://code.claude.com/docs/en/permissions)
  without asking. Keep its `Read` tool if you limit the tools, and add no deny
  rule that covers the directory.
- Claude must run in the working directory: `--worktree` and `--remote` are
  refused while text files are on. They still work with PDFs only.
- The files exist only for that one message. Send a file again if a later
  message needs it. Claude can keep what it read in its session.
- If Claude cannot read a file, the adapter does not notice; the prompt asks
  Claude to say so.
- Another conversation or program working in the same directory can read the
  files while the turn runs.
- If the server is killed with `kill -9`, or the removal fails, a
  `.a2a-files-*` directory can stay behind. Delete it when no server is running.

## File output

Enable this only for **trusted clients**: a client can ask Claude to copy
anything it can read. Claude must already be allowed to write in its working
directory. The adapter doesn't grant permissions or change your project settings.

```bash
a2a-adapter claude --file-output
```

In Python, use `ClaudeCodeAdapter(working_dir=".", file_output=True)`.
File output is off by default and independent of `--file-input` and
`--image-input`. For example, with PDF input enabled too, attach a report
and ask Claude to export a table from it as a CSV.

The adapter tells Claude where to put files for this message. Only files in
that private, git-ignored outbox are sent. If Claude doesn't write a file
there, the adapter doesn't look elsewhere. Run Claude locally, not in a
separate worktree. Don't pass `--input-format` or `--replay-user-messages`.

- Text streams as before. After Claude reports success and exits, files
  follow the final text in the same artifact. Files alone are valid too.
  Python `stream()` yields strings followed by `Part` objects; `invoke()`
  returns a string with the parts in `.files`.
- Up to 10 regular files, 10 MiB each and 16 MiB total before base64, are
  sent in filename order. Links and folders are skipped. You keep the reply
  and the other files; a note names up to ten skipped entries and explains why.
- Each `raw` part has a filename and a media type inferred from the extension
  (`application/octet-stream` if unknown). Treat both the name and content
  as untrusted. Client [output modes](../server.md#output-modes) still apply.
- A failure, refused input, cancel or timeout sends no files. Already streamed
  text may remain. The timeout includes waiting for the conversation lock.
- The adapter removes the outbox before returning files. Other processes
  with the same permissions can access it while it exists. A hard kill or
  cleanup failure can leave `.a2a-out-*` folders behind. Remove leftovers
  when no server is running. Returned files remain in the stored task.

## Sessions

Each A2A conversation (`contextId`) resumes the same Claude Code session
after the server restarts. A request without a `contextId` starts a new
session. See [../cli.md](../cli.md#session-state).

A message that was canceled, timed out or crashed stays part of the
conversation, also when it was the first one. If it was stopped in its first
seconds, before Claude Code had saved it, the next message does not know it.

## Configuration

Claude Code reads `~/.claude/settings.json`, `CLAUDE.md`, and MCP
servers. It starts a fresh process for each request, so config changes
apply to the next request.
