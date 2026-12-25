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
including the list of attached files) are rejected; the client is told
the limit and asked to shorten the message.

## Text files

File input is off by default. With `--file-input`, a message can carry
text files next to its text:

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
`text/x-diff`, and `text/x-patch`. The Agent Card lists the enabled ones.

Send at most 10 files, 3 MiB each and 16 MiB in total before base64.
Files must be valid UTF-8 without NUL bytes, and the message must
include nonblank text.

URLs, other types, and invalid files fail the whole message before
`agy` runs. The agent does not see your filenames, so refer to files by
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
- An Agent Card you supply yourself is not checked against the enabled
  types.

## Sessions

Each A2A conversation (`contextId`) resumes the same Antigravity session
after the server restarts. A request without a `contextId` starts a new
session. See [../cli.md](../cli.md#session-state).

## Configuration

The Antigravity CLI reads `~/.gemini/antigravity-cli/settings.json`. It
starts a fresh process for each request, so config changes apply to the
next request.
