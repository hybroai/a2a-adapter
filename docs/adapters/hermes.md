# Hermes Agent

`HermesAdapter` exposes Hermes Agent as an A2A server. Streaming is
supported. Hermes is SDK-only; the CLI does not start it. Example:
[examples/hermes_agent.py](../../examples/hermes_agent.py).

Clone [hermes-agent](https://github.com/NousResearch/hermes-agent), put
it on `PYTHONPATH`, and run `hermes setup` once for
`~/.hermes/config.yaml` and API keys.

```python
from a2a_adapter import HermesAdapter, serve_agent

adapter = HermesAdapter()
serve_agent(adapter, port=9010)
```

## Files

Text files are off by default. With `file_input=True`, a message can carry them next to
its text:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import HermesAdapter

adapter = HermesAdapter(file_input=True)
parts = [
    Part(text="Which row fails the import?"),
    Part(raw=Path("errors.csv").read_bytes(), media_type="text/csv"),
]
```

**Not checked with the real agent.** This follows the source of Hermes 1.1.2 and is
tested with a fake Hermes only, not with the real one.

Types and limits are those of [Codex text files](codex.md#text-files): text, Markdown,
CSV, JSON, logs, diffs and patches, at most 10 files, 3 MiB each and 16 MiB in total.
`file_mime_types` picks some of the types. The message must include nonblank text. The
agent does not see your filenames, so refer to files by their order ("the second file").
PDFs are not supported. While the option is off, a message with a file is refused before a
task is made: see [../server.md](../server.md#attachments).

For each message the adapter saves the files in a new private folder,
`.a2a-files-<random>`, in Hermes's own folder for documents
(`~/.hermes/cache/documents`), and adds their paths to the prompt. It removes the folder
when the agent has stopped, also after an error, cancel or timeout. Background commands
and subagents that go on after that no longer find the files. A later message in the
conversation has only what the agent said and read before.

**What Hermes needs.** The adapter cannot check most of this:

- Hermes 1.0.8 or later. With an older one, messages with files fail.
- A toolset that can read files.
- A sandbox that gets the folder, as Hermes sets it up for its own gateways. Docker with
  session isolation (`container_persistent: false`) does not: the client gets "Hermes
  cannot read files in its current sandbox."
- On a remote backend such as SSH or Modal, Hermes copies the folder itself, at most
  every 5 seconds. So a new file can arrive late, and its copy goes only with the next
  sync. A sync can also fail and repeat when the files of another message go meanwhile.
  `HERMES_FORCE_FILE_SYNC=1` turns the 5 seconds off.

The prompt asks the agent to say when it cannot read a file, and only its answer shows
the problem. So test your setup with one message: attach a small file that holds a
made-up word, and ask for the word.

Before you turn this on:

- **Trusted clients only.** A file can hold instructions the agent follows, and Hermes
  has tools.
- **Hermes keeps what the agent read** in its session history after the files are gone.
- **A failed run fails the task**, also when Hermes returns text next to the error, since
  that text can quote a file or path. Text messages still return it.
- **Files can stay on disk** after `kill -9`, after SIGTERM followed by Ctrl+C, and after
  SIGTERM if a tool ignores the interrupt for 5 seconds. Hermes does not clean them up:
  delete `~/.hermes/cache/documents/.a2a-files-*` when no server is running.
- Ctrl+C does not interrupt a run whose client does not stream. The server waits for it,
  and its files stay until it ends.

If a message with files fails, the client gets the generic error, and the log says only
"Hermes file request failed", at which step, and the kind of error. For "while running",
look in Hermes's own logs. For "while saving", check the version of Hermes, and the space
and permissions of its `cache/documents` folder.
