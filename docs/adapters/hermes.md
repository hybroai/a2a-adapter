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

## Files and images

Both are off by default. With `file_input=True`, a message can carry text files next to
its text, and with `image_input=True` images. Images need the `images` extra
(`pip install "a2a-adapter[images]"`):

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import HermesAdapter

adapter = HermesAdapter(file_input=True, image_input=True)
parts = [
    Part(text="Does the chart match the table?"),
    Part(raw=Path("errors.csv").read_bytes(), media_type="text/csv"),
    Part(raw=Path("chart.png").read_bytes(), media_type="image/png"),
]
```

**Not checked with the real agent.** This follows the source of Hermes 1.1.2 and is
tested with a fake Hermes only, not with the real one.

Types and limits are those of [Codex text files](codex.md#text-files): text, Markdown,
CSV, JSON, logs, diffs and patches, at most 10 files, 3 MiB each and 16 MiB in total.
Images are static PNG, JPEG, WebP and GIF, with the limits in
[../images.md](../images.md#limits); they count towards the 10 files and 16 MiB.
`file_mime_types` and `image_mime_types` pick some of the types. A message with text files
must include nonblank text; an image can come alone. The agent does not see your
filenames, so refer to files by their order ("the second file"). PDFs are not supported.
While both options are off, a message with a file is refused before a task is made: see
[../server.md](../server.md#attachments).

### Text files

For each message the adapter saves the files in a new private folder,
`.a2a-files-<random>`, in Hermes's own folder for documents
(`~/.hermes/cache/documents`; it follows `HERMES_HOME`, and older installs can have
`~/.hermes/document_cache` instead), and adds their paths to the prompt. It removes the folder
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

### Images

The adapter does not save images. Hermes gets them in the message itself, after the text.

- **Later messages do not have the image**, only what the agent said about it: Hermes
  keeps the text of a message in its history, not the image. Send the image again if a
  later question needs it.
- **A model without vision.** Hermes then has another model, its auxiliary vision model,
  describe the image. That is one more model call, and the image can go to another
  provider that is set up in Hermes. Hermes does the same for a model it does not know,
  unless its config says `supports_vision`. If the description fails, the task goes on
  without it.
- **A provider that refuses the image**, also because `supports_vision` is set for a model
  that takes no images. Hermes then asks again with the text alone, and the task completes
  without the image.

In the last two cases only the answer shows that the image is missing: the prompt asks the
agent to say so. Test your setup with a picture of a word.

### Before you turn this on

- **Trusted clients only.** A file can hold instructions the agent follows, and Hermes
  has tools.
- **Hermes keeps what the agent read** in its session history after the files are gone.
- **A failed run fails the task**, also when Hermes returns text next to the error, since
  that text can quote a file or path. Text messages still return it.
- **Files can stay on disk** after `kill -9`, after SIGTERM followed by Ctrl+C, and after
  SIGTERM if a tool ignores the interrupt for 5 seconds. Hermes does not clean them up:
  delete `.a2a-files-*` in its folder for documents (see [Text files](#text-files)) when no
  server is running.
- Ctrl+C does not interrupt a run whose client does not stream. The server waits for it,
  its files stay until it ends, and a message that waits behind it still runs.
- If you supply your own Agent Card, its image types must be ones that `image_input`
  accepts, or the server does not start.

If a message with files or images fails, the client gets the generic error, and the log
says only "Hermes file request failed", at which step, and the kind of error. For "while
running", look in Hermes's own logs. For "while saving", check the version of Hermes, and
the space and permissions of its `cache/documents` folder.
