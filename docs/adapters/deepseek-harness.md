# DeepSeek Harness

`DeepSeekHarnessAdapter` runs DeepSeek Harness through its Python SDK.
Streaming is supported. Example:
[examples/deepseek_harness_agent.py](../../examples/deepseek_harness_agent.py).

`DeepSeekHarnessHeadlessAdapter` runs the headless CLI. It is stateless,
does not stream, and has no CLI subcommand.

With the SDK adapter the result is the agent's last message; earlier ones are
sent as progress. See
[How the reply is sent](../server.md#how-the-reply-is-sent).

## Install

DeepSeek Harness needs the extra and `DEEPSEEK_API_KEY` in the
environment.

For the CLI:

```bash
uv tool install "a2a-adapter[deepseek-harness]"
```

For the Python SDK, install into the project environment:

```bash
pip install "a2a-adapter[deepseek-harness]"
```

Upgrading an install made without the extra does not add it.
`[all]` leaves out `[deepseek-harness]`; install that extra on its own.

## CLI

```bash
a2a-adapter dsh --port 9013 --model <model>
```

It takes no native options after `--`. Use `--model`, `--provider`,
`--profile`, `--dsh-home`, `--reasoning-effort`, `--max-tokens`, and
`--startup-timeout` instead.

On Windows, pass `--executable` the runtime executable rather than the
`dsh` console script.

Shared CLI options are in [../cli.md](../cli.md).

## Python

```python
from a2a_adapter import DeepSeekHarnessAdapter, serve_agent

dsh = DeepSeekHarnessAdapter(working_dir=".")
serve_agent(dsh, port=9013)
```

## Sessions and timeout

Each A2A conversation (`contextId`) gets its own durable dsh session
under `--dsh-home` (default: `$DSH_HOME`, else
`a2a-adapter/deepseek-harness/<hash of --cwd>/` in the per-user state
directory), so it resumes after the server restarts. Turns run one at a
time across all conversations.

For text, `--timeout` counts only the turn's own run. For images and files it
also covers queueing, checking and saving them.

## Images

Image input is off by default. Install both extras and select the
[image-capable model in the minimum SDK's catalog](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.1-rc.2/packages/llm/llm-deepseek/src/models.ts):

```bash
pip install "a2a-adapter[deepseek-harness,images]"
a2a-adapter dsh --provider deepseek-official --model deepseek-flash --image-input
```

```python
from a2a_adapter import DeepSeekHarnessAdapter

dsh = DeepSeekHarnessAdapter(
    working_dir=".", provider="deepseek-official", model="deepseek-flash", image_input=True
)
```

Use the exact pair above, not the SDK default `deepseek-v4-flash`. This
requires the unpatched `sdk` or `sdk-minimal` profile with its attachment
store. Keep the default `sdk` unless you need the full-access minimal
profile.

Check local profile overrides before enabling: the SDK has no capability
probe. The runtime persists images under `DSH_HOME/attachments/v1` and
may upload them to the model provider.

DeepSeek Harness receives text and inline images in order, and accepts
image-only messages. An incomplete image turn fails even if some text
has already streamed. Headless mode does not accept images.

Shared limits and failure cases are in [../images.md](../images.md).

## Text files

File input is off by default. With `--file-input`, a message can carry text
files next to its text. It works with any model and does not need `[images]`:

```bash
a2a-adapter dsh --file-input
a2a-adapter dsh --file-input --file-mime-type text/x-patch --file-mime-type text/x-log
```

The same in Python, and the parts an A2A client would send:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import DeepSeekHarnessAdapter

dsh = DeepSeekHarnessAdapter(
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
bytes, and the message must include nonblank text. URLs, other types, and
invalid files fail the whole message before the agent runs. As with images, a
turn that does not complete fails even if some text has already streamed.

For each message the adapter saves the files in a new private directory,
`.a2a-files-<random>`, in the working directory, adds their paths to the
prompt, and removes the directory when the task ends, including after an
error, cancellation, or timeout. The working directory must be writable for
the server. Git ignores the directory, and your own `.gitignore` is not
changed.

Before you turn this on:

- A file can hold instructions the agent follows. Enable it only for clients
  you trust.
- Another agent or server working in the same directory can read the files
  while the task runs.
- If the server is killed with `kill -9`, or the removal fails, a
  `.a2a-files-*` directory can stay behind. Delete it when no server is running.
- DeepSeek Harness can keep what it read in its own session after the files are
  gone.
- The agent does not see your filenames, so refer to files by their order ("the
  second file"). If it cannot read one, the adapter does not notice; the prompt
  asks the agent to say so. A custom profile must keep a tool that reads files.

PDFs and other binary files are not supported. The SDK takes only text and
images: its [server](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.3.0-rc.5/packages/sdk/server/README.md)
accepts "raster images, not general file uploads" (checked in 0.2.1-rc.2 and
0.3.0-rc.5). Headless mode accepts no files.
