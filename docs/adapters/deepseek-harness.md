# DeepSeek Harness

`DeepSeekHarnessAdapter` runs DeepSeek Harness through its Python SDK.
Streaming is supported. Example:
[examples/deepseek_harness_agent.py](../../examples/deepseek_harness_agent.py).

`DeepSeekHarnessHeadlessAdapter` runs the headless CLI. It is stateless,
does not stream, and has no CLI subcommand. It is described in
[Headless mode](#headless-mode); everything before that is about the SDK adapter.

The result is the agent's last message; earlier ones are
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

For text alone, `--timeout` counts only the turn's own run. With image or
file attachments, or with file output enabled, it also covers queueing,
preparing the input and collecting the reply.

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
has already streamed.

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

PDFs and other binary files are not supported as input. The SDK takes only text and
images: its [server](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.3.0-rc.5/packages/sdk/server/README.md)
accepts "raster images, not general file uploads" (checked in 0.2.1-rc.2 and
0.3.0-rc.5).

## File output

Use this only for **trusted clients**. A client can ask the agent to copy
anything it can read. The default `sdk` profile allows workspace writes;
if you use a custom profile, it needs a tool that can write files. The
adapter doesn't change the profile or grant permissions.

```bash
a2a-adapter dsh --file-output
```

In Python, use `DeepSeekHarnessAdapter(working_dir=".", file_output=True)`.
File output is off by default and independent of `--file-input` and
`--image-input`. It does not require the images extra.

Ask, for example, "Export this table as report.csv." The adapter tells
DeepSeek Harness to put files for you in a private, git-ignored folder for
this message. It does not search the workspace or turn paths in the reply
into attachments. If the agent leaves the folder empty, only text comes back.

- Text streams while the agent works. After a successful turn, files follow
  the last message as inline `raw` parts in the same artifact. A file can also
  be the entire reply. In Python, `stream()` yields strings followed by
  `Part` objects; read `.files` on the string returned by `invoke()`.
- Files are considered in filename order: up to 10 regular files, 10 MiB
  each and 16 MiB total before base64. Links and subdirectories are skipped.
  You keep the reply and the other files. A note names up to ten skipped
  entries and explains why.
- Names and contents are untrusted. Types are inferred from extensions,
  with `application/octet-stream` for unknown types. The client's
  [output modes](../server.md#output-modes) can filter files separately.
- Incomplete turns fail, even after partial text. Files are not delivered
  if the runtime fails, times out or is canceled. Already streamed text
  may remain.
- The agent receives an absolute path because a session can change directories.
  That path may remain in its history. Other processes with the same permissions
  can access the folder while it exists. The adapter removes it before sending
  files. After a hard kill or cleanup failure, remove leftover `.a2a-out-*`
  folders when no server is running. Anyone with access to the stored task
  can read the returned files.

## Headless mode

`DeepSeekHarnessHeadlessAdapter` runs `dsh --profile headless` once per message.
Every message is a new `dsh` session, so a `contextId` carries no history. Text
files and images in, and files out, are off by default:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import DeepSeekHarnessHeadlessAdapter, serve_agent

dsh = DeepSeekHarnessHeadlessAdapter(working_dir=".", file_input=True, file_output=True)
parts = [
    Part(text="Add a total row and send me the table as report.csv."),
    Part(raw=Path("sales.csv").read_bytes(), media_type="text/csv"),
]
serve_agent(dsh, port=9014)
```

**Not checked with the real agent.** This follows the source of `dsh` 0.2.1rc2 and
is tested with a stand-in for the CLI. Whether the model opens the files and
writes to the folder has not been tried. Newer versions are not tested either.

**Input.** `file_input=True` accepts the same [text files](#text-files), with the
same limits, as the SDK adapter; `file_mime_types` picks some of the types. The
message must include nonblank text. PDFs are not supported: `dsh` has no tool that
reads them.

`image_input=True` accepts static PNG, JPEG, WebP and GIF images and needs the
`images` extra; `image_mime_types` picks some of the types. Limits are in
[../images.md](../images.md#limits). The model must take images. The default one,
`deepseek-flash`, does; `deepseek-v4-pro` does not. The adapter cannot see which
model a profile or `--patch` selects: with a text-only model `dsh` refuses to open
the image, and the task can still complete.

**Output.** `file_output=True` returns what the agent puts in a private folder for
the message, with the [limits above](#file-output). `invoke()` returns the text
with `.files`.

Both kinds of folder (`.a2a-files-<random>` and `.a2a-out-<random>`) are in the
working directory, which must be writable for the server. They are removed when
the task ends, after `dsh` and the commands it still runs have been stopped.
After a hard kill, delete leftovers when no server is running.

Before you turn this on:

- **Trusted clients only.** A file can hold instructions the agent follows, and a
  client can ask for a copy of anything the agent can read.
- **`dsh` must be allowed to write** for file output. Its default permission mode
  is. With `DSH_PERMISSION_MODE=read-only` it is not.
- **A file can be incomplete.** A shell command that runs for more than 60 seconds
  goes on in the background. If the agent answers without waiting for it, `dsh`
  ends the command and still reports success, and the adapter sends what is in
  the folder. For a long export, ask the agent to wait until the command has
  finished.
- **The text can be an interim sentence**, such as "I'll save it now", if the agent
  writes nothing after its last command.
- **A file the agent does not read is not noticed.** The prompt asks the agent to
  say so. Its `read` tool cuts lines after 2,000 characters, so it needs a shell
  command for a JSON file in one line.
- **`dsh` keeps its session**, with what it read, under `DSH_HOME/sessions`, and a
  copy of each image it opened under `DSH_HOME/attachments/v1`. Very long command
  output can also stay in the system's temporary directory.
- **Your own Agent Card**, if you supply one, can list only image types that
  `image_input` accepts once `file_input` or `image_input` is on. Otherwise the
  server does not start.
- **Don't pass `--session-id` or `--json` in `cli_args`** with these options. The
  first makes all messages share one session. With the second, a reply without
  text or files is no longer noticed.

If `dsh` fails on a message with files, the client and the log only say "DeepSeek
Harness could not process the attached files." Send a message without files to see the
error of `dsh` in the server log, such as a missing API key. For messages without
files the log has that error also with `file_output` on. It is what `dsh` prints on
stderr, so it can hold the model's reasoning and the path of the output folder.
With `expose_error_details` the client sees it too.
