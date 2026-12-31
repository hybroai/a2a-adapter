# Image input

Image input is off by default. It is available for Antigravity CLI, Claude
Code, Codex, Pi, omp, DeepSeek Harness, OpenClaw, and Hermes. Use a vision-capable model,
and enable it only for formats your route accepts:

- Antigravity CLI: `agy` 1.6.1 or later, see
  [adapters/antigravity.md](adapters/antigravity.md#images-and-pdfs)
- Claude Code: [streaming input](https://code.claude.com/docs/en/agent-sdk/streaming-vs-single-mode)
- Codex: local `exec` and `exec resume` with `--image`
- Pi 1.10
- omp 19.4.1/19.6.1 RPC v1
- DeepSeek Harness SDK: [adapters/deepseek-harness.md](adapters/deepseek-harness.md)
- DeepSeek Harness headless (Python only, not checked with the real agent):
  [adapters/deepseek-harness.md](adapters/deepseek-harness.md#headless-mode)
- OpenClaw, on the same machine (not checked with the real agent):
  [adapters/openclaw.md](adapters/openclaw.md#files-and-images)
- Hermes (Python only, not checked with the real agent):
  [adapters/hermes.md](adapters/hermes.md#images)

```bash
pip install "a2a-adapter[images]"
a2a-adapter claude --image-input --image-mime-type image/png --image-mime-type image/jpeg
a2a-adapter codex --image-input --image-mime-type image/png
a2a-adapter antigravity --image-input
a2a-adapter pi --image-input -- --no-extensions
a2a-adapter omp --image-input -- --no-extensions
```

The same configuration in Python, and the parts an A2A client would send:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import (
    AntigravityAdapter,
    ClaudeCodeAdapter,
    CodexAdapter,
    OmpAdapter,
    PiAdapter,
)

claude = ClaudeCodeAdapter(
    working_dir=".", image_input=True, image_mime_types=["image/png", "image/jpeg"]
)
codex = CodexAdapter(working_dir=".", image_input=True, image_mime_types=["image/png"])
agy = AntigravityAdapter(working_dir=".", image_input=True)
pi = PiAdapter(
    working_dir=".", cli_args=["--no-extensions"], image_input=True
)
omp = OmpAdapter(
    working_dir=".", cli_args=["--no-extensions"], image_input=True
)
parts = [
    Part(text="What changed in this screenshot?"),
    Part(raw=Path("screen.png").read_bytes(), media_type="image/png"),
]
```

Pi and omp require `--no-extensions`. Extensions can consume a prompt or
replace its images, so image mode does not accept discovered or
explicitly loaded extensions. Inspect your own settings or project files
before enabling image mode.

Omit the MIME list to allow static PNG, JPEG, WebP, and GIF. Enabling
images confirms that the configured model supports those formats; the
server does not probe it. The Agent Card lists the enabled types.

Before each Pi or omp image turn, the adapter checks `get_state` and
refuses a model that does not declare `image` input. Pi also requires a
`started` acknowledgement and a user message with the expected image
count.

How each adapter receives the parts:

- Claude Code and the DeepSeek Harness SDK: text and inline images, in order
- Pi and omp: text joined by newlines first, then images
- Codex: images first, then the text joined by newlines
- Antigravity, headless DeepSeek Harness and OpenClaw: the text joined by newlines,
  then a list of the saved image files, in order
- Hermes: the text joined by newlines first, then images

**Antigravity, Codex, headless DeepSeek Harness and OpenClaw require nonblank text.**
The others accept image-only messages.

These fail the whole request, rather than running just its text:

- URLs
- Animated images
- Invalid or unsupported files

Hermes is an exception for images that pass these checks: if the model takes no images, or
its provider refuses one, the task can complete without the image. See
[adapters/hermes.md](adapters/hermes.md#images).

A Claude Code task also fails when Claude refuses a file that passed these
checks: "Claude Code could not process an attached file." The conversation can
go on. If the model refuses a file with Antigravity, the next message starts
without the earlier history: see
[adapters/antigravity.md](adapters/antigravity.md#sessions).

While image and file input are both off, a message with any file is refused
before a task exists. See [server.md](server.md#attachments).

These adapters also take other files, each with an option of its own:

- Antigravity: PDFs and text files, see
  [adapters/antigravity.md](adapters/antigravity.md#images-and-pdfs)
- Claude Code: [PDFs](adapters/claude-code.md#pdf-files) and
  [text files](adapters/claude-code.md#text-files)
- Codex: text files, see [adapters/codex.md](adapters/codex.md#text-files)
- DeepSeek Harness: text files, see
  [adapters/deepseek-harness.md](adapters/deepseek-harness.md#text-files), also in
  [headless mode](adapters/deepseek-harness.md#headless-mode)
- Pi: text files, see [adapters/pi.md](adapters/pi.md#text-files)
- omp: text files, see [adapters/omp.md](adapters/omp.md#text-files)
- OpenClaw: text files, see [adapters/openclaw.md](adapters/openclaw.md#files-and-images)
- Hermes: text files, see [adapters/hermes.md](adapters/hermes.md#text-files)

## Limits

Send at most 10 images, 3 MiB each and 16 MiB total before base64, up to
8,000 pixels per side and 16 million pixels per image. PDFs and
text files in the same message count towards the 10 and the 16 MiB.

Pi and omp image JSON frames use a 64 MiB project input cap. Pi raises
its stdout reader limit to 128 MiB for image mode. These are safety
limits, not protocol guarantees. Up to 8 conversations can run a turn at the
same time, each with images of its own in memory. Provider limits may be
lower, especially with conversation history.

Pi, omp, and Claude image turns do not retry after acceptance. Pi and omp
discard stderr for the lifetime of an image-enabled process, so a later
plain turn cannot reuse it.

Set HTTP request size and concurrency limits at your proxy: the SDK
parses the body before image validation. Native agent sessions may retain
inputs. The server's [task history](server.md#task-history) keeps the text, not
the images.

## Image files on disk

Antigravity, Codex, headless DeepSeek Harness and OpenClaw need temporary image files.
Those of all but Codex are in the working directory: see
[adapters/antigravity.md](adapters/antigravity.md#text-files),
[adapters/deepseek-harness.md](adapters/deepseek-harness.md#headless-mode) and
[adapters/openclaw.md](adapters/openclaw.md#files-and-images).
The rest of this section is about Codex.

Run it locally, and use a private system temporary location without
commas. Codex treats a comma as a path separator. Don't pass `--image`,
`-i`, or remote options after `--` in image mode.

The adapter ignores client filenames and removes its task directory after
success, error, cancellation, or timeout. This does not remove Codex's
own history or protect against a hard server kill. Codex remains
non-streaming.

See also [adapters/codex.md](adapters/codex.md).
