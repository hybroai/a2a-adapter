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

For text, `--timeout` counts only the turn's own run. For images it also
covers queueing and decoding.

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
