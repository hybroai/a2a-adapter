# A2A Adapter

[![PyPI version](https://badge.fury.io/py/a2a-adapter.svg)](https://badge.fury.io/py/a2a-adapter)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

**Make any AI agent an A2A Protocol server: a few lines of Python for your own
agent, or one command for a local agent like Claude Code or Pi.**

`a2a-adapter` wraps agent CLIs, local agents, workflow engines, and Python agent
frameworks behind the [A2A (Agent-to-Agent) Protocol](https://github.com/a2aproject/A2A).
It handles AgentCard generation, JSON-RPC, task lifecycle, and streaming through
the official A2A SDK, so your adapter only needs to invoke the underlying agent.

Works with Claude Code, Codex, Antigravity CLI, Pi, omp, OpenClaw, n8n, LangGraph, LangChain,
CrewAI, Ollama, Hermes Agent, and custom Python functions.

## Two Ways to Use It

| | Python SDK | CLI |
|---|---|---|
| **Use it when** | You're writing an agent (or wrapping a framework) and want it to speak A2A | You want to put an existing local agent such as Claude Code or Pi on A2A, without writing code |
| **Install** | `pip install a2a-adapter` in your project's virtualenv | `uv tool install a2a-adapter` (or `pipx install a2a-adapter`) |
| **Run** | `serve_agent(adapter, port=9000)` in your code | `a2a-adapter claude --port 9010` |

Both need Python 3.11+ and serve the same A2A server, with an auto-generated
Agent Card at `/.well-known/agent-card.json`.

## 1. Use It as an SDK

Add A2A support to your own agent code. Install `a2a-adapter` into your
project's virtual environment, with extras for the framework you use:

```bash
pip install a2a-adapter              # core
pip install "a2a-adapter[langchain]" # or [crewai], [langgraph], [all] (all frameworks)
```

`[all]` leaves out `[deepseek-harness]`; install that extra on its own.

Wrap your agent in an adapter and serve it:

```python
from a2a_adapter import CallableAdapter, serve_agent

async def my_agent(inputs: dict) -> str:
    return f"Echo: {inputs['message']}"

adapter = CallableAdapter(func=my_agent, name="Echo Agent")
serve_agent(adapter, port=9000)
```

Your agent is now an A2A server at `http://localhost:9000`, with its Agent
Card at `http://localhost:9000/.well-known/agent-card.json`. To mount it in an
existing ASGI app instead, use `to_a2a(adapter)`.

`serve_agent()` binds `127.0.0.1` by default. To accept remote connections,
bind all interfaces and require a token:

```python
import os

serve_agent(adapter, host="0.0.0.0", auth_token=os.environ["A2A_AUTH_TOKEN"])
```

Push notifications are off by default. `serve_agent(adapter,
push_notifications=True)` (or `to_a2a(..., push_notifications=True)`) turns
them on; push URLs on localhost, private networks and cloud-metadata addresses
are then rejected unless you also pass `allow_private_push_urls=True`. A
request carrying one fails: JSON-RPC `-32602` on the A2A 1.0 methods, HTTP 400
on REST, and `-32603` with the same "Rejected push notification URL" message on
the v0.3 method names (a2a-sdk 1.0 reports all v0.3 handler errors that way).
Push targets are checked again when the connection opens, and the connection
goes to the checked address; pushes do not use `HTTP(S)_PROXY` unless
`allow_private_push_urls=True`. Without `auth_token`, any
client can make the server send requests.

A client can limit what it receives with `acceptedOutputModes` in its send
request. URL, file and data parts whose media type is not in that list are not
sent; text always is. An entry matches a type exactly, as `image/*`, or as
`*/*`; a bare token such as `text` means `text/*` (so a `text/html` or
`text/csv` file part passes `["text"]`), and MIME parameters (including
`q=0`) are ignored. A part with no media type is sent only for
`*/*` (a data part without one counts as `application/json`). If filtering
leaves nothing, the task fails with "The agent's response has no parts in the
accepted output modes." after the agent has run. With no list, every part is
sent, as before. Each entry is one type: `"text/plain, image/png"` matches
nothing.

Most built-in adapters read only text. If a message to one of them has a file
(a `raw` or `url` part), the task fails with "Attachment input is not
enabled." before the agent runs, even when the message also has text. Some
adapters can accept images and Antigravity can accept text files (see below),
and `N8nAdapter(multimodal_mode=True)` accepts files. An adapter you write directly on `BaseA2AAdapter` receives
every message and can read the files from `kwargs["context"].message.parts`.

### Supported SDK Adapters

| Framework or agent | Adapter | Streaming | Example |
|---|---|---:|---|
| Claude Code | `ClaudeCodeAdapter` | Yes | [claude_code_agent.py](examples/claude_code_agent.py) |
| Codex | `CodexAdapter` | No | [codex_agent.py](examples/codex_agent.py) |
| Antigravity CLI (`agy`) | `AntigravityAdapter` | Yes | [antigravity_agent.py](examples/antigravity_agent.py) |
| Pi | `PiAdapter` | Yes | [pi_agent.py](examples/pi_agent.py) |
| omp (oh-my-pi) | `OmpAdapter` | Yes | [omp_agent.py](examples/omp_agent.py) |
| OpenClaw | `OpenClawAdapter` | No | [openclaw_agent.py](examples/openclaw_agent.py) |
| n8n | `N8nAdapter` | No | [n8n_agent.py](examples/n8n_agent.py) |
| LangGraph | `LangGraphAdapter` | Yes | [langgraph_server.py](examples/langgraph_server.py) |
| LangChain | `LangChainAdapter` | Yes | [langchain_agent.py](examples/langchain_agent.py) |
| CrewAI | `CrewAIAdapter` | No | [crewai_agent.py](examples/crewai_agent.py) |
| Ollama | `OllamaAdapter` | Yes | [ollama_agent.py](examples/ollama_agent.py) |
| Hermes Agent | `HermesAdapter` | Yes | [hermes_agent.py](examples/hermes_agent.py) |
| DeepSeek Harness | `DeepSeekHarnessAdapter` | Yes | [deepseek_harness_agent.py](examples/deepseek_harness_agent.py) |
| DeepSeek Harness, headless CLI (stateless) | `DeepSeekHarnessHeadlessAdapter` | No | — |
| Python callable | `CallableAdapter` | Optional | [quickstart.py](examples/quickstart.py) |
| Custom class | `BaseA2AAdapter` | Optional | [custom_adapter.py](examples/custom_adapter.py) |

`CrewAIAdapter` runs each request on its own copy of the crew, and falls back
to one request at a time for crews that cannot be faithfully copied (a timed-out
kickoff may still overlap the next request there).

## 2. Use It as a CLI

Start a classic local agent (Claude Code, Codex, Antigravity CLI, Pi, omp,
OpenClaw, or DeepSeek Harness) as an A2A server with one command.

**Install the CLI** as an isolated tool, so the `a2a-adapter` command lands on
your `PATH`:

```bash
uv tool install a2a-adapter    # or: pipx install a2a-adapter
```

Upgrade later with `uv tool upgrade a2a-adapter`. Avoid a system-wide
`pip install`: macOS's built-in `pip` runs Python 3.9, which is too old, and
Homebrew and many Linux distributions block it (PEP 668).

**Make sure the agent works on its own.** a2a-adapter wraps the agent you
already have; it doesn't install it. For example, install Claude Code and run
`claude` once to sign in. If the agent isn't on `PATH`, pass
`--executable /path/to/agent`.

**Start it from the project directory the agent should work in:**

```bash
a2a-adapter claude --port 9010
a2a-adapter pi --port 9012
a2a-adapter omp --port 9015
a2a-adapter codex --port 9011
a2a-adapter antigravity --port 9014
a2a-adapter openclaw --port 9008
a2a-adapter dsh --port 9013
```

Options before `--` configure the A2A server. Options after `--` are passed
to the underlying agent CLI:

```bash
a2a-adapter claude --port 9010 -- --model <model>
a2a-adapter pi --port 9012 -- --model <model> --thinking high
a2a-adapter omp --port 9015 --model <model> -- --thinking high
a2a-adapter codex --port 9011 -- --model <model> --sandbox workspace-write
a2a-adapter antigravity --port 9014 -- --model <model> --mode accept-edits
a2a-adapter openclaw --port 9008 --agent-id main --thinking high
```

**Send images to Claude Code, Codex, Pi, omp or DeepSeek Harness.** Use a
vision-capable model with Claude Code [streaming input](https://code.claude.com/docs/en/agent-sdk/streaming-vs-single-mode),
local Codex `exec` and `exec resume` with `--image`, Pi 1.10, omp
19.4.1/19.6.1 RPC v1 or the DeepSeek Harness SDK (below). Image input is off
by default. Enable it only for formats your route accepts:

```bash
pip install "a2a-adapter[images]"
a2a-adapter claude --image-input --image-mime-type image/png --image-mime-type image/jpeg
a2a-adapter codex --image-input --image-mime-type image/png
a2a-adapter pi --image-input -- --no-extensions
a2a-adapter omp --image-input -- --no-extensions
```

The same configuration in Python, and the parts an A2A client would send:

```python
from pathlib import Path
from a2a.types import Part
from a2a_adapter import ClaudeCodeAdapter, CodexAdapter, OmpAdapter, PiAdapter

claude = ClaudeCodeAdapter(
    working_dir=".", image_input=True, image_mime_types=["image/png", "image/jpeg"]
)
codex = CodexAdapter(working_dir=".", image_input=True, image_mime_types=["image/png"])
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

Pi and omp require `--no-extensions`: extensions can consume a prompt or replace
its images, so image mode does not accept discovered or explicitly loaded
extensions. Inspect your own settings or project files before enabling image
mode. Omit the MIME list to allow static PNG, JPEG, WebP and GIF. Enabling
images confirms the configured model supports those formats; the server does
not probe it. The Agent Card lists the enabled types. Before each Pi/omp image
turn the adapter checks `get_state` and refuses a model that does not declare
`image` input. Pi also requires `started` acknowledgement and a user message
with the expected image count. Claude and DeepSeek Harness receive text and inline images in order;
Pi and omp receive text joined by newlines first and then images. Codex receives
the images first, followed by the text joined by newlines. **Codex requires
nonblank text**; the other four accept image-only messages. URLs, animated
images, invalid or unsupported files and attachments sent while disabled
fail the whole request rather than running just its text.

Send at most 10 images, 3 MiB each and 16 MiB total before base64, up to
8,000 pixels per side and 16 million pixels per image. Pi and omp image JSON
frames use a 64 MiB project input cap; Pi raises its stdout reader limit to
128 MiB for image mode. These are safety limits, not protocol guarantees.
Provider limits may be lower, especially with conversation history. Pi/omp
and Claude image turns do not retry after acceptance; Pi and omp discard stderr
for the lifetime of an image-enabled process so a later plain turn cannot
reuse it. Set HTTP request size and concurrency limits at your proxy: the SDK
parses the body before image validation. Native agent sessions and the server's
task history may retain inputs.

Codex is the only adapter here that needs temporary image files. Run it locally
and use a private system temporary location without commas (Codex treats a
comma as a path separator). Don't pass `--image`, `-i` or remote options
after `--` in image mode. The adapter ignores client filenames and removes
its task directory after success, error, cancellation or timeout. This does
not remove Codex's own history or protect against a hard server kill.
Codex remains non-streaming.

**Send text files to Antigravity.** Off by default. With `--file-input`, a
message can carry text files next to its text:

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
`text/markdown`, `text/csv`, `application/json`, `text/x-log`, `text/x-diff`
and `text/x-patch`. The Agent Card lists the enabled ones. Send at most 10
files, 3 MiB each and 16 MiB in total before base64, as valid UTF-8 without NUL
bytes, and always with nonblank text. URLs, other types and invalid files fail
the whole message before `agy` runs. The agent does not see your filenames, so
refer to files by their order ("the second file").

For each message the adapter saves the files in a new private directory,
`.a2a-files-<random>`, in the working directory, adds their paths to the
prompt, and removes the directory when the task ends, also after an error,
cancellation or timeout. The working directory must be writable. Git ignores
the directory, and your own `.gitignore` is not changed. Before you turn this
on:

- A file can hold instructions the agent follows. Enable it only for clients
  you trust.
- Tasks in the same working directory can read each other's files while they
  run. Other local users can see the paths in the process list, not the files.
- If the server crashes or is killed with `kill -9`, or the removal fails (the
  log has a warning), the directory stays. With no server running there, delete
  `.a2a-files-*` in the working directory.
- agy's `strict` tool permission asks before every read, and a headless run
  cannot answer, so files do not work with it. If agy skips a file for this or
  another reason, the task still completes: the prompt asks the agent to say
  when it cannot read a file, but the adapter does not detect it.
- agy's saved conversation and the server's task history can keep the content
  after the files are deleted.
- The SDK parses the whole request before these limits apply. Set a request
  size limit at your proxy.
- An Agent Card you supply yourself is not checked against the enabled types.

The adapters send each prompt to Codex and OpenClaw on stdin, so long prompts
are not limited by the OS command-line length; OpenClaw itself rejects prompts over
4 MiB. This needs an OpenClaw release that supports
`openclaw agent --message-file`. The Antigravity CLI takes its headless prompt
only as an argument (`agy --print=<prompt>`), so prompts over about 128 KiB
(131,063 bytes, including the list of attached files) are rejected.

The Antigravity CLI uses the credentials cached by an interactive `agy` login
(run `agy` once to sign in), or its Gemini API key / ADC setup. Headless runs
never stop to ask: agy's default headless mode (`auto`) runs shell commands and
edits files in `--cwd` without asking, an action its permission policy does not
allow is skipped while the run still succeeds, and the agent's questions to the
user are skipped. Restrict tools in `~/.gemini/antigravity-cli/settings.json`,
or pin a mode after `--` (for example `-- --mode plan`). In trusted sandboxes
only, `--dangerously-skip-permissions` (or `A2A_ANTIGRAVITY_SKIP_PERMISSIONS=1`)
approves everything. If a stored Antigravity conversation no longer exists, agy
starts a new one without the earlier history; the adapter logs a warning and
uses the new one from then on.

omp (oh-my-pi) runs as one long-lived `omp --mode rpc` process with one durable
session, like Pi. Before serving it, know that:

- omp runs tools without asking unless you pass `--approval-mode`
  (`always-ask`, `always-ask-cached`, `write` or `yolo`). With an approval mode
  set, a tool call that needs approval is denied: the A2A client is not asked.
- omp's own settings stay in effect. `providers.cacheWarming` defaults to
  `idle`, which sends small paid requests between turns to keep the provider's
  prompt cache warm; turn it off in omp's settings or with
  `-- --config <overlay.yml>`.
- Messages starting with `/` run as omp slash commands, from any A2A client:
  `/new`, `/fork`, `/resume`, plugin installs and model switches included, and
  none of them go through `--approval-mode`. A command that switches sessions
  moves the server to that session (after a restart, omp reopens the newest
  non-empty session in the session directory).
- Work omp keeps running after its reply (background jobs, goals) belongs to
  the task until omp settles, within `--timeout`; if the last of those runs
  fails, so does the task. A turn that ends with no text fails; a local slash
  command such as `/compact` may print nothing.
- When an omp turn fails, the client gets a generic error (a fixed "cost cap"
  message at omp's cost cap) and omp's message, which can hold provider URLs,
  goes to the server log.
- A cancel sends one `abort`. omp is killed, with the background jobs it
  started, if it has not settled and answered within the cancel grace period
  (10 seconds, `cancel_grace_timeout` in Python; an abort that cannot be
  written in that time counts), and at once if writing the abort fails or a
  second cancel arrives; a turn timeout and shutdown always kill it.
  Processes run by omp's daemon (`omp ps`) are not stopped, and jobs are left
  running if omp exits on its own.
- `--model` wins over the model a resumed session recorded (give it as
  `provider/id`: `--provider` after `--` is rejected). Set
  `A2A_OMP_COMMAND` to run omp from a source command. Do not share a
  `--session-dir` between working directories.

Each A2A context gets its own OpenClaw session: `<session_id>-<context_id>` when
the context id is valid as it is and the result fits in 64 characters, otherwise
a readable head plus a digest. A saved session whose context id was altered by earlier releases
(mixed case, punctuation, edge dashes) or did not fit (including UUIDs with a
`--session-id` over 27 characters) starts fresh on its next message. The old
history stays on disk, unused, because it may mix several conversations.

OpenClaw replies can attach media (`mediaUrl` / `mediaUrls`). These are dropped
unless you start the server with `--media-output` (`OpenClawAdapter(media_output=True)`).
With it, each media reference that is a public `https` URL is returned as an A2A
URL part next to the text, in reply order and once per reference, and the Agent
Card lists the media types. The adapter never fetches or reads the media. Local
paths (`/workspace/out.png`, `~/...`, `file:`, `media://inbound/...`), `http:` and
`data:` URLs, URLs with credentials, and hosts on the client's own machine or
network (single-label names such as `localhost`, `*.local`, `*.internal`,
`*.localdomain`, `*.home.arpa`, private and loopback IPs) are not
sent; the server log counts them without showing them. A reply that has text
keeps it. A reply whose only content is media that could not be sent fails: if
OpenClaw gave a `message`, it goes to the server log and the client gets the
generic error; otherwise the client gets "OpenClaw returned media that A2A
clients cannot access." Without `--media-output` the same reply completes empty.
Files ending in `.svg` are labelled `application/octet-stream`, since inline SVG
can carry script.

| Server option | Default | Purpose |
|---|---|---|
| `--cwd` | current directory | Directory the agent works in |
| `--host` / `--port` | `127.0.0.1` / `9000` | Bind address; use `--host 0.0.0.0` with `--auth-token` to accept remote connections |
| `--auth-token` | none, or `$A2A_AUTH_TOKEN` | Require `Authorization: Bearer <token>` on every request except the Agent Card; prefer the variable, since argv is visible in `ps` |
| `--push-notifications` | off | Accept push-notification configs and POST task updates to them |
| `--allow-private-push-urls` | off | With `--push-notifications`, also allow receivers on localhost and private networks |
| `--expose-error-details` | off | Send exception text to clients, for local debugging only |
| `--name` | `<Agent> (<folder>)`, e.g. `Claude Code (my-app)` | Agent Card display name |
| `--description` | `<Agent> agent working in <folder>` | Agent Card description |
| `--skill` | one skill from the card name and description | Agent Card skill as JSON (`id`, `name`, `description`, at least one entry in `tags`, optional `examples`); repeatable |
| `--timeout` | `600` | Total time per request, in seconds |
| `--executable` | `claude`, `codex`, `agy`, `pi`, `omp`, `openclaw`; for `dsh`, the runtime bundled with the SDK | Path to the agent executable |

On POSIX, cancel, timeout and shutdown stop the agent and everything it
started (shells, MCP servers, tool processes). Ctrl+C or closing the terminal stops running agents
immediately; SIGTERM lets in-flight requests finish (uvicorn's graceful
timeout), then stops them.
Agents run detached from the server's terminal, so a tool that prompts on
`/dev/tty` (an SSH passphrase, a GPG pinentry) fails instead of prompting.

**Errors.** When a task fails, the client gets a generic message with the task
id, and the exception goes to the server log: exception text can hold URLs,
paths and tokens. In your own adapter, raise `UserFacingError("...")` to show
the client that message. `--expose-error-details` (`expose_error_details=True`
on `to_a2a` / `serve_agent`) sends the raw text, for local debugging only. The
CLI's failed row always shows the error; the traceback needs `--debug`.

Pi source commands can be selected without a shell wrapper:

```bash
A2A_PI_COMMAND='npx tsx /path/to/pi/packages/coding-agent/src/cli.ts' \
  a2a-adapter pi --port 9012
```

DeepSeek Harness runs through its Python SDK rather than a CLI, so it needs
the extra (`uv tool install "a2a-adapter[deepseek-harness]"`; upgrading an
install made without it does not add it) and `DEEPSEEK_API_KEY` in the
environment. It takes no native options after `--`;
use `--model`, `--provider`, `--profile`, `--dsh-home`, `--reasoning-effort`,
`--max-tokens` and `--startup-timeout` instead. Each A2A conversation
(`contextId`) gets its own durable dsh session under `--dsh-home` (default:
`$DSH_HOME`, else `a2a-adapter/deepseek-harness/<hash of --cwd>/` in the
per-user state directory below), so it resumes after the server restarts.
Turns run one at a time across all conversations. For text, `--timeout` counts
only the turn's own run. For images it also covers queueing and decoding. On Windows, pass
`--executable` the runtime executable rather than the `dsh` console script.

```bash
a2a-adapter dsh --port 9013 --model <model>
```

For inline images, install both extras and select the [image-capable model in
the minimum SDK's catalog](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.1-rc.2/packages/llm/llm-deepseek/src/models.ts):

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
store. Keep the default `sdk` unless you need the full-access minimal profile.
Check local profile overrides before enabling: the SDK has no capability
probe. The runtime persists images under `DSH_HOME/attachments/v1` and may
upload them to the model provider. An incomplete image turn fails even if
some text has already streamed. Headless mode does not accept images.

Run `a2a-adapter -help` for the supported agents, or
`a2a-adapter <agent> -help` for agent-specific usage.
The adapter owns protocol and session flags such as Pi's and omp's
`--mode rpc`, Codex's `--json`, and Antigravity's `-p`/`--print`,
`--output-format` and `--conversation`; those flags cannot be overridden after
`--` (for omp, `--model`, `--approval-mode` and `--session-dir` are server
options instead, and an omp subcommand such as `acp` or a second `--` is
rejected).

Claude Code, Codex, Antigravity, Pi and omp keep their session state per user, outside the
project: under `$XDG_STATE_HOME/a2a-adapter/<agent>/<hash of --cwd>/`, or
`~/.local/state/a2a-adapter/...` when `XDG_STATE_HOME` is unset. Each working
directory gets its own store. With Claude Code, Codex and Antigravity, each A2A
conversation (`contextId`) resumes the same agent session after the server
restarts; requests without a `contextId` all share one saved session. Pi keeps
its single session (`--session-id`) for the working directory; omp reopens the
newest session in its session directory.

Versions up to 0.2.15 kept this state in `<cwd>/.a2a-adapter/`, which is no
longer read. To keep existing Codex or Pi sessions, move the contents of
`<cwd>/.a2a-adapter/<agent>/` into the new directory, which this prints
(run it in the agent's working directory; agent is `codex` or `pi`):

```bash
python -c "from a2a_adapter.base_adapter import default_state_dir; print(default_state_dir('codex', '.'))"
```

Otherwise delete the old folder. Old Claude Code entries were never reused and
can just be deleted.

### Configuring the Agent

The adapter runs the agent non-interactively (for example `claude -p` or
`codex exec`), so there's no agent UI to change settings in. You configure it
the same way you would without the adapter, in two ways:

- **The agent's own config files.** The adapter runs the agent as you, in the
  `--cwd` folder, so it reads your usual setup: `~/.claude/settings.json`,
  `CLAUDE.md`, and MCP servers for Claude Code; `~/.codex/config.toml` and
  `AGENTS.md` for Codex; `~/.gemini/antigravity-cli/settings.json` for the
  Antigravity CLI; Pi's and omp's settings and installed extensions. Claude Code,
  Codex, Antigravity, and OpenClaw start a fresh process for each request, so changes apply
  to the next request. Pi and omp keep one process running, so restart the server
  after changing their config.
- **Native CLI flags after `--`.** Use these for settings that should apply
  only to this server, such as a different model or sandbox mode.

## Documentation

- [Quick Start](QUICKSTART.md) - end-to-end setup and testing guide
- [Examples](examples/README.md) - runnable examples for each adapter
- [Architecture](ARCHITECTURE.md) - SDK delegation, request flow, and internals
- [Changelog](CHANGELOG.md) - release notes and migration history
- [Contributing](CONTRIBUTING.md) - development setup and contribution guide

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=hybroai/a2a-adapter&type=Date&legend=top-left&v=2)](https://www.star-history.com/?repos=hybroai%2Fa2a-adapter&type=date&legend=top-left)

## License

Apache-2.0 - see [LICENSE](LICENSE).

Built by [HYBRO AI](https://hybro.ai). Powered by the
[A2A Protocol](https://github.com/a2aproject/A2A).
