# a2a-adapter API Reference

**API line**: 0.2 | **A2A SDK**: `a2a-sdk` 1.4 or newer 1.x | **Python**: >=3.11 | **License**: Apache-2.0

For installation and quickstart, see SKILL.md.

## Public API

All imports come from `a2a_adapter`:

```python
from a2a_adapter import (
    # Core
    BaseA2AAdapter,           # Abstract base -- subclass for custom adapters
    AdapterMetadata,          # Dataclass for AgentCard auto-generation
    CancelledByAdapterError,  # Raise from invoke()/stream() when cancel() stopped the task
    UserFacingError,          # Raise to show the client this message; other exception text stays in the log
    # Server
    serve_agent,       # One-line server: adapter -> uvicorn
    to_a2a,            # Adapter -> ASGI app (for production deployment)
    build_agent_card,  # Adapter -> AgentCard
    # Loader
    load_adapter,      # Factory: config dict -> adapter instance
    register_adapter,  # Decorator: register third-party adapters
    # Built-in adapters (lazy-loaded)
    N8nAdapter,
    LangChainAdapter,
    LangGraphAdapter,
    CrewAIAdapter,
    OpenClawAdapter,
    ClaudeCodeAdapter,
    CodexAdapter,
    AntigravityAdapter,
    HermesAdapter,
    PiAdapter,
    OmpAdapter,
    DeepSeekHarnessAdapter,
    DeepSeekHarnessHeadlessAdapter,
    CallableAdapter,
    OllamaAdapter,
    OllamaClient,
)
```

`BaseAgentAdapter`, `load_a2a_agent` and `build_agent_app` are deprecated v0.1 exports kept for backwards compatibility.

Every adapter below also accepts the AgentCard fields `name`, `description`, `skills`, `documentation_url` and `icon_url`, plus a provider dict (`provider=`, or `agent_provider=` on `HermesAdapter` and the DeepSeek Harness adapters, whose `provider` means the model provider).

## Built-in Adapters

### N8nAdapter -- n8n webhook

```python
from a2a_adapter import N8nAdapter, serve_agent

adapter = N8nAdapter(
    webhook_url="http://localhost:5678/webhook/agent",  # Required
    timeout=30,               # HTTP timeout (seconds)
    headers={"Authorization": "Bearer xxx"},  # Extra headers
    max_retries=2,            # Retry count
    backoff=0.25,             # Retry backoff in seconds
    retry_on_server_error=False,  # Also retry 5xx, read timeouts, dropped connections (idempotent webhooks only)
    payload_template=None,    # Base payload; its keys win over client-supplied JSON
    message_field="message",  # Payload field name (default: "message")
    parse_json_input=True,    # Auto-parse JSON strings
    input_mapper=None,        # Optional: (raw_input, context_id) -> dict
    default_inputs=None,      # Merge into every request
    multimodal_mode=False,    # Enable file/image support in requests and responses
    name="My Agent",
    description="Does X",
)
serve_agent(adapter, port=9000)
```

With `multimodal_mode=False`, a message with a file is refused (JSON-RPC `-32005`). Multimodal mode adds `file_field`, `image_field`, `encode_files_base64`, `fetch_file_urls`, `max_file_bytes`, `supported_input_types` and `supported_output_types`. In multimodal mode the adapter returns multimodal responses when the workflow returns structured content.

### LangChainAdapter -- LangChain Runnable (auto-streaming)

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from a2a_adapter import LangChainAdapter, serve_agent

chain = ChatPromptTemplate.from_template("Answer: {input}") | ChatOpenAI(model="gpt-4o-mini")
adapter = LangChainAdapter(
    runnable=chain,           # Required: any LangChain Runnable
    input_key="input",        # Key to wrap user text (default: "input")
    output_key=None,          # Extract specific output key
    timeout=60,               # Seconds
    streaming=None,           # None: auto-detect astream(); True/False to force
    name="LangChain Agent",
    description="Answers questions",
)
serve_agent(adapter, port=9001)
```

Also accepts `parse_json_input`, `input_mapper` and `default_inputs` (see Input Handling Pipeline).

### LangGraphAdapter -- LangGraph CompiledGraph (auto-streaming)

```python
from a2a_adapter import LangGraphAdapter, serve_agent

graph = builder.compile()  # Your LangGraph compiled graph
adapter = LangGraphAdapter(
    graph=graph,              # Required: CompiledGraph
    input_key="messages",     # Input key (default: "messages")
    output_key=None,          # Extract specific output key
    state_key=None,           # State key for streaming text (default: output_key or auto-detect)
    timeout=60,               # Seconds
    streaming=None,           # None: auto-detect; True/False to force
    config=None,              # Base RunnableConfig for every run
    thread_id_key="thread_id",  # configurable key that receives the A2A context_id
    name="LangGraph Agent",
    description="Workflow agent",
)
serve_agent(adapter, port=9002)
```

When `input_key="messages"`, user text is auto-wrapped in `HumanMessage` if `langchain_core` is available. Also accepts `parse_json_input`, `input_mapper` and `default_inputs`.

### CrewAIAdapter -- CrewAI Crew

```python
from a2a_adapter import CrewAIAdapter, serve_agent

adapter = CrewAIAdapter(
    crew=your_crew,           # Required: CrewAI Crew instance
    timeout=300,              # Execution timeout (seconds)
    inputs_key="inputs",      # Key for crew inputs (default: "inputs")
    name="CrewAI Agent",
    description="Research crew",
)
serve_agent(adapter, port=9003)  # No streaming support
```

Also accepts `parse_json_input`, `input_mapper` and `default_inputs`.

### OpenClawAdapter -- OpenClaw CLI

```python
from a2a_adapter import OpenClawAdapter, serve_agent

adapter = OpenClawAdapter(
    thinking="low",           # off/minimal/low/medium/high/xhigh
    agent_id=None,            # OpenClaw agent ID, e.g. "main"
    session_id=None,          # Auto-generated if None
    timeout=600,              # Subprocess timeout (seconds)
    openclaw_path="openclaw", # Binary path
    cli_args=None,            # Extra native CLI arguments
    working_directory=None,   # CWD for subprocess
    env_vars=None,            # Extra environment variables
    media_output=False,       # Return attached media as A2A URL parts
    local=False,              # True: run without OpenClaw's Gateway
    image_input=False,        # Accept inline images next to text; needs [images]
    image_mime_types=None,    # Subset of the image types; needs image_input=True
    file_input=False,         # Accept inline text files next to text
    file_mime_types=None,     # Subset of the text types; needs file_input=True
)
serve_agent(adapter, host="127.0.0.1", port=9004)  # cancel() stops the turn in the Gateway
```

OpenClaw's Gateway must be running; it runs the turns with its own workspace and environment, so `working_directory` and `env_vars` only reach the `openclaw` command. `local=True` runs each turn in that command instead (`openclaw agent --local`): one at a time for the whole server, and only while no Gateway runs. An unreachable Gateway, or a local run refused because of one, fails the task with a `UserFacingError` that says what to do.

The prompt goes to OpenClaw on stdin (`openclaw agent --message-file`), so it needs an OpenClaw release with that option.

With `media_output=True`, `invoke()` returns `list[Part]` when the reply attaches media: text parts and `Part(url=..., media_type=...)` in reply order, each reference once. Only public `https` URLs are sent. Local paths, other schemes, URLs with credentials and local or private hosts are skipped and logged as counts. A reply with nothing but unsendable media fails: with OpenClaw's top-level `message` as a `RuntimeError` (generic error to the client), otherwise as a `UserFacingError`. The Agent Card adds the media types to its output modes only when this is enabled.

`file_input=True` (CLI: `--file-input`, `--file-mime-type`) accepts the text files of Antigravity below, with the same storage and limits, next to nonblank text; no PDFs. `image_input=True` (CLI: `--image-input`, `--image-mime-type`) accepts static PNG, JPEG, WebP and GIF the same way; it needs `[images]` and a model that takes images. Both are off by default and for trusted clients only. The agent opens the files itself: OpenClaw must run on this machine as the same user, without a sandbox, and `working_directory` should be the workspace that `openclaw agents list` shows for the agent. The adapter cannot check that; a wrong setup shows only in the agent's answer, so test it with one message. The files are gone once the `openclaw` command has ended. For a message with files the timeout includes the wait for earlier messages, and a failure only says "OpenClaw file request failed" in the log. This follows the source of OpenClaw 2026.12.25 and is tested with a fake CLI only, not with the real one.

### Local coding-agent adapters

Claude Code, Codex, Antigravity CLI, Pi, omp and DeepSeek Harness can be exposed from Python or directly through the `a2a-adapter` CLI (see CLI below). Hermes is an in-process Python SDK integration. These agents run tools on the host for whoever can reach the server, so bind to `127.0.0.1` unless clients are trusted.

```python
from a2a_adapter import (
    ClaudeCodeAdapter, CodexAdapter, AntigravityAdapter, PiAdapter, OmpAdapter, HermesAdapter,
    DeepSeekHarnessAdapter, DeepSeekHarnessHeadlessAdapter,
)

claude = ClaudeCodeAdapter(working_dir="/path/to/project")  # claude_path, cli_args, skip_permissions,
                                                            # file_input, file_mime_types, file_output
codex = CodexAdapter(working_dir="/path/to/project")        # codex_path, cli_args, bypass_approvals,
                                                            # skip_git_check (needed outside a git repo), env_vars,
                                                            # file_input, file_mime_types, file_output
agy = AntigravityAdapter(working_dir="/path/to/project")    # agy_path, cli_args, skip_permissions, env_vars,
                                                            # image_input, image_mime_types,
                                                            # file_input, file_mime_types, file_output
pi = PiAdapter(working_dir="/path/to/project")              # pi_command, model, model_provider,
                                                            # session_id, session_dir, enforce_single_context,
                                                            # file_input, file_mime_types, file_output
omp = OmpAdapter(working_dir="/path/to/project")            # omp_command, cli_args, model, approval_mode,
                                                            # session_dir, cancel_grace_timeout, enforce_single_context,
                                                            # file_input, file_mime_types, file_output
hermes = HermesAdapter(model=None, provider=None)           # enabled_toolsets, max_workers,
                                                            # image_input, image_mime_types,
                                                            # file_input, file_mime_types
dsh = DeepSeekHarnessAdapter(working_dir="/path/to/project")
dsh_headless = DeepSeekHarnessHeadlessAdapter(working_dir="/path/to/project")
```

Claude Code, Codex and Antigravity save one agent session per A2A `contextId` under `$XDG_STATE_HOME/a2a-adapter/<agent>/<hash of working_dir>/` (default `~/.local/state/...`), so conversations resume after a server restart.

**Codex inline images**: install `[images]`, use local Codex with a vision
model and enable `CodexAdapter(working_dir=".", image_input=True,
image_mime_types=["image/png"])` or `a2a-adapter codex --image-input
--image-mime-type image/png`. Omit the subset for static PNG, JPEG, WebP and GIF.
Send inline `Part(raw=..., media_type=...)` plus nonblank text in the current
message. For direct calls pass `context=ctx` to `invoke`. Codex processes
images in order before the joined text, on new and resumed turns. The adapter
uses task-private files in the system temp directory (no commas), not client
filenames. Don't pass `-i`, `--image` or remote options in this mode. The same
count, dimension and raw byte limits apply as for Claude. No streaming.

**Claude Code file output**: `a2a-adapter claude --file-output` or
`ClaudeCodeAdapter(working_dir=".", file_output=True)`. Requires trusted
clients and existing write access. Uses the same outbox and limits as Codex.
`stream()` yields text first and `raw` parts only after success; `invoke()`
returns a string with `.files`. Can be combined with file or image input.

**Codex file output**: `a2a-adapter codex --file-output -- --sandbox workspace-write`
or `CodexAdapter(working_dir=".", file_output=True, cli_args=["--sandbox", "workspace-write"])`.
Off by default. Only for trusted clients: Codex can copy anything it can read.
The prompt names a per-message outbox in the working directory. Files follow
the reply as `raw` parts (`invoke()` returns a string with `.files`).
At most 10 regular files, 10 MiB each and 16 MiB total; skipped entries are
named in the reply. Requires local exec and write access.

**Codex text files**: `CodexAdapter(working_dir=".", file_input=True)` or
`a2a-adapter codex --file-input`. Types, storage and limits are those of
Antigravity below; images in the same message count towards the 10 files and
16 MiB. Not with `-C`, `--cd`, `--worktree` or remote options.

**DeepSeek Harness text files**: `DeepSeekHarnessAdapter(working_dir=".",
file_input=True)` or `a2a-adapter dsh --file-input`, with any model. Types,
storage and limits are those of Antigravity below; images in the same message
count towards the 10 files and 16 MiB. No PDFs: the SDK takes only text and
images.

**Antigravity file output**: `a2a-adapter antigravity --file-output` or
`AntigravityAdapter(working_dir=".", file_output=True)`. Off by default;
trusted clients and workspace write permission only. The outbox instruction
counts toward the `--print=` byte limit. Uses the same limits as Codex.
`stream()` yields text then `raw` parts after success; `invoke()` returns a
string with `.files`. A skipped write need not cause `agy` to fail.

**Pi and omp file output**: `a2a-adapter pi --file-output`,
`a2a-adapter omp --file-output`, or `file_output=True` on `PiAdapter` or
`OmpAdapter`. Off by default; trusted clients and write access only. Uses the
same outbox and limits as Codex. `stream()` yields text, then `raw` parts once the
agent has settled; `invoke()` returns a string with `.files`. A message that starts
with `/` returns no files.

**Pi and omp text files**: `a2a-adapter pi --file-input`,
`a2a-adapter omp --file-input`, or `file_input=True` on `PiAdapter` or
`OmpAdapter`, with any model. Types, storage and limits are those of Antigravity
below; images in the same message count towards the 10 files and 16 MiB. The text
must not start with `/`. The agent needs its file-reading tool; omp's approval
mode `always-ask-cached` denies it.

**Antigravity text files**: `AntigravityAdapter(working_dir=".", file_input=True,
file_mime_types=["text/csv"])` or `a2a-adapter antigravity --file-input
--file-mime-type text/csv`. Omit the subset for all supported types:
`text/plain`, `text/markdown`, `text/csv`, `application/json`, `text/x-log`,
`text/x-diff` and `text/x-patch`. Send inline `Part(raw=..., media_type=...)`
plus nonblank text; for direct calls pass `context=ctx`. Limits: 10 files,
3 MiB each, 16 MiB in total, valid UTF-8 without NUL bytes. URLs and other types
fail the message before a turn. Files are saved in a private, git-ignored
`.a2a-files-<random>` directory in the working directory, which must be
writable, and removed when the turn ends; a crash can leave one behind. Client
filenames are not passed on, so refer to files by order. Enable it only for
trusted clients, since a file can hold instructions the agent follows. It does
not work with agy's `strict` tool permission, and a file agy skips is not
detected.

**Antigravity images and PDFs**: `file_input=True` also accepts `application/pdf`
(10 MiB each). `image_input=True, image_mime_types=["image/png"]` or `--image-input
--image-mime-type image/png` accepts static PNG, JPEG, WebP and GIF (3 MiB each) and
needs `[images]`. Both need `agy` 1.6.1 or later and a model that reads them. Storage,
prompt and the other rules are those of Antigravity text files above: nonblank text,
10 files and 16 MiB over all kinds. Encrypted PDFs are refused, including those that
only restrict printing or copying. If the model refuses a file, the task fails and
the conversation's next message starts without the earlier history.

**Hermes text files and images**: `HermesAdapter(file_input=True, image_input=True)`
(Python only). Text files have the types and limits above, need nonblank text and Hermes
1.0.8+, and are saved in Hermes's `cache/documents` folder until the agent's thread has
ended. Images (needs `[images]`) go natively after the text and can come alone; a later
message does not have them, and a model or provider that takes no images can mean a
completed task without the image. A failed or interrupted run fails the task even if
Hermes returned text. Tested with a fake Hermes only.

**Native image input** (optional `a2a-adapter[images]`) is available in
`AntigravityAdapter` (see above), `OpenClawAdapter` (see above), `HermesAdapter` (see above), `DeepSeekHarnessHeadlessAdapter` (see below), `ClaudeCodeAdapter`, `CodexAdapter`, `PiAdapter`,
`OmpAdapter` and `DeepSeekHarnessAdapter` (also requires `[deepseek-harness]` and the route below):
`image_input=True, image_mime_types=["image/png"]` on the constructor or
`--image-input --image-mime-type image/png` on the corresponding CLI.
Pi and omp additionally require `cli_args=["--no-extensions"]` (or `-- --no-extensions`
on the CLI) because extensions can consume a prompt or replace image blocks.
Their accepted versions are Pi 1.10 and omp 19.4.1/19.6.1 RPC v1. The default
is text only; without a MIME list the operator confirms support for static
PNG, JPEG, GIF and WebP.

Pi and omp send the current message's text joined by newlines first, then the
ordered image blocks (`{"type": "image", "data": ..., "mimeType": ...}`) as one
RPC prompt. Image-only requests send an empty message. Before each image turn
they check `get_state.data.model.input` includes `"image"` and reject slash
commands; Pi also requires a `started` prompt disposition and a user message
with the expected image count. Pi/omp frames are capped at 64 MiB and Pi's
image reader uses a 128 MiB line limit. Image-enabled processes do not retain
stderr and do not retry accepted turns.

**Claude Code image input**:
`ClaudeCodeAdapter(..., image_input=True, image_mime_types=["image/png"])`
or `a2a-adapter claude --image-input --image-mime-type image/png`.
Repeat the MIME flag for a subset; without a list the operator confirms
support for static PNG, JPEG, GIF and WebP. Enable only on a vision route
with stream-json input. Do not supply `--input-format` or
`--replay-user-messages` after `--` when enabled. The default is text only.

Send `Part(raw=image_bytes, media_type="image/png")` in `message.parts`;
for a direct `invoke` or `stream` pass `context=ctx` with the full message.
With images, the parts are authoritative: text blocks keep their positions
and image-only messages need no placeholder. Unsupported attachments and URLs
fail before a turn; while disabled, a message with any file is refused
(JSON-RPC `-32005`) and no task is made. Limits: 10 images, 3 MiB
each and 16 MiB combined in raw bytes, 8,000 pixels per side, 16 million
pixels per image. A provider may reject smaller requests. Configure proxy
limits separately. Do not assume native session or A2A task history is ephemeral.

**Claude Code PDF input**: `ClaudeCodeAdapter(working_dir=".", file_input=True)`
or `a2a-adapter claude --file-input`. Send inline
`Part(raw=..., media_type="application/pdf")`, with or without text; for direct
calls pass `context=ctx`. It needs Claude Code 2.1.284 or later, not the
`images` extra. With `image_input` also on, text, images and PDFs keep their
order. Limits: 10 files, 10 MiB per PDF, 16 MiB in total, images included. URLs,
other types and truncated files fail the message before a turn. If Claude
refuses an image or a PDF (for example one with a password), the task fails with
"Claude Code could not process an attached file." and the conversation can go
on. Enable it only for trusted clients, since a file can hold instructions the
agent follows.

**Claude Code text files**: the same option accepts text files next to a nonblank
text prompt. Types, storage and limits are those of Antigravity above. Not with
`--worktree` or `--remote`, unless `file_mime_types=["application/pdf"]` leaves
only PDFs on.

Pi runs one process and one session per A2A `contextId` (stored under `.../pi/<hash>/sessions`): a new context, or none, starts a new session, and a known one continues its session, also after a server restart. At most 8 turns run at once and more wait; at most 4 idle processes stay open, for up to 10 minutes. With `session_id` the server has that one session and serves one conversation: tasks from any other context fail (the client is told that the agent is already in use by another conversation). `enforce_single_context=False` lets every context share one session (`a2a-pi-agent`). After an upgrade from 0.4 or earlier, `session_id="a2a-pi-agent"` continues the old session.

omp (oh-my-pi) works the same way: one `omp --mode rpc` process and one session per `contextId`, each in its own folder under `.../omp/<hash>/sessions`. It has no `session_id`; `enforce_single_context=False` lets every context share the newest session directly in that folder, where versions up to 0.4 kept theirs. omp runs tools without asking unless `approval_mode` is set, and then denies the tools that need approval (the client is not asked). Messages starting with `/` run as omp slash commands for any client, including plugin installs and model switches; commands that need omp's terminal, such as `/new` and `/resume`, reach the model as normal text. omp's `providers.cacheWarming` (default `idle`) sends small paid requests between turns, from each open process; disable it in omp's settings or with `cli_args=["--config", overlay]`. Work omp runs after its reply belongs to the task until omp settles, and the task fails if the last such run fails. A turn with no text fails (a local slash command may print nothing). When a turn fails the client gets a generic error (a fixed message at omp's cost cap) and omp's message goes to the server log. `cli_args` must not contain `--`. A cancel sends one `abort`, waits until omp has settled (at most `cancel_grace_timeout`; not at all if the abort cannot be written or a second cancel arrives), then kills omp (SIGKILL) with every job it still runs, also one that an earlier turn left; the next message starts omp again on the newest session. A turn timeout does the same, with at most 2 seconds for the abort; shutdown kills omp without an abort. After a cancel, timeout or crash, Pi and omp get a fixed note before the next message (not before a slash command) that the previous request was stopped and is withdrawn, so they do not answer it again. After a turn that failed while the agent went on running, the note says that the request failed; "try again" still works. omp takes some requests out of the conversation instead, and the note says so: one that failed before omp wrote text or ran a command (for example, its model could not be reached), right after the failure; and one for which it had finished no message and run no command, when it opens the session again. To have such a request done after all, send it again.

**DeepSeekHarnessAdapter** wraps `deepseek-harness-sdk` (install `a2a-adapter[deepseek-harness]`, set `DEEPSEEK_API_KEY`):

```python
adapter = DeepSeekHarnessAdapter(
    working_dir="/path/to/project",  # Required
    model=None,               # SDK default: deepseek-v4-flash
    image_input=False,        # Requires deepseek-official / deepseek-flash
    image_mime_types=None,    # Optional subset when enabled
    file_input=False,         # Inline text files, saved in working_dir for the turn
    file_mime_types=None,     # Optional subset when enabled
    file_output=False,        # Return files from a per-turn outbox; trusted clients only
    provider=None,            # SDK default: deepseek-official
    reasoning_effort=None,
    max_tokens=None,
    profile="sdk",            # workspace-write; "sdk-minimal" is full access (logs a warning)
    patches=(),               # dsh config patch files
    dsh_home=None,            # Default: $DSH_HOME, else per-user state dir
    dsh_bin=None,             # Default: runtime bundled with the SDK
    base_url=None,            # Model API base URL
    api_key=None,             # Prefer the DEEPSEEK_API_KEY environment variable
    timeout=600,              # Per-turn timeout (seconds)
    startup_timeout=30,       # Runtime launch timeout (seconds)
)
serve_agent(adapter, host="127.0.0.1", port=9013)
```

- One `dsh` runtime is launched on the first request and reused; each A2A `contextId` maps to a durable dsh session, so conversations resume after a restart.
- Install `[deepseek-harness,images]` and explicitly set `provider="deepseek-official"`, `model="deepseek-flash"`, `image_input=True` for the stock `sdk` or `sdk-minimal` profile without patches. The SDK default model is **not** this image route. Check local profile overrides and attachment store availability. dsh persists attachments under `DSH_HOME/attachments/v1`.
- Inline images use the shared static PNG/JPEG/WebP/GIF limits above. Send ordered text and raw parts or just images. The image deadline includes queueing and decoding. Incomplete image responses fail even after streamed text.
- Turns run one at a time across all conversations. Cancel and timeout close the runtime (the SDK has no interrupt call); the next turn relaunches it and resumes the session.
- Streams each assistant message as the runtime finishes it (the runtime reports whole messages, not tokens).
- `a2a-adapter dsh --file-output` enables the same outbox and limits as Codex. The profile must permit writes. `stream()` sends files only after a completed turn; `invoke()` returns a string with `.files`. The timeout includes queueing and collection. Independent of file and image input.
- The `sdk` profile confines shell commands and file writes to `working_dir` and temp directories; reads and network access (including loopback and private hosts) are not confined, and `DSH_PERMISSION_MODE`, `patches` or another profile can change this.

**DeepSeekHarnessHeadlessAdapter** runs `dsh --profile headless` once per request with the task on stdin. It keeps no session state (`contextId` carries no history) and does not stream; prefer `DeepSeekHarnessAdapter`. Library only, no CLI subcommand. Options: `dsh_path` (default: the bundled runtime, else `dsh` on `PATH`), `cli_args`, `env_vars`, `dsh_home`, `timeout`, `image_input`, `image_mime_types`, `file_input`, `file_mime_types`, `file_output`.

- `file_input=True` accepts the text files of the SDK adapter with the same limits, next to nonblank text; no PDFs. `image_input=True` accepts static PNG, JPEG, WebP and GIF, also next to nonblank text; it needs `[images]` and a model that takes images, such as the default `deepseek-flash`, which the adapter cannot check. `file_output=True` returns files from the same per-turn outbox. All are off by default, for trusted clients only, and need a writable `working_dir`. They follow the source of dsh 0.2.1rc2 and are tested with a fake CLI, not with the real agent.
- The timeout includes checking and collecting files. If dsh fails on a message with files, the error only says "DeepSeek Harness could not process the attached files."; a message without files shows dsh's own error in the server log.
- Do not combine them with `--session-id` or `--json` in `cli_args`. A command that runs over 60 seconds can leave a half-written file in the reply.

See `claude_code_agent.py`, `codex_agent.py`, `pi_agent.py`, `hermes_agent.py` and `deepseek_harness_agent.py` in <https://github.com/hybroai/a2a-adapter/tree/main/examples> for complete setups.

### OllamaAdapter -- Local Ollama LLM (streaming)

```python
from a2a_adapter import OllamaAdapter, OllamaClient, serve_agent

client = OllamaClient(
    model="llama3.2",             # Ollama model name (default: "llama3.2")
    base_url="http://localhost:11434",  # Ollama server URL
    system_prompt=None,           # Optional system prompt
    temperature=None,             # Sampling temperature
    timeout=120,                  # HTTP timeout (seconds)
    keep_alive=None,              # Model keep-alive duration (e.g. "5m")
)
adapter = OllamaAdapter(
    client=client,                # Optional: OllamaClient instance
    name="Local LLM",
    description="Ollama-powered agent",
)
serve_agent(adapter, port=10010)  # Streaming always supported
```

Convenience shorthand (creates `OllamaClient` internally from the same keyword arguments):

```python
adapter = OllamaAdapter(model="llama3.2", name="Local LLM")
serve_agent(adapter, port=10010)
```

### CallableAdapter -- Any async/sync function

```python
from a2a_adapter import CallableAdapter, serve_agent

async def my_agent(inputs: dict) -> str:
    return f"Echo: {inputs.get('message', '')}"

adapter = CallableAdapter(
    func=my_agent,            # Required: callable(dict) -> str
    streaming=False,          # Set True if func is an async generator
    timeout=None,             # Optional seconds
    sync_in_thread=True,      # Run a sync func in a worker thread
    name="Echo Agent",
    description="Echoes input",
)
serve_agent(adapter, port=9005)
```

`func` receives `{"message": user_input, "context_id": context_id}`. For streaming, `func` should be an async generator yielding str chunks.

## CLI

```bash
a2a-adapter <claude|codex|antigravity|pi|omp|openclaw|dsh> [server options] [-- native agent options]
```

Run it from the project directory the agent should work in. Options before `--` configure the A2A server; options after `--` go to the agent CLI (`dsh` accepts none). The adapter owns protocol and session flags such as Pi's and omp's `--mode rpc` and Codex's `--json`.

| Server option | Default | Purpose |
|---|---|---|
| `--cwd` | current directory | Directory the agent works in (OpenClaw works in its own workspace; with `--file-input` or `--image-input`, set `--cwd` to it) |
| `--host` / `--port` | `127.0.0.1` / `9000` | Bind address; `--host 0.0.0.0` with `--auth-token` accepts remote connections |
| `--auth-token` | none, or `$A2A_AUTH_TOKEN` | Require `Authorization: Bearer <token>` on every request except the Agent Card |
| `--expose-error-details` | off | Send exception text to clients, for local debugging only |
| `--name` | `<Agent> (<folder>)` | Agent Card display name |
| `--description` | `<Agent> agent working in <folder>` | Agent Card description |
| `--skill` | one skill from the card name and description | Agent Card skill as JSON (`id`, `name`, `description`, at least one `tags` entry, optional `examples`); repeatable |
| `--timeout` | `600` | Per-request timeout in seconds |
| `--executable` | `claude`, `codex`, `agy`, `pi`, `omp`, `openclaw`; for `dsh`, the bundled runtime | Path to the agent executable |
| `--log-level` | `warning` | Level of Uvicorn's own log lines in the activity log |
| `-q` / `--quiet` | off | Show only the startup card and errors |
| `-v` / `--verbose` | off | Show full prompt and reply text under each activity row |
| `--debug` | off | Also show raw A2A request, response and stream payloads |

`-q`, `-v` and `--debug` are mutually exclusive. Once the server is listening, the CLI prints a startup card: the agent's name, its Agent Card, JSON-RPC and REST URLs, its capabilities and the backend command. After that it prints an activity log, with one row per A2A operation (`message/send`, `tasks/get`, ...) and per task state change, plus one-line previews of each prompt and reply. Output that isn't a terminal, or runs with `NO_COLOR` set, gets the same information as plain lines.

Agent-specific options:
- **`openclaw`:** `--local` (run without OpenClaw's Gateway, one message at a time), `--agent-id`, `--session-id`, `--thinking` (default `low`), `--media-output` (return attached media as A2A URL parts).
- **`antigravity`, `claude`:** `--file-input` (accept inline PDFs and text files), `--file-mime-type` (restrict it to a type; repeatable).
- **`antigravity`, `openclaw`:** `--image-input` (accept inline images), `--image-mime-type` (restrict it to a type; repeatable).
- **`codex`, `dsh`, `omp`, `openclaw`, `pi`:** `--file-input` (accept inline text files), `--file-mime-type` (restrict it to a type; repeatable).
- **`antigravity`, `claude`, `codex`, `dsh`, `omp`, `pi`:** `--file-output` (return files from a private folder; requires write access).
- **`pi`:** `--session-id` (one fixed session for one conversation; default: a session per conversation), `--session-dir`; `A2A_PI_COMMAND` selects a Pi source command.
- **`omp`:** `--model`, `--approval-mode` (`always-ask`, `always-ask-cached`, `write`, `yolo`), `--session-dir`; `A2A_OMP_COMMAND` selects an omp source command. Session, mode, approval and provider flags after `--` are rejected (give `--model` as `provider/id`), as are a leading omp subcommand such as `acp` and a second `--`.
- **`dsh`:** `--model`, `--provider`, `--profile`, `--dsh-home`, `--reasoning-effort`, `--max-tokens`, `--startup-timeout`. For images use `--provider deepseek-official --model deepseek-flash --image-input` and optionally repeat `--image-mime-type`.

`a2a-adapter <agent> -help` prints agent-specific usage.

## Server Functions

### `serve_agent()` -- development server

```python
serve_agent(
    adapter: BaseA2AAdapter,
    agent_card: AgentCard | None = None,   # Override auto-generated card
    host: str = "127.0.0.1",               # This machine only; "0.0.0.0" for remote clients
    port: int = 9000,
    log_level: str = "info",
    *,
    display: TerminalDisplay | None = None,  # CLI startup card + activity log
    auth_token: str | None = None,         # Bearer token for every route but the card
    push_notifications: bool | None = None,  # Default off
    allow_private_push_urls: bool = False, # Allow localhost/private push receivers
    expose_error_details: bool = False,    # Send exception text to clients (local debugging)
    task_store: TaskStore | None = None,   # Default: in memory, up to 1000 finished tasks
    **kwargs,                              # Passed to uvicorn.Config
)
```

### `to_a2a()` -- production ASGI app

```python
app = to_a2a(
    adapter: BaseA2AAdapter,
    agent_card: AgentCard | None = None,
    task_store: TaskStore | None = None,   # Default: in memory, up to 1000 finished tasks
    auth_token: str | None = None,         # Bearer token for every route but the card
    push_notifications: bool | None = None,  # Default off; a given card decides
    allow_private_push_urls: bool = False, # Allow localhost/private push receivers
    expose_error_details: bool = False,    # Send exception text to clients (local debugging)
    **card_overrides,                      # name=, description=, url=, version=, streaming=,
                                           # provider=, documentation_url=, icon_url=,
                                           # signatures=, bearer_auth= (declare the bearer scheme)
)
# Deploy with any ASGI server:
# gunicorn app:app -k uvicorn.workers.UvicornWorker
# hypercorn app:app
# daphne app:app
```

`streaming=False` does not disable auto-detection; override `supports_streaming()` to turn streaming off.

The default task store keeps up to 1000 finished tasks with up to 256 MiB of inline files. The newest finished task always stays. `tasks/get` for an evicted task returns task not found. To keep everything, pass `task_store=InMemoryTaskStore()` or a database store to `to_a2a` or `serve_agent`; the CLI has no such option.

The app serves JSON-RPC at `/` (A2A 1.0 methods plus the v0.3 names for older clients; with an `A2A-Version: 1.x` header a v0.3 name is unknown, `-32601`; a 1.0 request without an `id` runs but gets HTTP 204 and no body), REST routes, and the AgentCard at `/.well-known/agent-card.json` (also the legacy `/.well-known/agent.json`). On the generated AgentCard, `streaming` is auto-detected and `push_notifications` is off unless you pass `push_notifications=True`. With push off, a message that carries a push config is refused (JSON-RPC `-32003`, HTTP 400 on REST). With push on, URLs on localhost and private or non-public addresses are rejected unless `allow_private_push_urls=True` (JSON-RPC `-32602`, HTTP 400 on REST).

A message whose `taskId` names a task that is still running is refused with JSON-RPC `-32004` (HTTP 400 on REST). Wait for the task to end, or send only the `contextId` to start a new task in the same conversation. A reply to an `input-required` task runs; of two replies at once, one is refused.

A task's `history` holds the user's message, the agent's progress messages, and after a question also the question and the reply; the last answer is only in `status.message`. Files of the first message are kept without content or link. `historyLength: N` returns the newest N, `0` none (for a v0.3 client `0` means no limit). Everyone who can read the task can read its history.

### `build_agent_card()` -- generate AgentCard

```python
card = build_agent_card(
    adapter: BaseA2AAdapter,
    **overrides,     # name=, description=, url=, version=, streaming=,
                     # provider=, documentation_url=, icon_url=,
                     # signatures= (list of RFC 7515 JWS dicts / AgentCardSignature),
                     # bearer_auth= (declare the bearer scheme),
                     # push_notifications= (default False)
)
```

Default url is `http://localhost:9000/`. Override with `url="http://prod:8080/"`.

## BaseA2AAdapter Method Reference

| Method | Required | Signature | Description |
|---|---|---|---|
| `invoke` | **Yes** | `async (str, str\|None, **kwargs) -> str \| list[Part]` | Execute agent, return text or multimodal |
| `stream` | No | `async (str, str\|None, **kwargs) -> AsyncIterator[str \| Part]` | Yield text/multimodal chunks |
| `cancel` | No | `async (str\|None, **kwargs) -> None` | Cancel current execution |
| `close` | No | `async () -> None` | Release resources |
| `get_metadata` | No | `() -> AdapterMetadata` | Metadata for AgentCard |
| `supports_streaming` | No | `() -> bool` | Auto-detects from stream() override |

All methods receiving `**kwargs` get `context=RequestContext` from the bridge layer. The bridge calls `cancel(context=ctx)` without `context_id`, so identify the task to stop with `kwargs["context"].task_id` (or `.context_id`).

`cancel()` runs while `invoke()`/`stream()` is still going; when it returns, the run is interrupted with `CancelledError`. A `cancel()` that waits for its run to end must stop the run first, and one that stops the run itself should wait for its cleanup before it returns. It is not called for a task that an earlier server process left unfinished.

**Behavioral notes:**
- `invoke()` is the ONLY required method; all others are optional
- `stream()` is auto-detected: if overridden, `supports_streaming()` returns `True`
- When the adapter supports streaming, the bridge uses `stream()` for every request, including non-streaming `SendMessage`; the reply then holds all streamed text (for Claude Code, DeepSeek Harness, Pi and omp only the agent's last message, see below)
- Exceptions in `invoke()`/`stream()` are caught and converted to failed tasks automatically
- Raise `CancelledByAdapterError` from `invoke()`/`stream()` when `cancel()` stopped the task: the bridge treats it as already canceled, not failed, and sends nothing more
- `context_id` enables multi-turn conversations (same ID = same conversation)
- Adapter supports `async with` for resource management (`close()` called on exit)

## Custom Adapter Example

Full example showing all optional methods working together:

```python
from a2a_adapter import BaseA2AAdapter, AdapterMetadata, serve_agent

class MyAdapter(BaseA2AAdapter):
    # REQUIRED: the only method you must implement
    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs) -> str:
        # kwargs['context'] provides the full A2A RequestContext (see below)
        result = await call_my_framework(user_input)
        return str(result)

    # OPTIONAL: streaming support
    async def stream(self, user_input: str, context_id: str | None = None, **kwargs):
        async for chunk in my_framework_stream(user_input):
            yield str(chunk)

    # OPTIONAL: cancellation support (the bridge passes only context=ctx)
    async def cancel(self, context_id: str | None = None, **kwargs) -> None:
        context = kwargs.get("context")
        process = self._processes.get(context.task_id) if context else None
        if process:
            process.kill()

    # OPTIONAL: resource cleanup
    async def close(self) -> None:
        await self._client.aclose()

    # OPTIONAL: metadata for auto AgentCard generation
    def get_metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name="My Agent",
            description="Does something useful",
            version="1.0.0",
            skills=[{"id": "main", "name": "Main Skill", "description": "..."}],
            streaming=True,  # Set True if stream() is implemented
        )

serve_agent(MyAdapter(), port=9000)
```

## AdapterMetadata

```python
AdapterMetadata(
    name="",                          # Agent name (defaults to class name in card)
    description="",                   # What the agent does
    version="1.0.0",                  # Semantic version
    skills=[],                        # List of skill dicts (see below)
    input_modes=["text"],             # Supported input MIME types
    output_modes=["text"],            # Supported output MIME types
    streaming=False,                  # Whether adapter supports streaming
    provider=None,                    # Dict with "organization" and "url" keys
    documentation_url=None,           # URL to agent documentation
    icon_url=None,                    # URL to agent icon
    extensions=[],                    # A2A extension dicts (see below)
    signatures=[],                    # Detached JWS signature dicts (see below)
)
```

**Extension dict format** (published under `capabilities.extensions` on the card):
```python
{
    "uri": "https://example.com/ext/limits/v1",  # required; names the extension and its version
    "description": "Motion limits",              # optional
    "required": False,                           # optional, default False
    "params": {"max_step_m": 0.01},              # optional JSON object defined by the extension
}
```

**Signature dict format** (published under `signatures` on the card):
```python
{
    "protected": "eyJhbGciOiJFZERTQSIsImtpZCI6ImtleS0xIn0",  # required base64url JWS header
    "signature": "base64url-detached-jws-signature",         # required base64url JWS signature
    "header": {"cty": "application/json"},                   # optional unprotected JWS header
}
```

**Skill dict format:**
```python
{
    "id": "skill-0",            # Unique skill ID
    "name": "Main Skill",       # Human-readable name
    "description": "...",       # What this skill does
    "tags": ["tag1", "tag2"],   # Required by A2A: at least one tag
    "examples": ["..."],        # Optional example queries
    "input_modes": ["text"],    # Optional per-skill input modes
    "output_modes": ["text"],   # Optional per-skill output modes
}
```

## Multimodal Responses

Adapters can return multimodal content using the A2A SDK 1.x `Part` type (`text`, `url`, `raw`, `data`, plus `filename` and `media_type`):

```python
from a2a.types import Part

class MultimodalAdapter(BaseA2AAdapter):
    # Return list[Part] instead of str for multimodal output
    async def invoke(self, user_input, context_id=None, **kwargs) -> list[Part]:
        return [
            Part(text="Here's your report"),
            Part(
                url="http://example.com/report.pdf",
                filename="report.pdf",
                media_type="application/pdf",
            ),
        ]

    # stream() can also yield Part objects alongside str chunks
    async def stream(self, user_input, context_id=None, **kwargs):
        yield "Generating chart..."
        yield Part(url="http://example.com/chart.png", filename="chart.png", media_type="image/png")
```

**File input:** `user_input` is only the text. An adapter written directly on `BaseA2AAdapter` can read client files from `kwargs["context"].message.parts`; for the built-in adapters that read only text, or whose image or file input is off, the server refuses such messages with JSON-RPC `-32005` (HTTP 400 on REST) and makes no task. A subclass of one of these that reads the files itself sets the class attribute `_rejects_attachments = False`.

**Return types:**
- `invoke()` -> `str` (text only) or `list[Part]` (multimodal)
- `stream()` yields `str` (text chunks) or `Part` (multimodal chunks)

When the client sends `acceptedOutputModes`, the executor drops `url`, `raw` and `data` parts whose media type is not in the list; text always passes. Entries match exactly, as `type/*` or as `*/*`; a bare `text` means `text/*` (so a raw `text/html` or `text/csv` file part passes `["text"]`); MIME parameters such as `q=0` are ignored, and a comma-joined entry matches nothing. Set `media_type` on non-text parts: an untyped one is sent only for `*/*` (an untyped data part counts as `application/json`). If nothing is left, the task fails with a `UserFacingError`; streamed chunks are filtered before they are sent, and input-required messages fall back to `[Input required]`. An adapter can read `kwargs["context"].configuration.accepted_output_modes` to avoid producing parts that would be dropped.

## Config-Driven Loading

```python
from a2a_adapter import load_adapter, serve_agent

adapter = load_adapter({
    "adapter": "n8n",
    "webhook_url": "http://localhost:5678/webhook/agent",
    "timeout": 60,
})
serve_agent(adapter)
```

Valid adapter values: `"n8n"`, `"langchain"`, `"langgraph"`, `"crewai"`, `"openclaw"`, `"ollama"`, `"callable"`, `"claude-code"`, `"codex"`, `"antigravity"`, `"hermes"`, `"pi"`, `"omp"`, `"deepseek-harness"`, `"deepseek-harness-headless"`, or any registered name. The other keys are passed to the adapter's constructor.

## Third-Party Adapter Registration

```python
from a2a_adapter import register_adapter, BaseA2AAdapter, load_adapter

@register_adapter("my_framework")
class MyFrameworkAdapter(BaseA2AAdapter):
    async def invoke(self, user_input, context_id=None, **kwargs):
        return "result"

# Now loadable via config:
adapter = load_adapter({"adapter": "my_framework"})
```

Registered adapters take priority over built-ins with the same name.

## Input Handling Pipeline

The n8n, LangChain, LangGraph, and CrewAI adapters support a configurable
input pipeline:

1. **`input_mapper`** (highest priority): custom function that transforms raw input
2. **JSON parse**: auto-parse input that looks like a JSON object
3. **Input key fallback**: wrap text under the adapter's configured input key

CLI-backed adapters, Hermes and DeepSeek Harness accept plain user text directly.

## Accessing RequestContext

The bridge layer passes `context=RequestContext` via `**kwargs`. Use it when you need more than just the text input:

```python
async def invoke(self, user_input: str, context_id: str | None = None, **kwargs) -> str:
    context = kwargs.get('context')  # A2A SDK RequestContext
    if context:
        # Access full message parts (text, files, data, etc.)
        for part in context.message.parts:
            ...
        # Access task ID
        task_id = context.task_id
    return "response"
```

## Resource Management

Adapters support `async with` for automatic cleanup:

```python
async with MyAdapter() as adapter:
    result = await adapter.invoke("hello")
# adapter.close() called automatically
```

## Adapter Capabilities Summary

| Adapter | Streaming | Cancel | Multimodal | Extra Deps |
|---|---|---|---|---|
| `N8nAdapter` | No | No | Yes | None |
| `LangChainAdapter` | Auto-detected | No | No | `langchain`, `langchain-core` |
| `LangGraphAdapter` | Auto-detected | No | No | `langgraph` |
| `CrewAIAdapter` | No | No | No | `crewai` |
| `OpenClawAdapter` | No | Yes | No | OpenClaw CLI |
| `ClaudeCodeAdapter` | Yes | Yes (kill) | No | Claude Code CLI |
| `CodexAdapter` | No | Yes (kill) | No | Codex CLI |
| `AntigravityAdapter` | Yes | Yes (kill) | No | Antigravity CLI (`agy`) |
| `PiAdapter` | Yes | Yes | No | Pi CLI |
| `OmpAdapter` | Yes | Yes | No | omp CLI |
| `HermesAdapter` | Yes | Yes (interrupt) | No | Hermes on `PYTHONPATH` |
| `DeepSeekHarnessAdapter` | Yes (per message) | Yes (closes runtime) | No | `deepseek-harness` extra |
| `DeepSeekHarnessHeadlessAdapter` | No | Yes (kill) | No | `dsh` (from the `deepseek-harness` extra) |
| `OllamaAdapter` | Always | No | No | Ollama server |
| `CallableAdapter` | Optional | No | No | None |

## Architecture (Request Flow)

```
Client -> A2A Starlette app -> DefaultRequestHandler -> AdapterAgentExecutor -> YourAdapter.invoke()/stream()
```

The `AdapterAgentExecutor` bridge handles:
- Extracting user text from `RequestContext` via `context.get_user_input()`
- Routing to `stream()` when `adapter.supports_streaming()`, else `invoke()`
- Converting text/multimodal responses to A2A events via `TaskUpdater`
- Filtering non-text parts by the client's `acceptedOutputModes` (text always passes; a response left with nothing fails)
- Returning only the agent's last message as the result (Claude Code, Codex, DeepSeek Harness, Pi, omp): earlier messages are sent as `working` status messages and stay in the task's `history`. Other adapters return all their text
- Error handling (exception -> Task with state=failed; the client gets a generic message with the task id and the exception goes to the server log, unless it is a `UserFacingError` or `expose_error_details=True`)
- Cancellation (`adapter.cancel()` -> Task with state=canceled; if `adapter.cancel()` raises, the run is interrupted: state=canceled if it stops within 10 seconds, else state=failed with a "Cancel failed" message; the cancel request returns that task)

Users never interact with the bridge layer directly.

### Non-streaming adapter (`SendMessage`, v0.3 `message/send`)

```
HTTP POST / (JSON-RPC) -> DefaultRequestHandler
  -> executor.execute(ctx, queue)
    -> enqueue Task(submitted)
    -> TaskUpdater.start_work()
    -> adapter.invoke(user_input, context_id, context=ctx)
    -> drop non-text parts outside acceptedOutputModes (fail if none is left)
    -> each message of the agent before its last -> TaskUpdater.start_work(message)
    -> TaskUpdater.add_artifact(result)
    -> TaskUpdater.complete()
  -> returns the Task
```

### Streaming adapter (`SendStreamingMessage` / v0.3 `message/stream`, and also `SendMessage`)

```
HTTP POST / (JSON-RPC) -> DefaultRequestHandler
  -> executor.execute(ctx, queue)
    -> enqueue Task(submitted)
    -> TaskUpdater.start_work()
    -> adapter.stream(user_input, context_id, context=ctx)
      -> a chunk outside acceptedOutputModes is skipped, never sent
      -> each chunk -> TaskUpdater.add_artifact(chunk, artifact_id=<one id>, append=<not first chunk>), at once
      -> the agent begins its next message -> the text so far -> TaskUpdater.start_work(message);
         the new text replaces it in the artifact (append=False, same id)
    -> one empty text piece with last_chunk=True closes the artifact
    -> TaskUpdater.complete()
  -> events SSE-streamed to the client (SendStreamingMessage) or aggregated into the Task (SendMessage)
```

### Cancellation (`CancelTask`, v0.3 `tasks/cancel`)

```
HTTP POST / (JSON-RPC) -> DefaultRequestHandler
  -> executor.cancel(ctx, queue)
    -> adapter.cancel(context=ctx)   (an execute() that ends meanwhile waits for this)
    -> TaskUpdater.cancel()
       (if adapter.cancel() raises: interrupt execute(); TaskUpdater.failed() if it does not stop)
  -> execute() is interrupted if it is still running
```

## Decision Guide

| Scenario | Use |
|---|---|
| Wrap a function | `CallableAdapter(func=fn)` |
| n8n workflow | `N8nAdapter(webhook_url=...)` |
| LangChain chain | `LangChainAdapter(runnable=chain)` |
| LangGraph workflow | `LangGraphAdapter(graph=graph)` |
| CrewAI crew | `CrewAIAdapter(crew=crew)` |
| Claude Code CLI | `ClaudeCodeAdapter(working_dir=...)` |
| Codex CLI | `CodexAdapter(working_dir=...)` |
| Antigravity CLI (agy) | `AntigravityAdapter(working_dir=...)` |
| Pi coding agent | `PiAdapter(working_dir=...)` |
| omp (oh-my-pi) coding agent | `OmpAdapter(working_dir=...)` |
| DeepSeek Harness (dsh) | `DeepSeekHarnessAdapter(working_dir=...)` |
| DeepSeek Harness, one stateless task per request | `DeepSeekHarnessHeadlessAdapter(working_dir=...)` |
| OpenClaw agent | `OpenClawAdapter(...)` |
| Hermes Agent | `HermesAdapter(...)` |
| Local Ollama model | `OllamaAdapter(model="llama3.2")` |
| Any other framework | Subclass `BaseA2AAdapter`, implement `invoke()` |
| Need streaming | Implement `stream()` or use an adapter whose Streaming column is not No above |
| Need multimodal output | Return `list[Part]` from `invoke()` |
| Production deploy | `to_a2a(adapter)` -> ASGI server |
| Config-driven | `load_adapter({"adapter": "n8n", ...})` |
