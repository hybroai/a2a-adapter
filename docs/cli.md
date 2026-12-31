# CLI

Start a classic local agent (Claude Code, Codex, Antigravity CLI, Pi, omp,
OpenClaw, or DeepSeek Harness) as an A2A server with one command.

Hermes is available as a Python SDK adapter and is not a CLI target.

## Install

Install the CLI as an isolated tool, so the `a2a-adapter` command lands
on your `PATH`:

```bash
uv tool install a2a-adapter    # or: pipx install a2a-adapter
```

Don't have uv? Install it with
`curl -LsSf https://astral.sh/uv/install.sh | sh`. uv fetches a suitable
Python 3.11+ automatically. Upgrade later with
`uv tool upgrade a2a-adapter`. Avoid a system-wide `pip install`:
macOS's built-in `pip` runs Python 3.9, which is too old, and Homebrew
and many Linux distributions block it (PEP 668).

DeepSeek Harness needs its extra. See
[adapters/deepseek-harness.md](adapters/deepseek-harness.md).

## Before you start

a2a-adapter wraps the agent you already have; it doesn't install it. For
example, install Claude Code and run `claude` once to sign in. If the
agent isn't on `PATH`, pass `--executable /path/to/agent`.

Start it from the project directory the agent should work in:

```bash
a2a-adapter claude --port 9010
a2a-adapter pi --port 9012
a2a-adapter omp --port 9015
a2a-adapter codex --port 9011
a2a-adapter antigravity --port 9014
a2a-adapter openclaw --port 9008
a2a-adapter dsh --port 9013
```

Options before `--` configure the A2A server. Options after `--` are
passed to the underlying agent CLI:

```bash
a2a-adapter claude --port 9010 -- --model <model>
a2a-adapter pi --port 9012 -- --model <model> --thinking high
a2a-adapter omp --port 9015 --model <model> -- --thinking high
a2a-adapter codex --port 9011 -- --model <model> --sandbox workspace-write
a2a-adapter antigravity --port 9014 -- --model <model> --mode accept-edits
a2a-adapter openclaw --port 9008 --agent-id main --thinking high
```

Run `a2a-adapter -help` for the supported agents, or
`a2a-adapter <agent> -help` for agent-specific usage.

## Server options

| Server option | Default | Purpose |
|---|---|---|
| `--cwd` | current directory | Directory the agent works in (OpenClaw works in [its own workspace](adapters/openclaw.md#gateway-or---local); with `--file-input` or `--image-input`, set `--cwd` to it) |
| `--host` / `--port` | `127.0.0.1` / `9000` | Bind address; use `--host 0.0.0.0` with `--auth-token` to accept remote connections |
| `--auth-token` | none, or `$A2A_AUTH_TOKEN` | Single shared bearer token required on every request except the Agent Card (not multi-user auth; see [server.md](server.md#bind-address-and-auth)); prefer the variable, since argv is visible in `ps` |
| `--push-notifications` | off | Accept push-notification configs and POST task updates to them |
| `--allow-private-push-urls` | off | With `--push-notifications`, also allow receivers on localhost and private networks |
| `--expose-error-details` | off | Send exception text to clients, for local debugging only |
| `--name` | `<Agent> (<folder>)`, e.g. `Claude Code (my-app)` | Agent Card display name |
| `--description` | `<Agent> agent working in <folder>` | Agent Card description |
| `--skill` | one skill from the card name and description | Agent Card skill as JSON (`id`, `name`, `description`, at least one entry in `tags`, optional `examples`); repeatable |
| `--timeout` | `600` | Total time per request, in seconds |
| `--executable` | `claude`, `codex`, `agy`, `pi`, `omp`, `openclaw`; for `dsh`, the runtime bundled with the SDK | Path to the agent executable |

Describe the Agent Card skill with `--skill`. Each value is JSON and
needs at least one tag:

```bash
a2a-adapter claude --cwd ./reviewer --name "Security reviewer" \
  --skill '{"id": "security-review", "name": "Security review", "description": "Reviews a diff for security issues", "tags": ["code-review"]}'
```

Auth, push, errors, cancel, and timeout are described in
[server.md](server.md).

## Protocol flags

The adapter owns protocol and session flags such as Pi's and omp's
`--mode rpc`, Codex's `--json`, and Antigravity's `-p`/`--print`,
`--output-format`, and `--conversation`. Those flags cannot be overridden
after `--`.

For omp, `--model`, `--approval-mode`, and `--session-dir` are server
options instead. An omp subcommand such as `acp`, or a second `--`, is
rejected.

## Configuring the agent

The adapter runs the agent non-interactively (for example `claude -p` or
`codex exec`), so there's no agent UI to change settings in. You
configure it the same way you would without the adapter, in two ways:

- **The agent's own config files.** The adapter runs the agent as you, in
  the `--cwd` folder, so it reads your usual setup:
  - Claude Code: `~/.claude/settings.json`, `CLAUDE.md`, and MCP servers
  - Codex: `~/.codex/config.toml` and `AGENTS.md`
  - Antigravity CLI: `~/.gemini/antigravity-cli/settings.json`
  - Pi and omp: their settings and installed extensions

  Claude Code, Codex, and Antigravity start a fresh process for each
  request, so changes apply to the next request. Pi and omp keep processes
  open between messages, so restart the server after changing their config.
  OpenClaw runs in its own Gateway; see
  [adapters/openclaw.md](adapters/openclaw.md#gateway-or---local).
- **Native CLI flags after `--`.** Use these for settings that should
  apply only to this server, such as a different model or sandbox mode.

## Session state

Claude Code, Codex, Antigravity, Pi, and omp keep their session state per
user, outside the project: under
`$XDG_STATE_HOME/a2a-adapter/<agent>/<hash of --cwd>/`, or
`~/.local/state/a2a-adapter/...` when `XDG_STATE_HOME` is unset. Each
working directory gets its own store.

With Claude Code, Codex, Antigravity, Pi, and omp, each A2A conversation
(`contextId`) resumes the same agent session after the server restarts.
A request without a `contextId` starts a new session; to continue it, send
the `contextId` from the reply. All callers of one server instance share the
same `contextId` namespace (see
[server.md](server.md#single-tenant-trust-boundary)).

Pi and omp also keep a process per conversation open for a while; see
[adapters/pi.md](adapters/pi.md#sessions) and
[adapters/omp.md](adapters/omp.md#sessions). `a2a-adapter pi --session-id <id>`
serves one conversation on one fixed session instead.

DeepSeek Harness session storage is described on
[adapters/deepseek-harness.md](adapters/deepseek-harness.md). OpenClaw
sessions are described on [adapters/openclaw.md](adapters/openclaw.md).

Versions up to 0.2.15 kept this state in `<cwd>/.a2a-adapter/`, which is
no longer read. To keep existing Codex or Pi sessions, move the contents
of `<cwd>/.a2a-adapter/<agent>/` into the new directory, which this
prints (run it in the agent's working directory; agent is `codex` or
`pi`):

```bash
python -c "from a2a_adapter.base_adapter import default_state_dir; print(default_state_dir('codex', '.'))"
```

For Pi, also start the server with `--session-id a2a-pi-agent`, the name of
the old session. If you don't need the sessions, delete the old folder. Old
Claude Code entries were never reused and can just be deleted.

## Adapter guides

- [Claude Code](adapters/claude-code.md)
- [Codex](adapters/codex.md)
- [Antigravity CLI](adapters/antigravity.md)
- [Pi](adapters/pi.md)
- [omp](adapters/omp.md)
- [OpenClaw](adapters/openclaw.md)
- [DeepSeek Harness](adapters/deepseek-harness.md)
