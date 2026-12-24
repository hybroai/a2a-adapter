---
name: verify-live
description: Manual release check. Runs core A2A flows against one real installed CLI (claude, codex, antigravity, pi, omp, openclaw or dsh) and records versions and compatibility findings.
argument-hint: <adapter> [port]
disable-model-invocation: true
---

# verify-live

Runs this checkout's `a2a-adapter <adapter>` against the **real** agent CLI
installed on this machine and checks the core A2A flows end to end.

**This uses the owner's real agent account and can spend tokens.** It runs
only when a person invokes it (`/verify-live <adapter>`), never on a model's
own initiative, never in CI, and never as part of the default `verify` skill.
The driver refuses to run with `CI=true`, `1` or `yes`. A full run sends
about seven small turns (two cut off on purpose). Error probes may also
reach a provider if the CLI accepts an unknown option or falls back to a
default model. This is not a sandbox: use a trusted account and host.

## Run

```bash
uv run python .claude/skills/verify-live/verify_live.py <adapter> [port]
```

- `<adapter>`: `claude`, `codex`, `antigravity` (binary `agy`), `pi`, `omp`, `openclaw` or `dsh`.
- `--executable PATH`: test a specific installation instead of the one on `PATH`.
- `[port]`: a fixed localhost port for every server the run starts (default: a free one).
- `--model M`: request a model, except on OpenClaw. Put it **before** `--` so
  `error-model` can replace it. Omit to use the CLI default.
- `--only send,stream,...`: run a subset of `card, send, stream, cancel, timeout, error, session`.
- `-- <native args>`: passed to the agent after `--` on every server.
- `dsh` needs its SDK: `uv run --extra deepseek-harness python .claude/skills/verify-live/verify_live.py dsh`.

Only `a2a-adapter` subcommands can be checked. Hermes, Ollama and DeepSeek
Harness Headless, for example, are library integrations.

What the driver does: checks the CLI is on `PATH` and records its
`--version`; makes a throwaway workspace (a fresh `git init`) under the system
temp dir; refuses a `[port]` that something already listens on; starts
`python -m a2a_adapter.cli <adapter>` on `127.0.0.1` with a unique card name
(startup and the `card` check confirm it is the server that answers) and with
`A2A_AUTH_TOKEN`, `A2A_CLAUDE_SKIP_PERMISSIONS`, `A2A_CODEX_BYPASS_APPROVALS`,
`A2A_ANTIGRAVITY_SKIP_PERMISSIONS` and `DSH_PERMISSION_MODE` removed from
its environment; runs the checks; stops every server with
SIGTERM, then SIGINT (the server's Ctrl+C path, which kills its CLIs: SIGTERM
waits for in-flight requests with no limit), then SIGKILL, 10 s apart, also on
Ctrl+C; kills any process a check left
behind; and deletes the workspace and the adapter's session store, keeping
only the server logs and release report (`--keep` keeps everything).
`XDG_STATE_HOME` points inside the run. The agents can still read their own
settings and credentials, and may retain native conversation history outside
the workspace. The driver never deletes that history.

## Checks

| Check | Expected | How |
|---|---|---|
| `card` | Agent Card served; `capabilities.streaming` matches the adapter | `GET /.well-known/agent-card.json` |
| `send` | `TASK_STATE_COMPLETED` with a real reply (`[Empty response]` fails) | `SendMessage` "Reply with the single word ok." |
| `stream` | artifact chunks with 1..5 exactly once, in order; exactly one terminal status, last, `COMPLETED` | `SendStreamingMessage` "Count from 1 to 5…" |
| `session` | a second message in the same context recalls a code word | two `SendMessage`s, one context |
| `cancel` | `TASK_STATE_CANCELED`, and no process from the run alive afterwards | agent runs `./job.sh` (`sleep <unique>`); `CancelTask` once the `sleep` is seen |
| `session-restart` | the context still recalls the code word after a server restart | stop, start again, ask |
| `timeout` | `TASK_STATE_FAILED` "timed out" near the limit; nothing left alive | server `--timeout 30`, agent runs `./job.sh` (`sleep <unique>`) |
| `error-flag` | `TASK_STATE_FAILED` with a message within 45 s, not a timeout | native `--verify-live-no-such-flag`, server `--timeout 60` |
| `error-model` | `TASK_STATE_FAILED` with a message within 45 s, not a timeout | `--model verify-live-no-such-model`, server `--timeout 60` |
| `shutdown` | stopping each server stops every process it started | process tree before and after |

The driver writes `job.sh`, which only becomes a `sleep` of a unique duration,
into the workspace. The agent is not asked for a bare `sleep`: omp 19.8.3 runs
that inside its own process, and claude 2.1.336 can refuse it. OpenClaw gets
the script's full path, because its shell may not start in `--cwd`.

The leftover check looks for the actual `sleep` executable and unique
duration across all process groups, including detached and reparented tools.
A process that only names the command in an argument does not count. For
one-shot CLIs (claude, codex, antigravity, openclaw) it also requires that no
new child of the server survives the cancel or timeout.

### Per adapter

| Adapter | Differences and skips (from the adapter code) |
|---|---|
| `claude` | streams; driver adds `--allowedTools=Bash(./job.sh:*)` so `claude -p` may run that script (nothing else is allowed) |
| `codex` | `streaming=false`: `stream` passes when the server rejects it with `-32004`; `cancel` uses `SendMessage` with `returnImmediately` |
| `antigravity` | streams; uses `agy` with native `--model`; a separate conversation per context. Headless auto mode can run shell commands and edit files without asking. Restrictive modes may prevent the sleep probe. |
| `pi` | streams; a single context per server, with `--session-id` and a private `--session-dir`. A cancel stops the RPC process and the next message starts it again; only the `sleep` marker is checked, not the process. |
| `omp` | streams; persistent RPC and a single context like Pi, stopped by a cancel and checked in the same way, but only `--session-dir`. `--model provider/id` is a server option. Tools run without prompting by default. To avoid paid background requests, disable `providers.cacheWarming` in omp settings or pass `-- --config /absolute/path/to/overlay.yml` with that setting disabled. |
| `openclaw` | `streaming=false` as for codex; `error-model` skipped (no confirmed model flag); driver passes `--session-id`, because the default is random per server and a restart would start a new session |
| `dsh` | streams; native args are rejected, so `error-flag` is skipped and `--model` is a server option. A fresh `DSH_HOME` replaces any inherited one; use `DEEPSEEK_API_KEY` rather than relying on config in that home. The runtime is persistent, so only the marker is checked. |

Pi and omp reuse the main session directory for the restart check only.
Timeout and error probes get their own directories so a remembered model or
a canceled tool cannot change the next probe.

## Before a release

1. On the release candidate, ask the owner which installed CLIs to test and
   obtain explicit permission to spend tokens. Run **one named target per
   invocation**. `--only card` can diagnose startup but does not test a turn.
2. For each authorized target, run all checks without `--only`. Save the
   printed `logs/report.json` with the candidate revision. It records UTC
   time, CLI, Python, adapter and SDK versions, requested model, check results,
   gaps and exit status. Treat untested targets as unverified.
3. Look for `release: PASS`, not just exit 0. A supported check failing is
   `FAIL`. A subset, unknown version, interruption, setup failure during
   checks or timeout before the tool appeared can leave the run `INCOMPLETE`.
   Follow `gaps`, resolve the issue and rerun. An unsupported check is a
   documented `SKIP`, not a compatibility failure. If preflight stops before
   a run starts, there is no report.
4. Review evidence before sharing: redaction is best effort. Keep raw server
   logs private; they can contain provider data, arguments and paths.

## Reading the report

One line per check, then a findings table:

```
PASS  card             name='Claude Code (workspace)' streaming=True
FAIL  cancel           1 left alive (killed by the driver)
SKIP  error-model      no confirmed model flag for openclaw; not guessed

| flow | expected | observed | evidence |
| cancel | no process from the run alive after cancel | 1 left alive | pid 26412 pgid 26412: sleep 689.5550 |
```

- **PASS**: the real agent did what the adapter expects.
- **FAIL**: a difference. `evidence` holds the A2A reply or the server log row
  (redacted, truncated); a leftover lists its pid, pgid and command. Full
  server logs are at the `logs` path printed on top.
- **SKIP**: the adapter does not support the flow, or it was not selected.
- A `cancel` FAIL saying the command was never seen means the agent did not
  run `./job.sh` (refused, or lacks shell permission); the cancel itself was
  still checked. A `timeout` PASS noting the sleep had not started means the limit
  hit before the tool call; rerun with a larger `--short-timeout` to cover the
  process kill.
- Model wording (for example not answering exactly "ok") is noted, not failed.
- The error checks see the generic A2A message by design (exception text stays
  off the wire); the line shows what the CLI said, from the server log.
- Exit status: 0 no failures, 1 failures, 2 could not run (CLI missing, port
  busy, server did not start, `ps` unusable), 130 interrupted.

## Ratchet rule

Every difference a live run finds becomes a new offline mode or fixture in
`tests/e2e/` (for example `tests/e2e/fake_agent.py`) or a unit test, **written
before the fix** and seen failing, so the stubbed check catches it next time
without a real agent. Then fix the adapter. A live finding is not done until
that stubbed check exists. Record the CLI version from the report next to the
new fixture or test, as the adapters do for patterns found in a given release.
