---
name: verify
description: Run offline end-to-end checks before committing changes to the A2A server, executor, subprocess runtime, CLI or HTTP integrations. Exercises real loopback servers against local fakes, never a real agent.
---

# verify

From the repo root on POSIX, run the same checks as the CI `E2E` job:

```bash
uv run python -m tests.e2e.runtime
```

The skill entry point `uv run python .claude/skills/verify/verify.py` runs the
same suite. Only core dependencies are required. No installed agent, model,
provider credentials or external network is needed.

For diagnosis, `-k <substring>` selects scenarios by name. Run the full
command before committing runtime changes.

| Scenario | External boundary |
|---|---|
| `claude`, `codex` | One-shot and streaming CLI subprocesses, sessions and retries |
| `omp`, `pi` | Persistent RPC processes across turns |
| `antigravity`, `openclaw`, `dsh-headless` | Agent-specific CLI protocols |
| `dsh` | DeepSeek Harness SDK double (`-k dsh` also selects headless) |
| `n8n`, `ollama` | Local webhook and chat HTTP servers |
| `timeout`, `auth`, `input-required` | Shared deadlines, bearer auth and task resumption |

For in-process adapters run `uv run --extra dev --extra all pytest tests/integration/test_adapter_contracts.py`.
These tests share the A2A response checks in `tests/e2e/contracts.py`.
Neither suite tests compatibility with an installed agent. Only use
`verify-live` when a person explicitly asks for a live run.

## Read the output

- Each check prints `PASS` or `FAIL`. The exit status is nonzero if any check fails.
- `scenario ran to the end` checks the surrounding setup and teardown. A
  startup failure includes the server log tail. A server that fails to stop
  on SIGINT within 5 seconds fails its scenario.
- `no fake-agent process left alive` checks recorded PIDs before cleanup.
- `note: server took Ns to start` indicates load, not failure.

Treat an intermittent failure as a race to investigate, not a reason to retry,
raise timeouts or skip checks. Fix the runtime or the fixture at fault. When a
contract intentionally changes, update the check and explain the change in
the same commit. See `tests/e2e/runtime.py` for scenario registration and
`tests/e2e/harness.py` for server teardown, temporary state and the A2A client.
