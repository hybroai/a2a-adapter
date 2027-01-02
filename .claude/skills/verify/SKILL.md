---
name: verify
description: Run offline end-to-end checks before committing changes to the A2A server, executor, subprocess runtime, CLI or HTTP integrations. Exercises real loopback servers against local fakes, never a real agent.
metadata:
  internal: true
---

# verify

From the repo root on POSIX, run the same checks as the CI `E2E` job:

```bash
uv run python -m tests.e2e.runtime
```

The skill entry point `uv run python .claude/skills/verify/verify.py` runs the
same suite. Only core dependencies are required. No installed agent, model,
provider credentials or external network is needed.

Run the separate `Image E2E` job for native image input changes:

```bash
uv sync --locked --extra images
uv run --extra images python -m tests.image_runtime
```

The `claude` image scenario checks Agent Card modes, inline bytes and block
order at the fake's stdin, image-only session resume, cancellation, unsupported
input and debug-log privacy. The `pi` and `omp` scenarios check their shared
RPC image block, pure-image and plain-text turns, invalid-input rejection and
stderr/log isolation; Pi also checks `started` acknowledgement and message
confirmation. The `dsh` scenario checks ordered SDK blocks, image-only resume
after cancellation, rejection before dispatch, and sanitized failure after
partial output. The `codex` scenario checks Agent Card modes, image-only
rejection, private file permissions, ordered bytes and stdin on new and
resumed turns, path reuse on stale retry, and cleanup after success, failure,
timeout and cancellation. It checks that debug logs expose neither image
data nor temporary paths. The `antigravity` scenario checks images, a PDF and a
text file in one message by order and digest, resume, rejection before `agy`
starts, and cleanup and log privacy. The `dsh-headless` and `openclaw` scenarios check an
image and a text file in one message by order and digest, and cleanup. The `hermes`
scenario checks the same, an image alone, and that Ctrl+C and SIGTERM leave no file. Missing image codecs fail the check. The core job uses
`uv sync --locked` without extras and checks that enabling images without
Pillow gives installation instructions.

Both commands accept `-k <substring>` for diagnosis and fail if nothing
matches. Run the full relevant commands before committing runtime changes.

For DeepSeek Harness image changes, also check the minimum Python SDK on
Linux x86_64 with Python 3.12. This uses the real SDK with a local pipe
fixture instead of a running agent:

```bash
uv run --isolated --extra dev --extra images --with 'deepseek-harness-sdk==0.2.1rc2' python -m pytest tests/compat/dsh_minimum.py
```

| Scenario | External boundary |
|---|---|
| `claude`, `codex` | One-shot and streaming CLI subprocesses, sessions and retries |
| `omp`, `pi` | Persistent RPC processes across turns |
| `antigravity`, `openclaw`, `dsh-headless` | Agent-specific CLI protocols |
| `dsh` | DeepSeek Harness SDK double (`-k dsh` also selects headless) |
| `openclaw-files` | OpenClaw with text files on, through a fake CLI (`-k openclaw` also selects it) |
| `hermes-files` | Hermes with text files on, with fake Hermes modules on `PYTHONPATH`: cleanup after cancel, Ctrl+C and SIGTERM |
| `dsh-headless-files` | Headless dsh with file input and output on, through a fake CLI |
| `n8n`, `ollama` | Local webhook and chat HTTP servers |
| `timeout`, `auth`, `sigterm`, `input-required` | Shared deadlines, bearer auth, streams that finish after SIGTERM and task resumption |

For in-process adapters run `uv run --extra dev --extra all --extra images pytest tests/integration/test_adapter_contracts.py`.
The suites share the A2A response checks in `tests/e2e/contracts.py`.
None tests compatibility with an installed agent. Only use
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
