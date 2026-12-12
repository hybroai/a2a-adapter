# CI and AI review TODO

- [x] **PR1 — Runtime E2E in CI.** Run the existing fake Claude Code and Codex verification alongside lint and pytest. Shorten CI job names and update the PR checklist.
- [x] **PR2 — Wheel smoke test.** Install the built wheel in a clean environment outside the checkout. Check public imports, CLI help and a basic agent card before publishing that artifact.
- [x] **PR3 — Persistent RPC E2E.** Reuse `tests/omp_fake.py` to cover process reuse, cancellation followed by a new turn, crash recovery and shutdown through the HTTP server.
- [x] **PR4 — AI review.** Share `AGENTS.md` rules with the local review skill and optional GitHub workflow. Separate read-only analysis from advisory PR comments and require evidence on changed lines.
- [x] **PR5 — Shared E2E harness.** Share A2A contracts between the loopback runner and ASGI tests.
- [x] **PR6 — Pi and Antigravity.** Check persistent RPC turns and detached tool cleanup with local CLIs.
- [x] **PR7 — OpenClaw and DeepSeek Harness.** Exercise session isolation, cancellation and stateless headless turns.
- [x] **PR8 — n8n and Ollama.** Test loopback HTTP payloads, NDJSON, failures, cancellation and timeout without replay.
- [x] **PR9 — Python adapter contracts.** Cover Callable, LangChain, LangGraph, CrewAI and Hermes through ASGI.
- [x] **PR10 — Manual live compatibility.** Extend the opt-in release checks to all supported CLI targets. Keep real accounts out of CI.
