# Troubleshooting

**`a2a-adapter: command not found` after installing.** The package went
into an environment whose scripts aren't on your `PATH`. Install it as a
tool with `uv tool install a2a-adapter` (run `uv tool update-shell` if
`~/.local/bin` isn't on `PATH`).

**`No matching distribution found for a2a-adapter`.** Your `pip` runs
Python older than 3.11 (macOS's built-in `pip` is Python 3.9). Use
`uv tool install`, which fetches a suitable Python for you.

**`error: externally-managed-environment`.** Homebrew or your Linux
distribution blocks system-wide `pip install`. Use `uv tool install` for
the CLI, or a virtual environment for the SDK.

**Import errors (SDK).** Install the extra for your framework:

```bash
pip install "a2a-adapter[langchain]"  # or [crewai], [langgraph], [all]
```

The LangChain example also needs the model package:

```bash
pip install langchain-openai
```

**Port already in use.**

```bash
lsof -i :9000           # Find the process
kill <PID>              # Kill it
# Or use a different port:
serve_agent(adapter, port=8001)   # SDK
a2a-adapter claude --port 8001    # CLI
```

**Missing API keys (LangChain / CrewAI).**

```bash
export OPENAI_API_KEY="sk-..."
```

**The agent isn't on `PATH`.** Pass `--executable /path/to/agent`. For
Pi, you can also set `A2A_PI_COMMAND`. See
[adapters/pi.md](adapters/pi.md).

For development setup, test commands, and debugging guidance, see
[CONTRIBUTING.md](../CONTRIBUTING.md#development-setup).
