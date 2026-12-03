"""Example: expose one persistent omp (oh-my-pi) coding-agent session over A2A.

Prerequisites:
    - Install omp so ``omp`` is on PATH, or set ``A2A_OMP_COMMAND`` to a
      source command.
    - Set up a model in omp before starting this server (without one, omp
      exits at startup and the first request fails; omp's message is in the
      server log).

Security:
    omp runs tools without asking by default. Set ``approval_mode`` (for
    example ``"always-ask"``) to deny every tool call that needs approval:
    the A2A client is not asked. Messages starting with ``/`` run as omp
    slash commands for any client that can reach the server.

Cost:
    omp's ``providers.cacheWarming`` setting defaults to ``idle``, which sends
    small paid requests between turns. Turn it off in omp's settings or with
    ``cli_args=["--config", "/path/to/overlay.yml"]``.

Usage:
    python examples/omp_agent.py
    python examples/omp_agent.py /path/to/project
"""

import os
import shlex
import sys

from a2a_adapter import OmpAdapter, serve_agent

working_dir = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
omp_command = shlex.split(os.getenv("A2A_OMP_COMMAND", "omp"))

adapter = OmpAdapter(
    working_dir=working_dir,
    omp_command=omp_command,
    name="omp Agent",
    description="Persistent omp (oh-my-pi) coding-agent session",
    # model="anthropic/<model>",   # wins over the model a resumed session recorded
    # approval_mode="always-ask",  # deny tools that need approval
)

print("Starting omp A2A agent...")
print(f"  Working directory: {working_dir}")
print(f"  Command: {omp_command}")
print("  Agent card: http://localhost:9015/.well-known/agent-card.json")

serve_agent(adapter, port=9015)
