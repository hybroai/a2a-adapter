# Hermes Agent

`HermesAdapter` exposes Hermes Agent as an A2A server. Streaming is
supported. Hermes is SDK-only; the CLI does not start it. Example:
[examples/hermes_agent.py](../../examples/hermes_agent.py).

Clone [hermes-agent](https://github.com/NousResearch/hermes-agent), put
it on `PYTHONPATH`, and run `hermes setup` once for
`~/.hermes/config.yaml` and API keys.

```python
from a2a_adapter import HermesAdapter, serve_agent

adapter = HermesAdapter()
serve_agent(adapter, port=9010)
```

The adapter reads text. A message with a file fails with "Attachment
input is not enabled." See [../server.md](../server.md#attachments).
