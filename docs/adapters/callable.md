# Python callable

`CallableAdapter` wraps a Python function as an A2A server. Streaming is
optional. Example: [examples/quickstart.py](../../examples/quickstart.py).

```python
from a2a_adapter import CallableAdapter, serve_agent

async def my_agent(inputs: dict) -> str:
    return f"Echo: {inputs['message']}"

adapter = CallableAdapter(func=my_agent, name="Echo Agent")
serve_agent(adapter, port=9000)
```

`func` receives `{"message": user_input, "context_id": context_id}`. For
streaming, set `streaming=True` and make `func` an async generator that
yields string chunks.

The adapter reads text. A message with a file fails with "Attachment
input is not enabled." See [../server.md](../server.md#attachments).
