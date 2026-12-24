# Custom adapter

Subclass `BaseA2AAdapter` when the built-in adapters do not fit.
Streaming is optional. Example:
[examples/custom_adapter.py](../../examples/custom_adapter.py).

```python
from a2a_adapter import BaseA2AAdapter, AdapterMetadata, serve_agent

class MyAdapter(BaseA2AAdapter):
    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs) -> str:
        return f"You said: {user_input}"

    def get_metadata(self) -> AdapterMetadata:
        return AdapterMetadata(name="My Agent", description="Custom A2A agent")

serve_agent(MyAdapter(), port=9000)
```

A custom adapter receives every message and can read files from
`kwargs["context"].message.parts`. Built-in text-only adapters reject
those files before the agent runs. See
[../server.md](../server.md#attachments).

Raise `UserFacingError("...")` to show a message to the client. Other
exception text stays in the server log unless `expose_error_details=True`.
See [../server.md](../server.md#errors).
