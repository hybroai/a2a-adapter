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
`kwargs["context"].message.parts`. For a built-in adapter that reads only
text, or whose image or file input is off, the server refuses such a message.
If your subclass of one reads the files itself, set the class attribute
`_rejects_attachments = False`. See
[../server.md](../server.md#attachments).

Override `cancel()` to stop work that a `CancelledError` in `invoke()` or
`stream()` does not stop, such as a remote job. Find the task by
`kwargs["context"].task_id`. On `tasks/cancel`:

- `cancel()` runs first, while `invoke()` or `stream()` is still going.
  When it returns, the run is interrupted with `CancelledError`.
- A `cancel()` that waits for its own run to end must stop that run first.
  Otherwise the cancel takes as long as the run.
- A `cancel()` that stops the run itself should wait for the run's cleanup
  before it returns. Otherwise the interrupt cuts the cleanup off.
- It is not called for a task that an earlier server process left
  unfinished. That task is canceled without it.

Raise `UserFacingError("...")` to show a message to the client. Other
exception text stays in the server log unless `expose_error_details=True`.
See [../server.md](../server.md#errors).
