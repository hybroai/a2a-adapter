# n8n

`N8nAdapter` exposes an n8n webhook as an A2A server. Streaming is not
supported. Example: [examples/n8n_agent.py](../../examples/n8n_agent.py).

```python
from a2a_adapter import N8nAdapter, serve_agent

adapter = N8nAdapter(
    webhook_url="https://your-n8n.com/webhook/workflow-id",
    name="My N8n Agent",
    description="My n8n workflow as an A2A agent",
)
serve_agent(adapter, port=9000)
```

By default the adapter reads only text. A message with a file fails with
"Attachment input is not enabled." before the webhook is called.
`N8nAdapter(multimodal_mode=True)` accepts files.

See [../server.md](../server.md) for bind address, auth, and attachments.
