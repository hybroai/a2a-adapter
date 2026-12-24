# Ollama

`OllamaAdapter` exposes a local Ollama model as an A2A server. Streaming
is supported. Example: [examples/ollama_agent.py](../../examples/ollama_agent.py).

```python
from a2a_adapter import OllamaAdapter, serve_agent

adapter = OllamaAdapter(model="llama3.2", name="Local LLM Agent")
serve_agent(adapter, port=10010)
```

The adapter reads text. A message with a file fails with "Attachment
input is not enabled." See [../server.md](../server.md#attachments).
