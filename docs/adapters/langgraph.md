# LangGraph

`LangGraphAdapter` exposes a compiled LangGraph graph as an A2A server.
Streaming is supported. Example:
[examples/langgraph_server.py](../../examples/langgraph_server.py).

```bash
pip install "a2a-adapter[langgraph]"
```

```python
from a2a_adapter import LangGraphAdapter, serve_agent

adapter = LangGraphAdapter(
    graph=graph,
    name="Research Agent",
    description="LangGraph research workflow as an A2A agent",
)
serve_agent(adapter, port=9000)
```

The adapter reads text. A message with a file fails with "Attachment
input is not enabled." See [../server.md](../server.md#attachments).

Human-in-the-loop interrupts are described in
[QUICKSTART.md](../../QUICKSTART.md#option-c-langgraph-workflow-with-streaming).
