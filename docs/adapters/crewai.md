# CrewAI

`CrewAIAdapter` exposes a CrewAI crew as an A2A server. Streaming is not
supported. Example: [examples/crewai_agent.py](../../examples/crewai_agent.py).

```bash
pip install "a2a-adapter[crewai]"
```

```python
from crewai import Agent, Crew, Process
from a2a_adapter import CrewAIAdapter, serve_agent

crew = Crew(agents=[...], tasks=[...], process=Process.sequential)

adapter = CrewAIAdapter(crew=crew, name="Research Crew", timeout=600)
serve_agent(adapter, port=9000)
```

`CrewAIAdapter` runs each request on its own copy of the crew. Crews that
cannot be copied faithfully fall back to one request at a time. After a
timed-out kickoff, that next request may still overlap.

The adapter reads text. A message with a file fails with "Attachment
input is not enabled." See [../server.md](../server.md#attachments).
