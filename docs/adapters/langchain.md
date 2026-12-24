# LangChain

`LangChainAdapter` exposes a LangChain Runnable as an A2A server.
Streaming is auto-detected. Example:
[examples/langchain_agent.py](../../examples/langchain_agent.py).

```bash
pip install "a2a-adapter[langchain]" langchain-openai
export OPENAI_API_KEY="sk-..."
```

The `[langchain]` extra installs LangChain. This example also needs
`langchain-openai` and `OPENAI_API_KEY`.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from a2a_adapter import LangChainAdapter, serve_agent

chain = (
    ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        ("user", "{input}"),
    ])
    | ChatOpenAI(model="gpt-4o-mini", streaming=True)
)

adapter = LangChainAdapter(runnable=chain, input_key="input", name="Chat Agent")
serve_agent(adapter, port=9000)
```

The adapter reads text. A message with a file fails with "Attachment
input is not enabled." See [../server.md](../server.md#attachments).
