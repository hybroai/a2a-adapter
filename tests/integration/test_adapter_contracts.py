"""A2A contracts for Python adapters, through the real in-process ASGI app."""

import asyncio
import re
import sys
import threading
from contextlib import AsyncExitStack
from pathlib import Path
from types import ModuleType, SimpleNamespace

import httpx
import pytest

from a2a_adapter import (
    CallableAdapter,
    CrewAIAdapter,
    HermesAdapter,
    LangChainAdapter,
    LangGraphAdapter,
    to_a2a,
)
from tests.e2e.contracts import (
    expect_card,
    expect_failure,
    expect_reply,
    expect_stream,
    raw_part,
)
from tests.e2e.harness import call, send, task_id_of_running


@pytest.fixture
async def serve(monkeypatch):
    # Never send traces to a developer's configured LangSmith project.
    for key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
        monkeypatch.setenv(key, "false")

    async with AsyncExitStack() as stack:

        async def start(adapter, *, streaming):
            app = to_a2a(adapter)
            # ASGITransport doesn't run lifespan events, including adapter.close().
            await stack.enter_async_context(app.router.lifespan_context(app))
            transport = httpx.ASGITransport(app=app)
            client = await stack.enter_async_context(
                httpx.AsyncClient(transport=transport, base_url="http://testserver")
            )
            await expect_card(client, streaming=streaming)
            return client

        yield start


def _answer(text):
    if text == "fail":
        raise RuntimeError("private application error")
    return text.upper()


async def _check_mapped_turns(client, streaming):
    await expect_reply(client, "one", "A: ONE", context_id="A")
    await expect_failure(client, "fail", context_id="A")
    reply = expect_stream if streaming else expect_reply
    await reply(client, "two", "B: TWO", context_id="B")


@pytest.mark.parametrize("streaming", [False, True])
async def test_callable(serve, streaming):
    def respond(inputs):
        return {"answer": f"{inputs['context_id']}: {_answer(inputs['message'])}"}

    async def chunks(inputs):
        yield f"{inputs['context_id']}: "
        yield _answer(inputs["message"])

    adapter = CallableAdapter(func=chunks if streaming else respond, streaming=streaming)
    client = await serve(adapter, streaming=streaming)
    await _check_mapped_turns(client, streaming)


@pytest.mark.parametrize("streaming", [False, True])
async def test_langchain(serve, streaming):
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessageChunk
    from langchain_core.runnables import RunnableLambda

    async def respond(inputs):
        yield AIMessageChunk(content=inputs["thread"] + ": ")
        yield AIMessageChunk(content=_answer(inputs["question"]))

    adapter = LangChainAdapter(
        runnable=RunnableLambda(respond),
        input_mapper=lambda text, context: {"question": text, "thread": context},
        streaming=None if streaming else False,  # auto-detect astream or force ainvoke
    )
    client = await serve(adapter, streaming=streaming)
    await _check_mapped_turns(client, streaming)


async def _check_history(client, streaming):
    first = await expect_reply(client, "one", "History: one")
    await expect_reply(client, "other", "History: other")
    reply = expect_stream if streaming else expect_reply
    await reply(client, "two", "History: one / two", context_id=first["contextId"])


@pytest.mark.parametrize("streaming", [False, True])
async def test_langgraph_checkpoint_is_per_context(serve, streaming):
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, MessagesState, StateGraph

    def recall(state):
        prompts = [m.content for m in state["messages"] if isinstance(m, HumanMessage)]
        if prompts[-1] == "fail":
            raise RuntimeError("private graph error")
        return {"messages": [AIMessage(content="History: " + " / ".join(prompts))]}

    builder = StateGraph(MessagesState)
    builder.add_node("recall", recall)
    builder.add_edge(START, "recall")
    builder.add_edge("recall", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    adapter = LangGraphAdapter(graph=graph, streaming=streaming)
    client = await serve(adapter, streaming=streaming)
    await _check_history(client, streaming)
    await expect_failure(client, "fail")


async def test_crewai_isolates_mutable_kickoffs(serve):
    class Crew:
        def __init__(self):
            self.prompts = []

        def copy(self):
            return Crew()

        async def kickoff_async(self, *, inputs):
            self.prompts.append(inputs["topic"])
            if inputs["topic"] == "fail":
                raise RuntimeError("private crew error")
            return SimpleNamespace(raw=f"{inputs['thread']}: {', '.join(self.prompts)}")

    adapter = CrewAIAdapter(
        crew=Crew(), input_mapper=lambda text, context: {"topic": text, "thread": context}
    )
    client = await serve(adapter, streaming=False)
    await expect_reply(client, "one", "A: one", context_id="A")
    await expect_failure(client, "fail", context_id="A")
    await expect_reply(client, "two", "B: two", context_id="B")


@pytest.fixture
async def hermes(serve, monkeypatch):
    history = {}
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    interrupted = threading.Event()

    class Agent:
        def __init__(self, session_id):
            self.session_id = session_id

        def run_conversation(self, *, user_message, conversation_history, task_id, stream_callback):
            if user_message == "fail":
                return {"failed": True, "error": "private Hermes error"}
            if user_message == "block":
                loop.call_soon_threadsafe(started.set)
                interrupted.wait(timeout=5)
                return {"final_response": "late answer"}
            history[self.session_id] = [*conversation_history, user_message]
            if conversation_history:
                stream_callback("History: " + " / ".join(conversation_history) + " / ")
                stream_callback(user_message)
                return {"completed": True}
            # Hermes can also finish without ever calling the streaming callback.
            return {"final_response": "History: " + user_message}

        def interrupt(self):
            interrupted.set()

    adapter = HermesAdapter(max_workers=1, timeout=5)
    adapter._session_db = SimpleNamespace(get_messages_as_conversation=history.get)
    monkeypatch.setattr(adapter, "_make_agent", Agent)
    client = await serve(adapter, streaming=True)
    return client, started, interrupted


async def test_hermes_history_and_worker_callbacks(hermes):
    client, _, _ = hermes
    await _check_history(client, streaming=True)
    failed = await expect_failure(client, "fail")
    await expect_reply(client, "retry", "History: retry", context_id=failed["contextId"])


async def test_hermes_cancel_interrupts_worker_and_discards_late_answer(hermes):
    client, started, interrupted = hermes
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        sent = group.create_task(send(client, "block", context_id="A"))
        await started.wait()
        task_id = await task_id_of_running(client, sent)
        canceled = await call(client, "CancelTask", {"id": task_id})
        assert canceled["status"]["state"] == "TASK_STATE_CANCELED"
        assert (await sent)["status"]["state"] == "TASK_STATE_CANCELED"
        assert interrupted.is_set()
        # A successful turn on the same session and sole worker proves both were released.
        await expect_reply(client, "next", "History: next", context_id="A")
        stored = await call(client, "GetTask", {"id": task_id})
        assert stored["status"]["state"] == "TASK_STATE_CANCELED"
        assert not stored.get("artifacts")


async def test_hermes_text_file_then_a_canceled_one_then_a_normal_reply(
    serve, monkeypatch, tmp_path
):
    loop, started, interrupted = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    kept = []

    class Agent:
        def __init__(self, session_id):
            pass

        def run_conversation(self, *, user_message, **_call):
            files = [Path(path) for path in re.findall(r"^- (.+)$", user_message, re.MULTILINE)]
            text = user_message.split("\n")[0]
            if text == "block":
                loop.call_soon_threadsafe(started.set)
                interrupted.wait(timeout=5)
                kept.extend(path.is_file() for path in files)
                return {"final_response": "late answer", "interrupted": True}
            return {"final_response": " ".join([text, *(path.read_text() for path in files)])}

        def interrupt(self):
            interrupted.set()

    constants = ModuleType("hermes_constants")
    constants.get_hermes_dir = lambda new, old: tmp_path / new
    files = ModuleType("terminal_backends.credential_files")
    files.to_agent_visible_cache_path = lambda path, *, task_id: path
    monkeypatch.setitem(sys.modules, "hermes_constants", constants)
    monkeypatch.setitem(sys.modules, "terminal_backends", ModuleType("terminal_backends"))
    monkeypatch.setitem(sys.modules, "terminal_backends.credential_files", files)
    adapter = HermesAdapter(max_workers=1, timeout=5, file_input=True)
    adapter._session_db = SimpleNamespace(get_messages_as_conversation=lambda session: [])
    monkeypatch.setattr(adapter, "_make_agent", Agent)
    client = await serve(adapter, streaming=True)
    csv = raw_part(b"a,b", "text/csv")
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        await expect_reply(client, [{"text": "read"}, csv], "read a,b", context_id="A")
        sent = group.create_task(send(client, [{"text": "block"}, csv], context_id="A"))
        await started.wait()
        task_id = await task_id_of_running(client, sent)
        canceled = await call(client, "CancelTask", {"id": task_id})
        assert canceled["status"]["state"] == "TASK_STATE_CANCELED"
        assert (await sent)["status"]["state"] == "TASK_STATE_CANCELED"
        await expect_reply(client, "next", "next", context_id="A")
    assert kept == [True] and list(tmp_path.rglob(".a2a-files-*")) == []
