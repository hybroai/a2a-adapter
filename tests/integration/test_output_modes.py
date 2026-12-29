"""acceptedOutputModes filtering through the real in-process ASGI app."""

from contextlib import AsyncExitStack

import httpx
import pytest
from a2a.types import Part

from a2a_adapter import BaseA2AAdapter, InputRequired, to_a2a
from a2a_adapter.base_adapter import AgentMessages
from tests.e2e.contracts import expect_card, expect_parts, expect_user_error
from tests.e2e.harness import call, expect, final_status, send, status_text, stream

PNG_URL = "https://cdn.example.com/a.png"
PDF_URL = "https://cdn.example.com/b.pdf"
PNG = Part(url=PNG_URL, media_type="image/png")
PDF = Part(url=PDF_URL, media_type="application/pdf")
RESPONSES = {
    "mixed": ["before", PNG, "between", PDF],
    "media": [PNG, PDF],
}
NO_ACCEPTED = "The agent's response has no parts in the accepted output modes."

BEFORE = {"text": "before"}
BETWEEN = {"text": "between"}
PNG_JSON = {"url": PNG_URL, "mediaType": "image/png"}
PDF_JSON = {"url": PDF_URL, "mediaType": "application/pdf"}
ALL_PARTS = [BEFORE, PNG_JSON, BETWEEN, PDF_JSON]


class PartsAdapter(BaseA2AAdapter):
    """Returns the response named by the prompt, or pauses for input."""

    async def invoke(self, user_input, context_id=None, **kwargs):
        if user_input == "ask":
            return InputRequired([Part(text="Approve?"), PNG])
        if user_input == "ask-media":
            return InputRequired([PNG])
        return [Part(text=c) if isinstance(c, str) else c for c in RESPONSES[user_input]]


class FilesAdapter(BaseA2AAdapter):
    async def invoke(self, user_input, context_id=None, **kwargs):
        file = Part(raw=b"a,b\n", media_type="text/csv", filename="out.csv")
        return AgentMessages("Working on it.", "Here it is.", files=[file])


class StreamingPartsAdapter(PartsAdapter):
    async def stream(self, user_input, context_id=None, **kwargs):
        if user_input == "media-then-ask":
            yield PNG
            yield InputRequired([Part(text="Approve?"), PNG])
            return
        for chunk in RESPONSES[user_input]:
            yield chunk


@pytest.fixture
async def serve():
    async with AsyncExitStack() as stack:

        async def start(adapter, *, streaming):
            app = to_a2a(adapter)
            await stack.enter_async_context(app.router.lifespan_context(app))
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://testserver"
                )
            )
            await expect_card(client, streaming=streaming)
            return client

        yield start


async def test_files_next_to_the_last_message(serve):
    client = await serve(FilesAdapter(), streaming=False)
    file = {"raw": "YSxiCg==", "mediaType": "text/csv", "filename": "out.csv"}
    task = await send(client, "export", accepted_output_modes=["text", "text/csv"])
    stored = await call(client, "GetTask", {"id": task["id"]})
    for result in (task, stored):
        assert result["status"]["state"] == "TASK_STATE_COMPLETED"
        assert result["artifacts"][0]["parts"] == [{"text": "Here it is."}, file]


async def _expect_completed(client, prompt, modes, expected):
    task = await send(client, prompt, accepted_output_modes=modes)
    stored = await call(client, "GetTask", {"id": task["id"]})
    for result in (task, stored):
        expect(result["status"]["state"] == "TASK_STATE_COMPLETED", f"{result['status']}")
        expect_parts(result, expected)
    return task


@pytest.mark.parametrize(
    ("modes", "expected"),
    [
        (None, ALL_PARTS),
        (["*/*"], ALL_PARTS),
        (["*"], ALL_PARTS),
        (["text"], [BEFORE, BETWEEN]),
        (["text/plain; charset=utf-8"], [BEFORE, BETWEEN]),
        (["image/*"], [BEFORE, PNG_JSON, BETWEEN]),
        (["TEXT", "application/pdf"], [BEFORE, BETWEEN, PDF_JSON]),
    ],
)
async def test_send_message_filters_non_text_parts(serve, modes, expected):
    client = await serve(PartsAdapter(), streaming=False)
    await _expect_completed(client, "mixed", modes, expected)


async def test_send_message_completion_text_is_unchanged_by_filtering(serve):
    client = await serve(PartsAdapter(), streaming=False)
    task = await _expect_completed(client, "mixed", ["text"], [BEFORE, BETWEEN])
    expect(status_text(task["status"]) == "before between", f"{task['status']}")


@pytest.mark.parametrize("streaming", [False, True])
async def test_everything_filtered_fails_without_artifacts(serve, streaming):
    adapter = StreamingPartsAdapter() if streaming else PartsAdapter()
    client = await serve(adapter, streaming=streaming)
    if streaming:
        events: list = []
        await stream(client, "media", events, accepted_output_modes=["text"])
        status = final_status(events)
        expect(status["state"] == "TASK_STATE_FAILED", f"{status}")
        expect(status_text(status) == f"Agent execution failed: {NO_ACCEPTED}", f"{status}")
        expect(not any("artifactUpdate" in e for _, e in events), f"{events}")
        task_id = next(e["task"]["id"] for _, e in events if "task" in e)
    else:
        task = await expect_user_error(client, "media", NO_ACCEPTED, accepted_output_modes=["text"])
        task_id = task["id"]
    stored = await call(client, "GetTask", {"id": task_id})
    expect(stored["status"]["state"] == "TASK_STATE_FAILED", f"{stored['status']}")
    expect(not stored.get("artifacts"), f"{stored.get('artifacts')}")


@pytest.mark.parametrize(
    ("prompt", "modes", "expected"),
    [
        ("ask", ["text"], [{"text": "Approve?"}]),
        ("ask", None, [{"text": "Approve?"}, PNG_JSON]),
        ("ask-media", ["text"], [{"text": "[Input required]"}]),
    ],
)
async def test_input_required_message_is_filtered(serve, prompt, modes, expected):
    client = await serve(PartsAdapter(), streaming=False)
    task = await send(client, prompt, accepted_output_modes=modes)
    expect(task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED", f"{task['status']}")
    parts = [
        {k: p[k] for k in ("text", "url", "mediaType") if k in p}
        for p in task["status"]["message"]["parts"]
    ]
    expect(parts == expected, f"status parts {parts}")


@pytest.mark.parametrize(
    ("modes", "expected"),
    [
        (None, ALL_PARTS),
        (["*/*"], ALL_PARTS),
        (["text"], [BEFORE, BETWEEN]),
    ],
)
async def test_stream_filters_chunks_before_sending(serve, modes, expected):
    client = await serve(StreamingPartsAdapter(), streaming=True)
    events: list = []
    await stream(client, "mixed", events, accepted_output_modes=modes)
    expect(final_status(events)["state"] == "TASK_STATE_COMPLETED", f"{events[-1]}")

    sent = [
        {k: p[k] for k in ("text", "url", "mediaType") if k in p}
        for _, e in events
        if "artifactUpdate" in e
        for p in e["artifactUpdate"]["artifact"]["parts"]
    ]
    expected = [*expected, {"text": ""}]  # the piece that closes the artifact
    expect(sent == expected, f"streamed parts {sent}")
    task_id = next(e["task"]["id"] for _, e in events if "task" in e)
    expect_parts(await call(client, "GetTask", {"id": task_id}), expected)


async def test_stream_that_drops_everything_then_pauses_still_pauses(serve):
    client = await serve(StreamingPartsAdapter(), streaming=True)
    events: list = []
    await stream(client, "media-then-ask", events, accepted_output_modes=["text"])
    status = final_status(events)
    expect(status["state"] == "TASK_STATE_INPUT_REQUIRED", f"{status}")
    expect(not any("artifactUpdate" in e for _, e in events), f"{events}")
    parts = [{k: p[k] for k in ("text", "url") if k in p} for p in status["message"]["parts"]]
    expect(parts == [{"text": "Approve?"}], f"status parts {parts}")


async def test_v03_wire_honours_accepted_output_modes(serve):
    client = await serve(PartsAdapter(), streaming=False)
    payload = {
        "jsonrpc": "2.0",
        "id": "v03",
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "messageId": "m-v03",
                "parts": [{"kind": "text", "text": "mixed"}],
            },
            "configuration": {"acceptedOutputModes": ["text"]},
        },
    }
    result = (await client.post("/", json=payload)).json()["result"]
    expect(result["status"]["state"] == "completed", f"{result['status']}")
    parts = [p for a in result["artifacts"] for p in a["parts"]]
    expect([p.get("kind") for p in parts] == ["text", "text"], f"v0.3 parts {parts}")
