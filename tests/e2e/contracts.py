"""Assertions on public A2A responses, shared by HTTP and in-process ASGI tests."""

from __future__ import annotations

import base64
import uuid

import httpx

from .harness import (
    CARD_PATH,
    GENERIC_ERROR,
    Prompt,
    artifact_text,
    expect,
    final_status,
    send,
    status_text,
    stream,
)


def raw_part(data: bytes, media_type: str) -> dict:
    """An inline A2A 1.0 Part on the JSON wire."""
    return {"raw": base64.b64encode(data).decode("ascii"), "mediaType": media_type}


async def expect_card(client: httpx.AsyncClient, *, streaming: bool) -> dict:
    response = await client.get(CARD_PATH)
    response.raise_for_status()
    card = response.json()
    expect(bool(card.get("name")), f"missing agent name: {card}")
    expect(
        card["capabilities"].get("streaming", False) is streaming,
        f"expected streaming={streaming}, got {card['capabilities']}",
    )
    return card


async def expect_reply(client: httpx.AsyncClient, text: Prompt, expected: str, **ids) -> dict:
    task = await send(client, text, **ids)
    expect(task["status"]["state"] == "TASK_STATE_COMPLETED", f"state {task['status']}")
    reply = artifact_text(task)
    expect(reply == expected, f"reply {reply!r}, expected {expected!r}")
    return task


def expect_parts(task: dict, expected: list[dict]) -> None:
    """The task's artifact parts, keeping only text, url and mediaType, in order."""
    keys = ("text", "url", "mediaType")
    parts = [
        {key: part[key] for key in keys if key in part}
        for artifact in task.get("artifacts", [])
        for part in artifact["parts"]
    ]
    expect(parts == expected, f"artifact parts {parts}, expected {expected}")


async def expect_user_error(client: httpx.AsyncClient, text: Prompt, message: str, **ids) -> dict:
    """A failed task whose status carries a UserFacingError's own message."""
    task = await send(client, text, **ids)
    expect(task["status"]["state"] == "TASK_STATE_FAILED", f"state {task['status']}")
    error = status_text(task["status"])
    expect(error == f"Agent execution failed: {message}", f"unexpected error: {error!r}")
    return task


async def expect_one_conversation(client: httpx.AsyncClient, context: str, expected: str) -> None:
    """Pi with a fixed session refuses a second conversation, says why, and goes on."""
    reason = (
        "This agent serves one conversation at a time and is already in use by another one. "
        "To continue that conversation, send its contextId; for a second one, use another server."
    )
    await expect_user_error(client, "second conversation", reason, context_id="second")
    # Without a contextId, A2A starts a new conversation.
    await expect_user_error(client, "no context", reason)
    await expect_reply(client, "first conversation", expected, context_id=context)


async def expect_separate_conversations(
    client: httpx.AsyncClient, context: str, expected: str
) -> None:
    """Another conversation, also one without a contextId, is answered; the first goes on."""
    await expect_reply(client, "second conversation", expected, context_id=uuid.uuid4().hex)
    await expect_reply(client, "no context", expected)
    await expect_reply(client, "first conversation", expected, context_id=context)


async def expect_failure(client: httpx.AsyncClient, text: str, **ids) -> dict:
    task = await send(client, text, **ids)
    expect(task["status"]["state"] == "TASK_STATE_FAILED", f"state {task['status']}")
    error = status_text(task["status"])
    expect(error == GENERIC_ERROR.format(task["id"]), f"unexpected error: {error!r}")
    return task


async def expect_stream(client: httpx.AsyncClient, text: Prompt, expected: str, **ids) -> None:
    events: list = []
    await stream(client, text, events, **ids)
    status = final_status(events)
    expect(status["state"] == "TASK_STATE_COMPLETED", f"stream ended {status}")
    reply = "".join(
        part.get("text", "")
        for _, event in events
        if "artifactUpdate" in event
        for part in event["artifactUpdate"]["artifact"]["parts"]
    )
    expect(reply == expected, f"streamed {reply!r}, expected {expected!r}")
