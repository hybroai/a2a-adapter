"""Assertions on public A2A responses, shared by HTTP and in-process ASGI tests."""

from __future__ import annotations

import httpx

from .harness import (
    CARD_PATH,
    GENERIC_ERROR,
    artifact_text,
    expect,
    final_status,
    send,
    status_text,
    stream,
)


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


async def expect_reply(client: httpx.AsyncClient, text: str, expected: str, **ids) -> dict:
    task = await send(client, text, **ids)
    expect(task["status"]["state"] == "TASK_STATE_COMPLETED", f"state {task['status']}")
    reply = artifact_text(task)
    expect(reply == expected, f"reply {reply!r}, expected {expected!r}")
    return task


async def expect_failure(client: httpx.AsyncClient, text: str, **ids) -> dict:
    task = await send(client, text, **ids)
    expect(task["status"]["state"] == "TASK_STATE_FAILED", f"state {task['status']}")
    error = status_text(task["status"])
    expect(error == GENERIC_ERROR.format(task["id"]), f"unexpected error: {error!r}")
    return task


async def expect_stream(client: httpx.AsyncClient, text: str, expected: str, **ids) -> None:
    events: list = []
    await stream(client, text, events, **ids)
    status = final_status(events)
    expect(status["state"] == "TASK_STATE_COMPLETED", f"stream ended {status}")
    for _, event in events[:-1]:
        update = event.get("statusUpdate") or event.get("task")
        if update:
            state = update["status"]["state"]
            expect(
                state in ("TASK_STATE_SUBMITTED", "TASK_STATE_WORKING"), f"early status: {state}"
            )
    reply = "".join(
        part.get("text", "")
        for _, event in events
        if "artifactUpdate" in event
        for part in event["artifactUpdate"]["artifact"]["parts"]
    )
    expect(reply == expected, f"streamed {reply!r}, expected {expected!r}")
