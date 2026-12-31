"""Offline runtime checks. Run via .claude/skills/verify/verify.py."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import json
import os
import signal
import sys
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

from a2a_adapter.base_adapter import _STOPPED_NOTE
from a2a_adapter.integrations.omp import _REMOVED_NOTE
from tests.omp_fake import FakeOmp

from .cli_lifecycle import (
    check_parallel_conversations,
    rpc_executable,
    scenario_antigravity,
    scenario_pi,
    scenario_rpc_file_output,
    scenario_rpc_files,
)
from .contracts import expect_card, expect_failure, expect_refused, expect_reply, raw_part
from .gateways import (
    scenario_dsh,
    scenario_dsh_file_output,
    scenario_dsh_files,
    scenario_dsh_headless,
    scenario_dsh_headless_files,
    scenario_openclaw,
    scenario_openclaw_files,
)
from .harness import (
    CARD_PATH,
    GENERIC_ERROR,
    STOP_TIMEOUT,
    V1,
    CheckFailed,
    Server,
    Workspace,
    artifact_text,
    call,
    cancel_mid_run,
    cancel_mid_stream,
    check,
    cli_args,
    client_for,
    exited,
    expect,
    final_status,
    is_alive,
    message,
    read_stream,
    results,
    rpc,
    send,
    status_text,
    stream,
    streamed_text,
)
from .hermes import scenario_hermes_files
from .http_agents import scenario_n8n, scenario_ollama

SECRET_STDERR = "FAKE-AGENT-SECRET-STDERR"
FILE_FOR_USER = b"a,b\r\nFAKE-AGENT-FILE-CONTENT,\xff\x00\n"
AGENT_TIMEOUT = 1.5
PDF_MARKER = "private-pdf-text-5c1b07"


def pdf_part() -> tuple[dict, list[str]]:
    """The A2A part and the digest expected at the native boundary."""
    data = f"%PDF-1.7\n% {PDF_MARKER}\n%%EOF\n".encode()
    return raw_part(data, "application/pdf"), [
        "document",
        "application/pdf",
        hashlib.sha256(data).hexdigest(),
    ]


async def scenario_claude(ws: Workspace) -> None:
    """Claude Code adapter: the streaming subprocess path."""
    async with Server(ws, cli_args("claude", ws)) as server, client_for(server) as client:
        async with check("claude: agent card is served"):
            card = await expect_card(client, streaming=True)
            expect(card["name"] == server.name, f"unexpected card: {card}")
            expect("Claude Code" in card.get("description", ""), f"unexpected card: {card}")
            expect(card["defaultInputModes"] == ["text"], "image input enabled by default")

        async with check("claude: disabled attachments never run the text part"):
            pids = ws.all_pids()
            parts = [{"text": "hello"}, raw_part(b"not an image", "image/png")]
            error = await expect_refused(client, parts, -32005)
            expect("not enabled" in error, f"missing opt-in guidance: {error}")
            expect(ws.all_pids() == pids, "agent ran despite disabled attachments")

        async with check("claude: message returns a completed task"):
            task = await send(client, "mode:reply hello")
            expect(task["status"]["state"] == "TASK_STATE_COMPLETED", f"state {task['status']}")
            text = artifact_text(task)
            expect("echo=hello" in text and "turn=1" in text, f"unexpected reply: {text!r}")

        async with check("claude: messages stream in order; the last one is the result"):
            events: list = []
            await stream(client, "mode:slow", events)
            chunks = [
                (at, p["text"])
                for at, e in events
                if "artifactUpdate" in e
                for p in e["artifactUpdate"]["artifact"]["parts"]
            ]
            said = [f"chunk {i}" for i in range(1, 6)]
            texts = [text for _, text in chunks]
            expect(texts == [*said, ""], f"artifact events {texts}, want 5 and the closing one")
            expect(streamed_text(events) == "chunk 5", f"result {streamed_text(events)!r}")
            updates = [e["statusUpdate"]["status"] for _, e in events if "statusUpdate" in e]
            progress = [status_text(update) for update in updates[:-1] if "message" in update]
            expect(progress == said[:-1], f"progress {progress}")
            spread = chunks[4][0] - chunks[0][0]
            expect(spread > 0.2, f"chunks arrived together ({spread:.2f}s): not streamed")
            status = final_status(events)
            expect(status["state"] == "TASK_STATE_COMPLETED", f"final status {status}")

        async with check("claude: the text before a long tool call arrives while the tool runs"):
            async with streaming(client, "mode:long") as (task, events):
                deadline = time.monotonic() + 2  # the agent works for 3.5 s
                while not any("working" in json.dumps(e.get("artifactUpdate")) for _, e in events):
                    expect(time.monotonic() < deadline, "the last text was held back")
                    await asyncio.sleep(0.02)

        async with check("claude: cancel mid-stream kills the agent, its child and its tool"):
            tag = "claude-cancel"
            context = uuid.uuid4().hex
            await cancel_mid_stream(
                ws, client, f"mode:child tag:{tag}", tag=tag, context_id=context
            )

        async with check("claude: the message after a canceled first one continues its session"):
            text = artifact_text(await send(client, "mode:reply next", context_id=context))
            expect("turn=2" in text, f"no resume: {text!r}")

        async with check("claude: crash gives a generic error, no stderr"):
            await crash_is_readable(client)

        ids: dict = {}
        async with check("claude: second message continues the session"):
            await continues_session(client, ids)
        async with check("claude: stale session is dropped and the run retried fresh"):
            await stale_session_retried(ws, client)

    async with check("claude: session store survives a server restart"):
        expect(bool(ids), "skipped: the session check before it failed")
        async with Server(ws, cli_args("claude", ws)) as server, client_for(server) as client:
            third = await send(client, "mode:reply three", context_id=ids["context"])
            text = artifact_text(third)
            want = f"session={ids['session']}"
            expect(want in text and "turn=3" in text, f"no resume: {text!r}")

    async with check("claude: stopping the server mid-run kills the agent, its child and its tool"):
        server = Server(ws, cli_args("claude", ws))
        async with server, client_for(server) as client:
            events: list = []
            tag = "claude-shutdown"
            running = asyncio.create_task(stream(client, f"mode:child tag:{tag}", events))
            try:
                pids = await ws.pids(tag)
                expect(await server.stop(), f"server did not stop on SIGINT in {STOP_TIMEOUT}s")
                alive = await ws.wait_dead(pids)
                expect(not alive, f"processes still alive after shutdown: {alive}")
            finally:
                running.cancel()
                with contextlib.suppress(BaseException):
                    await running


async def scenario_claude_pdf(ws: Workspace) -> None:
    """Claude Code with file input on, sent PDFs. Runs without the images extra."""
    pdf, block = pdf_part()
    log = ws.fake_state / "claude-pdf.jsonl"
    log.touch()

    def text_block(text: str) -> list[str]:
        return ["text", hashlib.sha256(text.encode()).hexdigest()]

    def expect_input(resume: str | None, *blocks: list[str]) -> None:
        received = [json.loads(line) for line in log.read_text().splitlines()]
        log.write_text("")
        expect(received == [{"resume": resume, "blocks": list(blocks)}], f"input: {received}")

    args = cli_args("claude", ws, "--file-input", "--expose-error-details", debug=True)
    env = {"FAKE_CLAUDE_INPUT_LOG": str(log)}
    async with Server(ws, args, env) as server, client_for(server) as client:
        async with check("claude: PDFs reach the agent byte for byte, new and resumed"):
            card = await expect_card(client, streaming=True)
            modes = card["defaultInputModes"]
            expect(modes[:2] == ["text", "application/pdf"] and len(modes) == 9, f"modes: {modes}")
            first = await send(client, [{"text": "read"}, pdf])
            expect(first["status"]["state"] == "TASK_STATE_COMPLETED", f"{first['status']}")
            expect(pdf["raw"] not in json.dumps(first), "the task holds the PDF")
            expect_input(None, text_block("read"), block)
            session, context = session_of(artifact_text(first)), first["contextId"]
            events: list = []
            await stream(client, [pdf], events, context_id=context)
            expect("turn=2" in streamed_text(events), f"no resume: {streamed_text(events)!r}")
            expect_input(session, block)

        async with check("claude: a PDF that Claude refuses fails the task, not the conversation"):
            for resume, streaming_call in ((session, False), (session, True)):
                parts = [{"text": "mode:refuse"}, pdf]
                if streaming_call:
                    events = []
                    await stream(client, parts, events, context_id=context)
                    status, sent = final_status(events), json.dumps([e for _, e in events])
                else:
                    task = await send(client, parts, context_id=context)
                    status, sent = task["status"], json.dumps(task)
                expect(status["state"] == "TASK_STATE_FAILED", f"state {status}")
                error = "Agent execution failed: Claude Code could not process an attached file."
                expect(status_text(status) == error, f"unexpected error: {status_text(status)!r}")
                expect("without the file" not in sent, "the answer without the file was sent")
                expect_input(resume, text_block("mode:refuse"), block)
            after = await send(client, [pdf], context_id=context)
            expect(
                after["status"]["state"] == "TASK_STATE_COMPLETED",
                f"a good PDF after a refused one failed: {after['status']}",
            )
            expect(session in artifact_text(after), f"new session: {artifact_text(after)!r}")
            expect_input(session, block)

        async with check("claude: cancel a PDF turn; a crash shows no agent output"):
            tag = "pdf-cancel"
            await cancel_mid_stream(ws, client, [{"text": f"mode:child tag:{tag}"}, pdf], tag=tag)
            log.write_text("")
            failed = await send(client, [{"text": "mode:crash"}, pdf])
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", "crash reported as success")
            error = status_text(failed["status"])
            expect(SECRET_STDERR not in error and pdf["raw"] not in error, "unsafe error details")

    async with check("claude: the debug log holds no PDF data or stderr"):
        output = server.log_path.read_text(errors="replace")
        expect(bool(output), "no server output captured")
        for marker in (PDF_MARKER, pdf["raw"][16:48], SECRET_STDERR):
            expect(marker not in output, "sensitive data in server output")


async def scenario_claude_files(ws: Workspace) -> None:
    """Claude Code with file input on, sent text files. Runs without the images extra."""
    marker = "private-file-text-6e90"
    data = f"a,b\n{marker},1\n".encode()
    csv, csv_file = raw_part(data, "text/csv"), [".csv", hashlib.sha256(data).hexdigest()]
    pdf, pdf_block = pdf_part()
    log = ws.fake_state / "claude-files.jsonl"
    log.touch()

    async def expect_input(resume: str | None, *blocks: list[str]) -> None:
        received = [json.loads(line) for line in log.read_text().splitlines()]
        log.write_text("")
        wanted = {"resume": resume, "blocks": list(blocks), "files": [csv_file]}
        expect(received == [wanted], f"input: {received}")
        # CancelTask can publish its terminal status before the invocation has cleaned up.
        async with asyncio.timeout(5):
            while list(ws.cwd.glob(".a2a-files-*")):
                await asyncio.sleep(0.02)

    def text_block(text: str) -> list[str]:
        return ["text", hashlib.sha256(text.encode()).hexdigest()]

    args = cli_args("claude", ws, "--file-input", "--expose-error-details", debug=True)
    server = Server(ws, args, {"FAKE_CLAUDE_INPUT_LOG": str(log)})
    async with server, client_for(server) as client:
        async with check("claude: text files reach the agent byte for byte and are removed"):
            first = await send(client, [{"text": "read"}, csv])
            expect(first["status"]["state"] == "TASK_STATE_COMPLETED", f"{first['status']}")
            await expect_input(None, text_block("read"))
            session, context = session_of(artifact_text(first)), first["contextId"]
            events: list = []
            await stream(client, [csv, pdf, {"text": "again"}], events, context_id=context)
            expect("turn=2" in streamed_text(events), f"no resume: {streamed_text(events)!r}")
            await expect_input(session, pdf_block, text_block("again"))

        async with check("claude: a failed or canceled text file turn cleans up"):
            failed = await send(client, [{"text": "mode:crash"}, csv])
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", "crash reported as success")
            await expect_input(None, text_block("mode:crash"))
            text = "mode:child tag:claude-files-cancel"
            await cancel_mid_stream(ws, client, [{"text": text}, csv], tag="claude-files-cancel")
            await expect_input(None, text_block(text))

        async with check("claude: stopping the server kills the agent, then removes files"):
            tag = "claude-files-shutdown"
            sent = asyncio.create_task(send(client, [{"text": f"mode:child tag:{tag}"}, csv]))
            try:
                pids = await ws.pids(tag)
                expect(bool(list(ws.cwd.glob(".a2a-files-*"))), "no files while the agent runs")
                expect(await server.stop(), f"server did not stop on SIGINT in {STOP_TIMEOUT}s")
                alive = await ws.wait_dead(pids)
                expect(not alive, f"processes still alive after shutdown: {alive}")
                expect(not list(ws.cwd.glob(".a2a-files-*")), "files left after the shutdown")
            finally:
                sent.cancel()
                await asyncio.gather(sent, return_exceptions=True)

    async with check("claude: the debug log holds no text file path or content"):
        output = server.log_path.read_text(errors="replace")
        expect(bool(output), "no server output captured")
        for private in (marker, csv["raw"], ".a2a-files-", SECRET_STDERR):
            expect(private not in output, "sensitive data in server output")


async def scenario_claude_file_output(ws: Workspace) -> None:
    log = ws.fake_state / "claude-output.jsonl"
    args = cli_args("claude", ws, "--file-output", "--file-input", debug=True)
    server = Server(ws, args, {"FAKE_CLAUDE_INPUT_LOG": str(log)})
    expected = {**raw_part(FILE_FOR_USER, "text/csv"), "filename": "report.csv"}

    def files(task):
        return [p for a in task.get("artifacts", []) for p in a["parts"] if "raw" in p]

    async with server, client_for(server) as client:
        async with check("claude: file-only reply survives GetTask"):
            card = await expect_card(client, streaming=True)
            expect("text/csv" in card["defaultOutputModes"], "no CSV output")
            task = await send(client, "mode:export")
            stored = await call(client, "GetTask", {"id": task["id"]})
            for result in (task, stored):
                expect(result["status"]["state"] == "TASK_STATE_COMPLETED", "file-only failed")
                expect(files(result) == [expected], "wrong file-only artifact")

        async with check("claude: streamed file with PDF input, progress and a skipped link"):
            events = []
            pdf, _ = pdf_part()
            await stream(client, [pdf, {"text": "mode:file"}], events, context_id=task["contextId"])
            expect(final_status(events)["state"] == "TASK_STATE_COMPLETED", "stream failed")
            updates = [e["artifactUpdate"] for _, e in events if "artifactUpdate" in e]
            sent = [p for u in updates for p in u["artifact"]["parts"] if "raw" in p]
            expect(sent == [expected], "wrong streamed file")
            task_id = next(e["task"]["id"] for _, e in events if "task" in e)
            stored = await call(client, "GetTask", {"id": task_id})
            expect(files(stored) == [expected], "wrong stored file")
            text = "here it is\n\n[Not sent: `link.txt` (not a regular file)]"
            expect(artifact_text(stored) == text == streamed_text(events), "wrong final text")
            expect(stored["history"][-1]["parts"][0]["text"] == "looking", "lost progress")

        async with check("claude: accepted output modes filter files, not text"):
            filtered = await send(client, "mode:file", accepted_output_modes=["application/pdf"])
            expect(filtered["status"]["state"] == "TASK_STATE_COMPLETED", "filter failed")
            expect(not files(filtered) and "here it is" in artifact_text(filtered), "wrong parts")
            expect(not list(ws.cwd.glob(".a2a-out-*")), "outbox left after delivery")

        async with check("claude: canceling a stream reaps its tools and removes the outbox"):
            tag = "claude-output-cancel"
            await cancel_mid_stream(ws, client, f"mode:child tag:{tag}", tag=tag)
            expect(not list(ws.cwd.glob(".a2a-out-*")), "outbox left after cancellation")

    async with check("claude: debug log contains no output file data"):
        output = server.log_path.read_text(errors="replace")
        for private in ("FAKE-AGENT-FILE-CONTENT", expected["raw"][:24], ".a2a-out-"):
            expect(bool(output) and private not in output, "file data in server output")


async def scenario_sigterm(ws: Workspace) -> None:
    """SIGTERM lets a running stream end by itself; a second signal does not."""
    server = Server(ws, cli_args("claude", ws))
    async with server, client_for(server) as client:
        async with check("sigterm: a running stream goes on to its final state, then the exit"):
            async with streaming(client, "mode:long") as (task, events):
                server.proc.send_signal(signal.SIGTERM)
                await asyncio.sleep(0.5)
                with contextlib.suppress(httpx.ConnectError):
                    async with client_for(server) as late:
                        await late.get(CARD_PATH)
                    raise CheckFailed("a new connection was accepted after SIGTERM")
                await asyncio.wait_for(task, 10)
            status = final_status(events)
            expect(status["state"] == "TASK_STATE_COMPLETED", f"final status {status}")
            expect(await exited(server.proc, STOP_TIMEOUT), "server still runs after the stream")
            code = server.proc.returncode
            expect(code == -signal.SIGTERM, f"exit code {code}")

    server = Server(ws, cli_args("claude", ws))
    async with server, client_for(server) as client:
        async with check("sigterm: a subscriber to a running task gets its final state"):
            params = message("mode:long")
            params["configuration"] = {"returnImmediately": True}
            task = (await call(client, "SendMessage", params))["task"]
            events: list = []
            body = rpc("SubscribeToTask", {"id": task["id"]})
            reading = asyncio.create_task(read_stream(client, body, events))
            try:
                await arrived(events, "")
                server.proc.send_signal(signal.SIGTERM)
                await asyncio.wait_for(reading, 10)
            finally:
                reading.cancel()
                await asyncio.gather(reading, return_exceptions=True)
            status = final_status(events)
            expect(status["state"] == "TASK_STATE_COMPLETED", f"final status {status}")
            expect(await exited(server.proc, STOP_TIMEOUT), "server still runs after the stream")

    server = Server(ws, cli_args("claude", ws))
    async with server, client_for(server) as client:
        async with check("sigterm: a second SIGTERM ends the stream and kills the agent"):
            tag = "sigterm-twice"
            async with streaming(client, f"mode:child tag:{tag}") as (task, _):
                pids = await ws.pids(tag)
                server.proc.send_signal(signal.SIGTERM)
                await asyncio.sleep(1)
                expect(not task.done(), "the first SIGTERM ended the stream")
                server.proc.send_signal(signal.SIGTERM)
                expect(await exited(server.proc, STOP_TIMEOUT), "server still runs")
            alive = await ws.wait_dead(pids)
            expect(not alive, f"processes still alive after shutdown: {alive}")


async def arrived(events: list, kind: str) -> None:
    """Wait for an event of ``kind`` ("" for any)."""
    deadline = time.monotonic() + 5
    while not any(kind in e or not kind for _, e in events):
        expect(time.monotonic() < deadline, f"no {kind or 'event'} arrived")
        await asyncio.sleep(0.02)


@contextlib.asynccontextmanager
async def streaming(client: httpx.AsyncClient, text: str):
    """(task, events) of a stream whose first chunk has arrived."""
    events: list = []
    task = asyncio.create_task(stream(client, text, events))
    try:
        await arrived(events, "artifactUpdate")
        yield task, events
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def scenario_codex(ws: Workspace) -> None:
    """Codex adapter: the non-streaming (invoke) subprocess path."""
    async with Server(ws, cli_args("codex", ws)) as server, client_for(server) as client:
        async with check("codex: message returns a completed task"):
            await expect_card(client, streaming=False)
            task = await send(client, "mode:reply hello")
            expect(task["status"]["state"] == "TASK_STATE_COMPLETED", f"state {task['status']}")
            text = artifact_text(task)
            expect("echo=hello" in text and "turn=1" in text, f"unexpected reply: {text!r}")

        async with check("codex: cancel mid-run kills the agent, its child and its tool"):
            tag = "codex-cancel"
            context = uuid.uuid4().hex
            await cancel_mid_run(ws, client, f"mode:child tag:{tag}", tag=tag, context_id=context)

        async with check("codex: the message after a canceled first one continues its session"):
            text = artifact_text(await send(client, "mode:reply next", context_id=context))
            expect("turn=2" in text, f"no resume: {text!r}")

        async with check("codex: crash gives a generic error, no stderr"):
            await crash_is_readable(client)

        async with check("codex: second message continues the session"):
            await continues_session(client, {})
        async with check("codex: stale session is dropped and the run retried fresh"):
            await stale_session_retried(ws, client)

        async with check("codex: stopping the server mid-run kills the agent, its child and tool"):
            tag = "codex-shutdown"
            sent = asyncio.create_task(send(client, f"mode:child tag:{tag}"))
            try:
                pids = await ws.pids(tag)
                expect(await server.stop(), f"server did not stop on SIGINT in {STOP_TIMEOUT}s")
                alive = await ws.wait_dead(pids)
                expect(not alive, f"processes still alive after shutdown: {alive}")
            finally:
                sent.cancel()
                await asyncio.gather(sent, return_exceptions=True)


async def scenario_codex_files(ws: Workspace) -> None:
    """Codex with only text files on. Runs without the images extra."""
    marker = "private-file-text-20f7"
    csv = raw_part(f"a,b\n{marker},1\n".encode(), "text/csv")
    patch = raw_part(f"--- a\n+++ b\n+{marker}\n".encode(), "text/x-patch")
    log = ws.fake_state / "codex-files.jsonl"
    log.touch()
    tmp = ws.root.resolve() / "codex-files-tmp"
    tmp.mkdir()

    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    csv_block = [".csv", digest(base64.b64decode(csv["raw"]))]
    patch_block = [".patch", digest(base64.b64decode(patch["raw"]))]

    async def expect_input(resume: str | None, text: str, *files: list[str]) -> None:
        received = [json.loads(line) for line in log.read_text().splitlines()]
        log.write_text("")
        got = [(r["resume"], r["stdin"], r["files"], r["images"]) for r in received]
        expect(got == [(resume, digest(text.encode()), list(files), [])], f"input: {got}")
        # CancelTask can publish its terminal status before the invocation has cleaned up.
        async with asyncio.timeout(5):
            while list(ws.cwd.glob(".a2a-files-*")):
                await asyncio.sleep(0.02)

    args = cli_args("codex", ws, "--file-input", "--expose-error-details", debug=True)
    env = {"FAKE_CODEX_INPUT_LOG": str(log), "TMPDIR": str(tmp)}
    env |= {"A2A_CODEX_BYPASS_APPROVALS": "0", "A2A_CODEX_SKIP_GIT_CHECK": "0"}
    server = Server(ws, [*args, "--", "--model", "fixture-vision"], env)
    async with server, client_for(server) as client:
        async with check("codex: text files reach the agent byte for byte and are removed"):
            modes = (await expect_card(client, streaming=False))["defaultInputModes"]
            expect(modes[0] == "text" and len(modes) == 8, f"input modes: {modes}")
            first = await send(client, [{"text": "read"}, csv, patch])
            expect(first["status"]["state"] == "TASK_STATE_COMPLETED", f"{first['status']}")
            await expect_input(None, "read", csv_block, patch_block)
            session, context = session_of(artifact_text(first)), first["contextId"]
            again = await send(client, [patch, {"text": "again"}], context_id=context)
            expect("turn=2" in artifact_text(again), f"no resume: {artifact_text(again)!r}")
            await expect_input(session, "again", patch_block)

        async with check("codex: a failed or canceled file turn cleans up and stays private"):
            failed = await send(client, [{"text": "mode:crash"}, csv])
            error = "Agent execution failed: Codex could not process the attached files."
            expect(status_text(failed["status"]) == error, f"error: {failed['status']}")
            await expect_input(None, "mode:crash", csv_block)
            tag = "codex-files-cancel"
            text = f"mode:child tag:{tag}"
            await cancel_mid_run(ws, client, [{"text": text}, csv], tag=tag)
            await expect_input(None, text, csv_block)

        async with check("codex: stopping the server mid-run kills the agent, then removes files"):
            tag = "codex-files-shutdown"
            text = f"mode:child tag:{tag}"
            sent = asyncio.create_task(send(client, [{"text": text}, csv]))
            try:
                pids = await ws.pids(tag)
                expect(bool(list(ws.cwd.glob(".a2a-files-*"))), "no files while the agent runs")
                expect(await server.stop(), f"server did not stop on SIGINT in {STOP_TIMEOUT}s")
                alive = await ws.wait_dead(pids)
                expect(not alive, f"processes still alive after shutdown: {alive}")
                expect(not list(ws.cwd.glob(".a2a-files-*")), "files left after the shutdown")
            finally:
                sent.cancel()
                await asyncio.gather(sent, return_exceptions=True)

    async with check("codex: the debug log holds no file path or content"):
        output = server.log_path.read_text(errors="replace")
        expect(bool(output), "no server output captured")
        for private in (marker, csv["raw"], ".a2a-files-", SECRET_STDERR):
            expect(private not in output, "sensitive data in server output")


async def scenario_codex_file_output(ws: Workspace) -> None:
    """Codex leaves files for the user in a folder that exists for one message."""

    async def expect_no_folder() -> None:
        async with asyncio.timeout(5):
            while list(ws.cwd.glob(".a2a-out-*")):
                await asyncio.sleep(0.02)

    args = cli_args("codex", ws, "--file-output", debug=True)
    server = Server(ws, [*args, "--", "--sandbox", "workspace-write"])
    async with server, client_for(server) as client:
        async with check("codex: a file from the agent comes back byte for byte"):
            card = await expect_card(client, streaming=False)
            expect("text/csv" in card["defaultOutputModes"], f"{card['defaultOutputModes']}")
            expect(card["defaultInputModes"] == ["text"], f"{card['defaultInputModes']}")
            task = await send(client, "mode:file export it")
            stored = await call(client, "GetTask", {"id": task["id"]})
            for result in (task, stored):
                expect(result["status"]["state"] == "TASK_STATE_COMPLETED", f"{result['status']}")
                (artifact,) = result["artifacts"]
                text, file = artifact["parts"]
                note = "[Not sent: `link.txt` (not a regular file)]"
                expect(text == {"text": f"here it is\n\n{note}"}, f"text {text}")
                expect(base64.b64decode(file.pop("raw")) == FILE_FOR_USER, "wrong bytes")
                expect(file == {"filename": "report.csv", "mediaType": "text/csv"}, f"{file}")
            await expect_no_folder()

        async with check("codex: a turn without a file and a canceled one leave no folder"):
            tag = "codex-out-cancel"
            again = await send(client, "mode:reply next", context_id=task["contextId"])
            expect("turn=2" in artifact_text(again), f"no resume: {artifact_text(again)!r}")
            expect(len(again["artifacts"][0]["parts"]) == 1, "unexpected file")
            await cancel_mid_run(ws, client, f"mode:child tag:{tag}", tag=tag)
            await expect_no_folder()

        async with check("codex: stopping the server mid-run kills the agent, then its folder"):
            tag = "codex-out-shutdown"
            sent = asyncio.create_task(send(client, f"mode:child tag:{tag}"))
            try:
                pids = await ws.pids(tag)
                expect(bool(list(ws.cwd.glob(".a2a-out-*"))), "no folder while the agent runs")
                expect(await server.stop(), f"server did not stop on SIGINT in {STOP_TIMEOUT}s")
                alive = await ws.wait_dead(pids)
                expect(not alive, f"processes still alive after shutdown: {alive}")
                expect(not list(ws.cwd.glob(".a2a-out-*")), "folder left after the shutdown")
            finally:
                sent.cancel()
                await asyncio.gather(sent, return_exceptions=True)

    async with check("codex: the debug log holds no content of the agent's files"):
        output = server.log_path.read_text(errors="replace")
        encoded = base64.b64encode(FILE_FOR_USER).decode()
        for private in ("FAKE-AGENT-FILE-CONTENT", encoded, encoded[:24], ".a2a-out-"):
            expect(bool(output) and private not in output, "file data in server output")


async def scenario_omp(ws: Workspace) -> None:
    """One RPC process across a conversation; a cancel, a crash or a timeout replaces it."""
    fake = FakeOmp(ws.root)
    executable = rpc_executable(ws, fake)
    fake.scenario = {
        "prompts": {
            "slow": [
                {"reply": {}},
                {"spawn_detached": "child"},
                {"delta": "partial"},
                {"until_abort": True},
            ],
            "crash": [{"reply": {}}, {"exit": 1}],
            "refused": [
                {"reply": {}},
                {"frame": {"type": "agent_start"}},
                {"result": {"status": "error", "error": {"message": "overloaded"}}},
            ],
            "hang": [{"reply": {}}, {"spawn_detached": "child-hang"}, {"until_abort": True}],
            "hold": [
                {"reply": {}},
                {"delta": "held "},
                {"until_file": "go"},
                {"delta": "on"},
                {"result": {"status": "completed"}},
                {"settled": True},
            ],
        },
        # The session ends in the message "refused": no answer comes after it.
        "replies": {
            "get_branch_messages": {"data": {"messages": [{"entryId": "u1", "text": "refused"}]}},
            "get_entries": {"data": {"entries": [], "leafId": "u1"}},
            "navigate_tree": {"data": {"cancelled": False}},
        },
    }
    ws.track_pids(fake.dir / "child")
    ws.track_pids(fake.dir / "child-hang")
    context = uuid.uuid4().hex

    args = cli_args("omp", ws, "--timeout", str(AGENT_TIMEOUT), executable=executable)
    async with Server(ws, args, fake.env) as server, client_for(server) as client:
        async with check("omp: successive messages reuse one process"):
            await expect_card(client, streaming=True)
            await expect_reply(client, "first", "ok", context_id=context)
            await expect_reply(client, "second", "ok", context_id=context)
            expect(len(fake.pids) == 1, f"expected one omp process, got {fake.pids}")

        async with check(
            "omp: cancel mid-stream kills omp and its tool; the next turn restarts it"
        ):
            await cancel_mid_stream(ws, client, "slow", context_id=context)
            alive = await ws.wait_dead([fake.pid, await fake.wait_child("child")])
            expect(not alive, f"processes still alive after cancel: {alive}")
            await expect_reply(client, "after cancel", "ok", context_id=context)
            await expect_reply(client, "one more", "ok", context_id=context)
            prompts = [frame["message"] for frame in fake.received("prompt")]
            want = ["slow", _STOPPED_NOTE + "after cancel", "one more"]
            expect(prompts[-3:] == want, f"the stopped request was not named once: {prompts}")
            expect(len(fake.received("abort")) == 1, "expected exactly one abort")
            expect(len(fake.pids) == 2, f"expected one restart, got {fake.pids}")

        async with check("omp: crash fails the turn without replay; the next turn restarts omp"):
            failed = await send(client, "crash", context_id=context)
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", f"state {failed['status']}")
            await expect_reply(client, "after crash", "ok", context_id=context)
            prompts = [frame["message"] for frame in fake.received("prompt")]
            expect(prompts.count("crash") == 1, f"unexpected crash attempts: {prompts}")
            expect(len(fake.pids) == 3, f"expected a second restart, got {fake.pids}")

        async with check("omp: a request that failed before it started is taken out"):
            await expect_failure(client, "refused", context_id=context)
            await expect_reply(client, "after refused", "ok", context_id=context)
            await expect_reply(client, "after that", "ok", context_id=context)
            moves = [frame["entryId"] for frame in fake.received("navigate_tree")]
            expect(moves == ["u1"], f"taken out: {moves}")
            prompts = [frame["message"] for frame in fake.received("prompt")]
            want = ["refused", _REMOVED_NOTE + "after refused", "after that"]
            expect(prompts[-3:] == want, f"the failed request was not named once: {prompts}")
            expect(len(fake.pids) == 3, f"omp was restarted: {fake.pids}")

        async with check("omp: a timeout aborts the turn, then kills omp and its tool"):
            aborts = len(fake.received("abort"))
            settled = len(fake.sent("session_settled"))
            failed = await send(client, "hang", context_id=context)
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", f"state {failed['status']}")
            want = f"Agent execution failed: omp turn timed out after {AGENT_TIMEOUT} seconds"
            expect(status_text(failed["status"]) == want, f"message {failed['status']}")
            alive = await ws.wait_dead([fake.pid, await fake.wait_child("child-hang")])
            expect(not alive, f"processes still alive after timeout: {alive}")
            expect(len(fake.received("abort")) == aborts + 1, "expected exactly one abort")
            expect(len(fake.sent("session_settled")) == settled + 1, "killed before it settled")
            await expect_reply(client, "after timeout", "ok", context_id=context)
            prompts = [frame["message"] for frame in fake.received("prompt")]
            expect(prompts.count("hang") == 1, f"unexpected attempts: {prompts}")
            expect(
                prompts.count(_STOPPED_NOTE + "after timeout") == 1,
                f"unexpected attempts: {prompts}",
            )
            expect(len(fake.pids) == 4, f"expected a third restart, got {fake.pids}")

        async with check("omp: shutdown stops the idle RPC process"):
            expect(is_alive(fake.pid), "omp exited before server shutdown")
            expect(await server.stop(), f"server did not stop on SIGINT in {STOP_TIMEOUT}s")
            alive = await ws.wait_dead(fake.pids)
            expect(not alive, f"omp processes still alive after shutdown: {alive}")

    args = cli_args("omp", ws, executable=executable)
    await check_parallel_conversations(ws, args, fake, "omp", "--session-dir", "ok")


async def scenario_timeout(ws: Workspace) -> None:
    """Both subprocess paths under a short --timeout."""
    for agent in ("claude", "codex"):
        args = cli_args(agent, ws, "--timeout", str(AGENT_TIMEOUT))
        async with Server(ws, args) as server, client_for(server) as client:
            async with check(f"{agent}: hanging agent is cut off with its child and its tool"):
                await times_out(ws, client, "child", f"{agent}-hang")
            async with check(f"{agent}: agent that keeps printing is cut off at the timeout"):
                await times_out(ws, client, "drip", f"{agent}-drip")
            async with check(f"{agent}: agent that closed stdout but runs on is cut off"):
                await times_out(ws, client, "linger", f"{agent}-linger")
            async with check(f"{agent}: child holding the pipes is killed at the timeout"):
                await times_out(ws, client, "orphan", f"{agent}-orphan")


async def scenario_auth(ws: Workspace) -> None:
    token = uuid.uuid4().hex
    env = {"A2A_AUTH_TOKEN": token}
    async with Server(ws, cli_args("claude", ws), env=env) as server, client_for(server) as client:
        async with check("auth: agent card stays public and declares bearer auth"):
            resp = await client.get(CARD_PATH)
            expect(resp.status_code == 200, f"card returned HTTP {resp.status_code}")
            schemes = resp.json().get("securitySchemes", {})
            http_schemes = [v.get("httpAuthSecurityScheme", {}) for v in schemes.values()]
            expect(
                any(h.get("scheme", "").lower() == "bearer" for h in http_schemes),
                f"card declares no bearer scheme: {schemes}",
            )

        async with check("auth: JSON-RPC and REST requests without the right token get 401"):
            for headers in ({}, {"Authorization": "Bearer wrong"}):
                body = rpc("SendMessage", message("mode:reply hi"))
                resp = await client.post("/", json=body, headers={**V1, **headers})
                expect(resp.status_code == 401, f"{headers or 'no token'}: {resp.status_code}")
            # The REST routes too, not only JSON-RPC.
            resp = await client.get("/tasks/any", headers=V1)
            expect(
                resp.status_code == 401, f"REST GET /tasks/any without token: {resp.status_code}"
            )

        async with check("auth: request with the token completes; token not passed to agent"):
            async with client_for(server, Authorization=f"Bearer {token}") as authed:
                task = await send(authed, "mode:reply hi")
            expect(task["status"]["state"] == "TASK_STATE_COMPLETED", f"state {task['status']}")
            text = artifact_text(task)
            expect("auth_env=absent" in text, f"agent saw A2A_AUTH_TOKEN: {text!r}")


async def scenario_input_required(ws: Workspace) -> None:
    """No CLI integration pauses for input, so a minimal in-process adapter does."""
    args = ["-m", "tests.e2e.runtime", "--serve-input-required"]
    async with Server(ws, args) as server, client_for(server) as client:
        async with check("input-required: run pauses, then resumes on the reply"):
            task = await send(client, "write a draft")
            state = task["status"]["state"]
            expect(state == "TASK_STATE_INPUT_REQUIRED", f"first turn ended {task['status']}")
            expect(status_text(task["status"]) == "Approve?", f"prompt {task['status']}")
            done = await send(client, "yes", task_id=task["id"], context_id=task["contextId"])
            expect(done["id"] == task["id"], "reply started a new task")
            expect(done["status"]["state"] == "TASK_STATE_COMPLETED", f"reply {done['status']}")
            expect(artifact_text(done) == "approved=yes", f"reply text {artifact_text(done)!r}")

        async with check("input-required: a stream that waits on a paused task ends on SIGTERM"):
            task = await send(client, "write a draft")
            body = rpc("SubscribeToTask", {"id": task["id"]})
            async with client.stream("POST", "/", json=body, headers=V1) as resp:
                kind = resp.headers["content-type"]
                expect(kind.startswith("text/event-stream"), f"no stream: {kind}")
                lines = resp.aiter_lines()  # keep it: dropping it closes the response
                await anext(lines)  # subscribed
                server.proc.send_signal(signal.SIGTERM)
                expect(await exited(server.proc, STOP_TIMEOUT), "server still runs")


# ──── Shared check bodies ────


def session_of(text: str) -> str:
    for word in text.split():
        if word.startswith("session="):
            return word[len("session=") :]
    raise CheckFailed(f"no session in reply {text!r}")


async def continues_session(client: httpx.AsyncClient, ids: dict) -> None:
    """Two messages in one context share the agent session; fills ``ids``."""
    first = await send(client, "mode:reply one")
    session = session_of(artifact_text(first))
    second = await send(client, "mode:reply two", context_id=first["contextId"])
    text = artifact_text(second)
    expect(f"session={session}" in text and "turn=2" in text, f"no resume: {text!r}")
    ids.update(context=first["contextId"], session=session)


async def stale_session_retried(ws: Workspace, client: httpx.AsyncClient) -> None:
    """The agent lost the session: the adapter retries once without resume."""
    first = await send(client, "mode:reply one")
    session = session_of(artifact_text(first))
    (ws.fake_state / "sessions" / session).unlink()
    second = await send(client, "mode:reply two", context_id=first["contextId"])
    expect(second["status"]["state"] == "TASK_STATE_COMPLETED", f"state {second['status']}")
    text = artifact_text(second)
    expect("turn=1" in text and f"session={session}" not in text, f"not a fresh run: {text!r}")


async def crash_is_readable(client: httpx.AsyncClient) -> None:
    resp = await client.post("/", json=rpc("SendMessage", message("mode:crash")), headers=V1)
    expect(SECRET_STDERR not in resp.text, "agent stderr reached the client")
    body = resp.json()
    expect("error" not in body, f"crash became a JSON-RPC error: {body.get('error')}")
    task = body["result"]["task"]
    expect(task["status"]["state"] == "TASK_STATE_FAILED", f"state {task['status']}")
    text = status_text(task["status"])
    expect(text == GENERIC_ERROR.format(task["id"]), f"error message {text!r}")


async def times_out(ws: Workspace, client: httpx.AsyncClient, mode: str, tag: str) -> None:
    start = time.monotonic()
    task = await send(client, f"mode:{mode} tag:{tag}")
    elapsed = time.monotonic() - start
    pids = await ws.pids(tag, timeout=0.5)
    expect(task["status"]["state"] == "TASK_STATE_FAILED", f"state {task['status']}")
    text = status_text(task["status"])
    want = f"Agent execution failed: Command timed out after {AGENT_TIMEOUT} seconds"
    expect(text == want, f"error message {text!r}, want {want!r}")
    expect(
        AGENT_TIMEOUT <= elapsed < AGENT_TIMEOUT + 3,
        f"took {elapsed:.2f}s with --timeout {AGENT_TIMEOUT}",
    )
    alive = await ws.wait_dead(pids)
    expect(not alive, f"processes still alive after timeout: {alive}")


# ──── Input-required server (runs in its own process) ────


def serve_input_required(port: int, name: str) -> None:
    from a2a.types import TaskState

    from a2a_adapter import BaseA2AAdapter, InputRequired, serve_agent
    from a2a_adapter.base_adapter import AdapterMetadata

    class ApprovalAdapter(BaseA2AAdapter):
        async def invoke(self, user_input, context_id=None, **kwargs):
            task = kwargs["context"].current_task
            if task is not None and task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED:
                return f"approved={user_input}"
            return InputRequired("Approve?")

        def get_metadata(self):
            return AdapterMetadata(name=name, description="Pauses for approval", streaming=True)

    serve_agent(ApprovalAdapter(), host="127.0.0.1", port=port, log_level="warning")


# ──── Main ────

SCENARIOS = {
    "claude": scenario_claude,
    "claude-pdf": scenario_claude_pdf,
    "claude-files": scenario_claude_files,
    "claude-file-output": scenario_claude_file_output,
    "codex": scenario_codex,
    "codex-files": scenario_codex_files,
    "codex-file-output": scenario_codex_file_output,
    "omp": scenario_omp,
    "pi": scenario_pi,
    "rpc-files": scenario_rpc_files,
    "rpc-file-output": scenario_rpc_file_output,
    "antigravity": scenario_antigravity,
    "openclaw": scenario_openclaw,
    "openclaw-files": scenario_openclaw_files,
    "dsh": scenario_dsh,
    "dsh-files": scenario_dsh_files,
    "dsh-file-output": scenario_dsh_file_output,
    "dsh-headless": scenario_dsh_headless,
    "dsh-headless-files": scenario_dsh_headless_files,
    "hermes-files": scenario_hermes_files,
    "n8n": scenario_n8n,
    "ollama": scenario_ollama,
    "timeout": scenario_timeout,
    "auth": scenario_auth,
    "sigterm": scenario_sigterm,
    "input-required": scenario_input_required,
}


Scenario = Callable[[Workspace], Awaitable[None]]


async def run(selected: dict[str, Scenario]) -> int:
    start = time.monotonic()
    # SIGTERM or SIGHUP (e.g. a harness timing the run out) unwinds like
    # Ctrl+C, so every server is stopped and the temp dir removed.
    loop, main_task = asyncio.get_running_loop(), asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, main_task.cancel)
    with tempfile.TemporaryDirectory(prefix="a2a-verify-smoke-") as root:
        ws = Workspace(Path(root))
        try:
            for name, scenario in selected.items():
                async with check(f"{name}: scenario ran to the end"):
                    await scenario(ws)
            async with check("no fake-agent process left alive"):
                alive = await ws.wait_dead(ws.all_pids(), timeout=1.0)
                expect(not alive, f"still alive: {alive}")
        except asyncio.CancelledError:
            print("\ninterrupted; servers stopped", flush=True)
            return 1
        finally:
            ws.kill_leftovers()
    failed = [name for name, ok, _ in results if not ok]
    total = time.monotonic() - start
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed in {total:.1f}s")
    return 1 if failed else 0


def run_scenarios(
    parser: argparse.ArgumentParser, scenarios: dict[str, Scenario], pattern: str
) -> int:
    if os.name != "posix":
        print("verify needs POSIX (process groups); skipping", file=sys.stderr)
        return 1
    selected = {name: scenario for name, scenario in scenarios.items() if pattern in name}
    if not selected:
        parser.error(f"no scenario matches {pattern!r}; have {', '.join(scenarios)}")
    return asyncio.run(run(selected))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-k", default="", help="run only scenarios whose name contains this")
    parser.add_argument("--serve-input-required", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--name", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve_input_required:
        serve_input_required(args.port, args.name)
        return 0
    return run_scenarios(parser, SCENARIOS, args.k)


if __name__ == "__main__":
    sys.exit(main())
