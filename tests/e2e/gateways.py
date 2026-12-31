"""Real HTTP servers with only the OpenClaw and DeepSeek boundaries replaced."""

import argparse
import asyncio
import base64
import hashlib
import json
import sys
import uuid
from pathlib import Path

import httpx

from .contracts import (
    expect_card,
    expect_failure,
    expect_parts,
    expect_reply,
    expect_stream,
    expect_user_error,
    raw_part,
)
from .harness import (
    Server,
    Workspace,
    call,
    cancel_mid_run,
    cancel_mid_stream,
    check,
    cli_args,
    client_for,
    expect,
    final_status,
    send,
    status_text,
    stream,
)

# The media URLs the fake OpenClaw (fake_gateway.MEDIA_OUTPUTS) replies with.
PNG = "https://cdn.example.com/chart.png"
PDF = "https://cdn.example.com/report.pdf"
# What the fake headless dsh adds to stderr when a turn with files fails.
PRIVATE_REASONING = "private-reasoning-3d70"


def gateway_executable(ws: Workspace, agent: str) -> Path:
    return ws.wrapper(
        f"fake-{agent}", [sys.executable, "-m", "tests.e2e.fake_gateway", str(ws.cwd)]
    )


async def _sessions(client: httpx.AsyncClient) -> None:
    # A lossy normalization of the context ID would expose the first prompt to the second.
    await expect_reply(client, "--help\n你好", "previous: none\n\n--help\n你好", context_id="Team")
    await expect_reply(client, "other", "previous: none\n\nother", context_id="team")
    await expect_reply(client, "next", "previous: --help\n你好\n\nnext", context_id="Team")


async def _two_at_once(client: httpx.AsyncClient) -> None:
    async with asyncio.TaskGroup() as group:
        for name in ("slow-a", "slow-b"):
            context = f"{name}-{uuid.uuid4().hex[:8]}"
            expected = f"previous: none\n\n{name}"
            group.create_task(expect_reply(client, name, expected, context_id=context))


async def _expect_media(
    client: httpx.AsyncClient,
    prompt: str,
    expected: list[dict],
    accepted_output_modes: list[str] | None = None,
) -> None:
    # The SendMessage reply and the stored task (GetTask) carry the same parts.
    task = await send(client, prompt, accepted_output_modes=accepted_output_modes)
    stored = await call(client, "GetTask", {"id": task["id"]})
    for result in (task, stored):
        state = result["status"]["state"]
        expect(state == "TASK_STATE_COMPLETED", f"state {result['status']}")
        expect_parts(result, expected)


async def _expect_stored_failure(client: httpx.AsyncClient, task: dict) -> None:
    stored = await call(client, "GetTask", {"id": task["id"]})
    expect(stored["status"]["state"] == "TASK_STATE_FAILED", f"stored {stored['status']}")
    expect(not stored.get("artifacts"), f"stored artifacts {stored.get('artifacts')}")


async def scenario_openclaw(ws: Workspace) -> None:
    def args(*extra: str) -> list[str]:
        return cli_args(
            "openclaw",
            ws,
            "--session-id",
            "verify",
            "--agent-id",
            "reviewer",
            "--thinking",
            "medium",
            *extra,
            executable=gateway_executable(ws, "openclaw"),
        )

    gateway = ws.fake_state / "openclaw-gateway"  # exists while the fake Gateway runs
    gateway.parent.mkdir(parents=True, exist_ok=True)
    gateway.touch()
    async with Server(ws, args()) as server, client_for(server) as client:
        async with check("openclaw: JSON payloads preserve prompt and separate sessions"):
            modes = (await expect_card(client, streaming=False))["defaultOutputModes"]
            expect(modes == ["text"], f"output modes {modes}")
            await _sessions(client)
        async with check("openclaw: media is not returned unless --media-output is set"):
            expect_parts(await send(client, "media-mixed"), [{"text": "chart:\n\ndone"}])
        async with check("openclaw: an error in a successful exit overrides visible payloads"):
            await expect_failure(client, "fail")
        async with check("openclaw: conversations run at the same time in the Gateway"):
            await _two_at_once(client)
        async with check("openclaw: cancel stops the turn in the Gateway"):
            await cancel_mid_run(ws, client, "hang", tag="openclaw-gateway-run")
        async with check("openclaw: Ctrl+C stops the turn in the Gateway"):
            pids_file = ws.fake_state / "pids" / "openclaw-gateway-run.json"
            pids_file.unlink()
            sent = asyncio.create_task(send(client, "hang"))
            pids = await ws.pids("openclaw-gateway-run")
            expect(await server.stop(), "server did not stop on SIGINT")
            await asyncio.gather(sent, return_exceptions=True)
            expect(not await ws.wait_dead(pids), "the turn outlived the server")

    async with Server(ws, args("--timeout", "2")) as server, client_for(server) as client:
        async with check("openclaw: a timeout stops the turn in the Gateway"):
            pids_file.unlink()
            sent = asyncio.create_task(send(client, "hang"))
            pids = await ws.pids("openclaw-gateway-run")
            error = status_text((await sent)["status"])
            expect("timed out after 2.0 seconds" in error, f"unexpected error: {error!r}")
            expect(not await ws.wait_dead(pids), "the turn outlived its timeout")
        async with check("openclaw: without a Gateway the client is told what to do"):
            gateway.unlink()
            await expect_user_error(
                client,
                "hi",
                "Could not reach OpenClaw's Gateway. Start it, or start this server with --local.",
            )

    async with Server(ws, args("--local")) as server, client_for(server) as client:
        async with check("openclaw: --local needs no Gateway and runs one message at a time"):
            await _two_at_once(client)
        async with check("openclaw: --local cancel stops the CLI, its child and its tool"):
            await cancel_mid_run(ws, client, "hang", tag="openclaw-cancel")
        async with check("openclaw: Ctrl+C starts no message that waits for its turn"):
            (ws.fake_state / "pids" / "openclaw-cancel.json").unlink()
            running = asyncio.create_task(send(client, "hang"))
            pids = await ws.pids("openclaw-cancel")
            waiting = asyncio.create_task(send(client, "late", context_id="late"))
            await asyncio.sleep(0.3)
            expect(await server.stop(), "server did not stop on SIGINT")
            await asyncio.gather(running, waiting, return_exceptions=True)
            expect(not await ws.wait_dead(pids), "the turn outlived the server")
            expect(not (ws.fake_state / "openclaw" / "verify-late").exists(), "it was started")

    async with Server(ws, args("--local")) as server, client_for(server) as client:
        async with check("openclaw: --local next to a Gateway tells the client what to do"):
            gateway.touch()
            await expect_user_error(
                client,
                "hi",
                "OpenClaw refused a --local run, usually because its Gateway or another OpenClaw "
                "command is running. Stop it, or start this server without --local.",
            )

    png = {"url": PNG, "mediaType": "image/png"}
    async with Server(ws, args("--media-output")) as server, client_for(server) as client:
        async with check("openclaw: --media-output lists media types in the card"):
            modes = (await expect_card(client, streaming=False))["defaultOutputModes"]
            expect(modes[0] == "text" and "image/png" in modes, f"output modes {modes}")
        async with check("openclaw: media URLs keep payload order and are sent once"):
            await _expect_media(
                client,
                "media-mixed",
                [
                    {"text": "chart:"},
                    png,
                    {"url": PDF, "mediaType": "application/pdf"},
                    {"text": "done"},
                ],
            )
            await _expect_media(client, "media-only", [png])
        async with check("openclaw: local media paths are never sent to the client"):
            await _expect_media(client, "media-local-with-text", [{"text": "saved"}])
            failed = await expect_user_error(
                client,
                "media-local-only",
                "OpenClaw returned media that A2A clients cannot access.",
            )
            await _expect_stored_failure(client, failed)
        async with check("openclaw: a reported error outranks media"):
            await _expect_stored_failure(client, await expect_failure(client, "media-fail"))
        async with check("openclaw: media outside acceptedOutputModes is not sent"):
            text_only = [{"text": "chart:"}, {"text": "done"}]
            await _expect_media(client, "media-mixed", text_only, ["text/plain"])
            await _expect_media(
                client, "media-mixed", [{"text": "chart:"}, png, {"text": "done"}], ["image/*"]
            )
            failed = await expect_user_error(
                client,
                "media-only",
                "The agent's response has no parts in the accepted output modes.",
                accepted_output_modes=["text"],
            )
            await _expect_stored_failure(client, failed)


async def scenario_openclaw_files(ws: Workspace) -> None:
    """OpenClaw with only text files on. Runs without the images extra."""
    data = b"item,qty\nprivate-openclaw-row-2f86,3\n"
    csv = raw_part(data, "text/csv")
    options = ["--session-id", "verify", "--agent-id", "reviewer", "--thinking", "medium"]
    executable = gateway_executable(ws, "openclaw")
    args = cli_args("openclaw", ws, *options, "--file-input", executable=executable, debug=True)
    gateway = ws.fake_state / "openclaw-gateway"  # exists while the fake Gateway runs
    gateway.parent.mkdir(parents=True, exist_ok=True)
    gateway.touch()

    async def expect_removed() -> None:
        # CancelTask can return before the turn has cleaned up.
        async with asyncio.timeout(5):
            while list(ws.cwd.glob(".a2a-files-*")):
                await asyncio.sleep(0.02)

    server = Server(ws, args)
    async with server, client_for(server) as client:
        async with check("openclaw-files: a file reaches the agent byte for byte and is removed"):
            modes = (await expect_card(client, streaming=False))["defaultInputModes"]
            expect(modes[0] == "text" and len(modes) == 8, f"input modes: {modes}")
            seen = f".csv:{hashlib.sha256(data).hexdigest()}"
            parts = [{"text": "inspect"}, csv]
            await expect_reply(client, parts, f"previous: none\n\n{seen}", context_id="files")
            await expect_removed()
            await expect_reply(client, "next", f"previous: {seen}\n\nnext", context_id="files")
        async with check("openclaw-files: cancel stops the turn in the Gateway, the file goes"):
            await cancel_mid_run(ws, client, [{"text": "hang"}, csv], tag="openclaw-gateway-run")
            await expect_removed()
        async with check("openclaw-files: a failed message cleans up"):
            await expect_failure(client, [{"text": "fail"}, csv])
            await expect_removed()

    async with check("openclaw-files: the debug log holds no file path or content"):
        output = server.log_path.read_text(errors="replace")
        expect("OpenClaw file request failed (RuntimeError)" in output, "failure not logged")
        for private in ("private-openclaw-row", csv["raw"], ".a2a-files-", "private error"):
            expect(private not in output, "private data in the server log")


def dsh_env() -> dict[str, str]:
    # Only the dsh server can import the fake package; exercise the real CLI preflight too.
    return {
        "PYTHONPATH": str(Path(__file__).parent / "fake_sdk"),
        "PYTHONSAFEPATH": "1",
        "DEEPSEEK_API_KEY": "",
    }


async def scenario_dsh(ws: Workspace) -> None:
    args = cli_args("dsh", ws, "--dsh-home", str(ws.root / "sdk-home"))
    async with Server(ws, args, dsh_env()) as server, client_for(server) as client:
        async with check("dsh: final response without notifications and isolated sessions"):
            await expect_card(client, streaming=True)
            await _sessions(client)
        async with check("dsh: stream only this session's assistant messages in order"):
            await expect_stream(client, "stream", "ready")
        async with check("dsh: a failed turn with no answer is sanitized"):
            await expect_failure(client, "fail")
        async with check("dsh: cancel closes the runtime; next turn resumes on a new one"):
            await expect_reply(client, "before", "previous: none\n\nbefore", context_id="resume")
            await cancel_mid_stream(ws, client, "hang", context_id="resume")
            await expect_reply(client, "after", "resumed: before\n\nafter", context_id="resume")


async def scenario_dsh_files(ws: Workspace) -> None:
    """DeepSeek Harness with only text files on. Runs without the images extra."""
    marker = "private-file-text-8b41"
    csv = raw_part(f"a,b\n{marker},1\n".encode(), "text/csv")
    log = ws.fake_state / "dsh-files.jsonl"
    log.touch()

    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    csv_file = [".csv", digest(base64.b64decode(csv["raw"]))]

    async def expect_input(text: str, *, resume: bool) -> None:
        received = [json.loads(line) for line in log.read_text().splitlines()]
        log.write_text("")
        blocks = [["text", digest(text.encode())]]
        wanted = {"resume": resume, "files": [csv_file], "blocks": blocks}
        expect(received == [wanted], f"input: {received}")
        # CancelTask can publish its terminal status before the invocation has cleaned up.
        async with asyncio.timeout(5):
            while list(ws.cwd.glob(".a2a-files-*")):
                await asyncio.sleep(0.02)

    home = str(ws.root / "sdk-files-home")
    args = cli_args(
        "dsh", ws, "--dsh-home", home, "--file-input", "--expose-error-details", debug=True
    )
    server = Server(ws, args, {**dsh_env(), "FAKE_DSH_INPUT_LOG": str(log)})
    async with server, client_for(server) as client:
        async with check("dsh: text files reach the agent byte for byte and are removed"):
            modes = (await expect_card(client, streaming=True))["defaultInputModes"]
            expect(modes[0] == "text" and len(modes) == 8, f"input modes: {modes}")
            await expect_reply(client, [{"text": "read"}, csv], "ready", context_id="files")
            await expect_input("read", resume=False)

        async with check("dsh: a canceled file turn cleans up; the next one resumes"):
            await cancel_mid_stream(ws, client, [{"text": "hang"}, csv], context_id="files")
            await expect_input("hang", resume=False)  # the session was still open
            await expect_stream(client, [csv, {"text": "again"}], "ready", context_id="files")
            await expect_input("again", resume=True)

        async with check("dsh: a failed file turn cleans up and stays private"):
            failed = await send(client, [{"text": "fail"}, csv])
            error = "Agent execution failed: DeepSeek Harness did not complete the request."
            expect(status_text(failed["status"]) == error, f"error: {failed['status']}")
            await expect_input("fail", resume=False)

        async with check("dsh: stopping the server mid-run removes the files"):
            sent = asyncio.create_task(stream(client, [{"text": "hang"}, csv], []))
            try:
                async with asyncio.timeout(5):
                    while not log.read_text():
                        await asyncio.sleep(0.02)
            finally:
                # The turn goes on without its client; the server waits for open requests.
                sent.cancel()
                await asyncio.gather(sent, return_exceptions=True)
            expect(bool(list(ws.cwd.glob(".a2a-files-*"))), "no files while the agent runs")
            expect(await server.stop(), "server did not stop on SIGINT")
            expect(not list(ws.cwd.glob(".a2a-files-*")), "files left after the shutdown")

    async with check("dsh: the debug log holds no file path or content"):
        output = server.log_path.read_text(errors="replace")
        expect(bool(output), "no server output captured")
        for private in (marker, csv["raw"], ".a2a-files-", "private-dsh-error"):
            expect(private not in output, "sensitive data in server output")


async def scenario_dsh_file_output(ws: Workspace) -> None:
    args = cli_args("dsh", ws, "--file-output", "--file-input", debug=True)
    server = Server(ws, args, {**dsh_env(), "FAKE_DSH_OUTPUT_CWD": str(ws.cwd)})
    data = b"item,qty\nprivate-export,17\n"
    exported = {**raw_part(data, "text/csv"), "filename": "report.csv"}

    def files(task):
        return [p for a in task.get("artifacts", []) for p in a["parts"] if "raw" in p]

    async with server, client_for(server) as client:
        async with check("dsh: a file without text survives GetTask"):
            card = await expect_card(client, streaming=True)
            expect("text/csv" in card["defaultOutputModes"], "missing file output mode")
            task = await send(client, "file-only")
            stored = await call(client, "GetTask", {"id": task["id"]})
            for result in (task, stored):
                expect(result["status"]["state"] == "TASK_STATE_COMPLETED", "export failed")
                expect(files(result) == [exported], "wrong file-only output")

        async with check("dsh: stream a file alongside the final reply on a resumed session"):
            events = []
            parts = [{"text": "convert"}, raw_part(b"source", "text/plain")]
            await stream(client, parts, events, context_id=task["contextId"])
            status = final_status(events)
            expect(status["state"] == "TASK_STATE_COMPLETED", "stream failed")
            expect(status_text(status) == "ready", "wrong final message")
            updates = [e["artifactUpdate"] for _, e in events if "artifactUpdate" in e]
            sent = [p for u in updates for p in u["artifact"]["parts"] if "raw" in p]
            expect(sent == [exported], "wrong streamed file")
            task_id = next(e["task"]["id"] for _, e in events if "task" in e)
            stored = await call(client, "GetTask", {"id": task_id})
            expect(files(stored) == [exported], "wrong stored file")
            expect(stored["history"][-1]["parts"][0]["text"] == "checking", "lost progress")
            expect(not list(ws.cwd.glob(".a2a-files-*")), "input directory left behind")

        async with check("dsh: filtered, failed and canceled turns send no files"):
            filtered = await send(client, "stream", accepted_output_modes=["application/pdf"])
            expect(status_text(filtered["status"]) == "ready" and not files(filtered), "filter")
            failed = await send(client, "fail")
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", "success after failure")
            expect(not files(failed), "failed turn returned a file")
            await cancel_mid_stream(ws, client, "hang")
            expect(not list(ws.cwd.glob(".a2a-out-*")), "outbox left behind")

    async with check("dsh: output files and private paths stay out of the debug log"):
        log = server.log_path.read_text(errors="replace")
        for private in (".a2a-out-", "private-export", exported["raw"]):
            expect(bool(log) and private not in log, "private output in debug log")


async def scenario_dsh_headless(ws: Workspace) -> None:
    args = ["-m", "tests.e2e.gateways", str(ws.cwd), str(gateway_executable(ws, "dsh-headless"))]
    async with Server(ws, args, {"DEEPSEEK_API_KEY": ""}) as server, client_for(server) as client:
        async with check("dsh-headless: fresh stdin task even in the same context"):
            await expect_card(client, streaming=False)
            first = await expect_reply(client, "--help\n你好", "headless: --help\n你好")
            await expect_reply(client, "next", "headless: next", context_id=first["contextId"])
        async with check("dsh-headless: partial output on error and empty success both fail"):
            await expect_failure(client, "fail")
            await expect_failure(client, "empty")
        async with check("dsh-headless: cancel stops the CLI, its child and its tool"):
            await cancel_mid_run(ws, client, "hang", tag="dsh-headless-cancel")


async def scenario_dsh_headless_files(ws: Workspace) -> None:
    executable = str(gateway_executable(ws, "dsh-headless"))
    args = ["-m", "tests.e2e.gateways", str(ws.cwd), executable, "--files"]
    source = raw_part(b"item,qty\nprivate-export,17\n", "text/csv")
    server = Server(ws, args, {"DEEPSEEK_API_KEY": ""})

    def folders() -> list[Path]:
        return list(ws.cwd.glob(".a2a-*"))

    async def expect_sent(client: httpx.AsyncClient, message, *expected: dict) -> None:
        task = await send(client, message)
        stored = await call(client, "GetTask", {"id": task["id"]})
        for result in (task, stored):
            expect(result["status"]["state"] == "TASK_STATE_COMPLETED", f"{result['status']}")
            parts = [part for a in result["artifacts"] for part in a["parts"]]
            expect(parts == list(expected), f"artifact parts {parts}")

    async with server, client_for(server) as client:
        async with check("dsh-headless: a file goes in and comes back next to the text"):
            card = await expect_card(client, streaming=False)
            expect("text/csv" in card["defaultInputModes"], "missing file input mode")
            expect("text/csv" in card["defaultOutputModes"], "missing file output mode")
            report = {**source, "filename": "report.csv"}
            parts = [{"text": "convert"}, source]
            await expect_sent(client, parts, {"text": "headless: convert"}, report)
        async with check("dsh-headless: a file without text survives GetTask"):
            report = {**raw_part(b"a,b\n", "text/csv"), "filename": "report.csv"}
            await expect_sent(client, "file only", report)
        async with check("dsh-headless: a text turn without a file is a plain reply"):
            await expect_reply(client, "hello", "headless: hello")
            await expect_failure(client, "empty")
        expect(not folders(), "folders left behind")

        async with check("dsh-headless: a failed turn with a file stays private"):
            failed = await expect_user_error(
                client,
                [{"text": "fail"}, source],
                "DeepSeek Harness could not process the attached files.",
            )
            await _expect_stored_failure(client, failed)
            log = server.log_path.read_text(errors="replace")
            expect("could not process the attached files" in log, "the failure was not logged")
            for private in (".a2a-files-", PRIVATE_REASONING, "private-export"):
                expect(private not in log, "private data in the server log")

        async with check("dsh-headless: cancel stops the CLI and its tool, then removes the files"):
            parts = [{"text": "hang"}, source]
            await cancel_mid_run(ws, client, parts, tag="dsh-headless-cancel")
            # CancelTask can return before the turn has cleaned up.
            async with asyncio.timeout(5):
                while folders():
                    await asyncio.sleep(0.02)


if __name__ == "__main__":
    # Headless is a Python adapter, not an a2a-adapter CLI subcommand.
    from a2a_adapter import DeepSeekHarnessHeadlessAdapter, serve_agent

    parser = argparse.ArgumentParser()
    parser.add_argument("cwd")
    parser.add_argument("executable")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--files", action="store_true")
    parser.add_argument("--images", action="store_true")
    options = parser.parse_args()
    adapter = DeepSeekHarnessHeadlessAdapter(
        working_dir=options.cwd,
        dsh_path=options.executable,
        dsh_home=str(Path(options.cwd) / "headless-home"),
        name=options.name,
        image_input=options.images,
        file_input=options.files,
        file_output=options.files,
    )
    serve_agent(adapter, host="127.0.0.1", port=options.port, log_level="warning")
