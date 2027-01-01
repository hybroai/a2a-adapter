"""HermesAdapter in a real server process, with fake Hermes modules on its PYTHONPATH."""

import argparse
import asyncio
import contextlib
import hashlib
import logging
import signal
import time
from pathlib import Path

from .contracts import expect_card, expect_failure, expect_reply, raw_part
from .harness import (
    STOP_TIMEOUT,
    Server,
    Workspace,
    cancel_mid_stream,
    check,
    client_for,
    exited,
    expect,
    stream,
)


def hermes_server(ws: Workspace, *options: str) -> tuple[Server, Path]:
    """The server and the Hermes home it uses."""
    home = ws.root / "hermes-home"
    home.mkdir(exist_ok=True)
    env = {
        "PYTHONPATH": str(Path(__file__).parent / "fake_hermes"),
        "HERMES_HOME": str(home),
    }
    return Server(ws, ["-m", "tests.e2e.hermes", *options], env), home


def folders(home: Path) -> list[Path]:
    return list(home.rglob(".a2a-files-*"))


async def _expect_removed(home: Path) -> None:
    # CancelTask can return before the agent's thread has ended.
    async with asyncio.timeout(5):
        while folders(home):
            await asyncio.sleep(0.02)


async def scenario_hermes_files(ws: Workspace) -> None:
    """Hermes with only text files on. Runs without the images extra."""
    data = b"item,qty\r\nprivate-hermes-row-6c12,3\n"
    csv = raw_part(data, "text/csv")
    server, home = hermes_server(ws, "--files", "--debug")
    async with server, client_for(server) as client:
        async with check("hermes-files: a file reaches the agent byte for byte and is removed"):
            modes = (await expect_card(client, streaming=True))["defaultInputModes"]
            expect(modes[0] == "text" and len(modes) == 8, f"input modes: {modes}")
            seen = f".csv:{hashlib.sha256(data).hexdigest()}"
            parts = [{"text": "inspect"}, csv]
            await expect_reply(client, parts, f"previous: none\n\n{seen}", context_id="files")
            expect(not folders(home), "files left behind")
            await expect_reply(client, "next", f"previous: {seen}\n\nnext", context_id="files")
        async with check("hermes-files: a canceled message keeps its file until the agent ends"):
            await cancel_mid_stream(ws, client, [{"text": "hang"}, csv], context_id="files")
            await expect_reply(client, "after", "previous: next\n\nafter", context_id="files")
            expect(not folders(home), "files left behind")
            expect((home / "ended").read_text() == "files kept", "the file went too early")
        async with check("hermes-files: a failed message cleans up"):
            await expect_failure(client, [{"text": "fail"}, csv])
            await _expect_removed(home)

    async with check("hermes-files: the debug log holds no file path or content"):
        output = server.log_path.read_text(errors="replace")
        expect("Hermes file request failed while running" in output, "failure not logged")
        for private in ("private-hermes-row", csv["raw"], ".a2a-files-", "private error"):
            expect(private not in output, "private data in the server log")

    for sig in (signal.SIGINT, signal.SIGTERM):
        async with check(f"hermes-files: {sig.name} during a stream leaves no file"):
            await stop_mid_stream(ws, [{"text": "hang"}, csv], sig, "--files")


async def stop_mid_stream(ws: Workspace, parts: list[dict], sig: int, *options: str) -> None:
    """Signal the server while the agent works: it exits once the agent's files are gone."""
    server, home = hermes_server(ws, *options, "--grace", "1")
    (home / "ended").unlink(missing_ok=True)
    async with server, client_for(server) as client:
        events: list = []
        streaming = asyncio.create_task(stream(client, parts, events))
        try:
            deadline = time.monotonic() + 5
            while not any("artifactUpdate" in event for _, event in events):
                expect(time.monotonic() < deadline, "the agent never started")
                await asyncio.sleep(0.02)
            expect(len(folders(home)) == 1, "no folder for the file while the agent runs")
            server.proc.send_signal(sig)
            expect(await exited(server.proc, STOP_TIMEOUT), "the server still runs")
        finally:
            streaming.cancel()
            with contextlib.suppress(BaseException):
                await streaming
        expect(not folders(home), "files left behind")
        expect((home / "ended").read_text() == "files kept", "the file went too early")


if __name__ == "__main__":
    from a2a_adapter import HermesAdapter, serve_agent

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--files", action="store_true")
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--grace", type=int, help="uvicorn's timeout_graceful_shutdown")
    options = parser.parse_args()
    if options.debug:
        logging.basicConfig(level=logging.DEBUG)
    serve_agent(
        HermesAdapter(name=options.name, file_input=options.files, image_input=options.images),
        host="127.0.0.1",
        port=options.port,
        log_level="warning",
        timeout_graceful_shutdown=options.grace,
    )
