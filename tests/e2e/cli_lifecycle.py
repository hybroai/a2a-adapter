"""Pi RPC and Antigravity process lifecycles through the real CLI and A2A server."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import sys
import uuid
from pathlib import Path

from a2a_adapter.base_adapter import _STOPPED_NOTE
from tests.omp_fake import FAKE_SCRIPT, FakeOmp

from .contracts import (
    expect_card,
    expect_failure,
    expect_one_conversation,
    expect_reply,
    expect_stream,
    expect_user_error,
    raw_part,
)
from .harness import (
    Server,
    Workspace,
    cancel_mid_stream,
    check,
    cli_args,
    client_for,
    expect,
    is_alive,
    send,
    status_text,
    stream,
)


def rpc_executable(ws: Workspace, fake: FakeOmp) -> Path:
    # Mark argv with this run's temp path so cleanup can distinguish reused PIDs.
    ws.track_pids(fake.dir / "pids")
    script = fake.dir / "rpc.py"
    script.symlink_to(FAKE_SCRIPT)
    return ws.wrapper(f"{fake.dir.parent.name}-rpc", [sys.executable, str(script)])


def _fake_pi(ws: Workspace) -> FakeOmp:
    # The JSONL commands and deltas are shared. Pi has no unsolicited ready frame
    # and ends turns with agent_settled rather than omp's prompt_result.
    settled = {"frame": {"type": "agent_settled"}}
    return FakeOmp(
        ws.root / "pi",
        {
            "startup": {"no_ready": True},
            "prompts": {
                "*": [{"reply": {}}, {"delta": "all "}, {"delta": "clear"}, settled],
                # Two deltas so the executor can release the first before the cancel.
                "slow": [
                    {"reply": {}},
                    {"spawn_moved": "moved"},
                    {"delta": "partial"},
                    {"delta": "pending"},
                    {"hang": True},
                ],
                "crash": [{"reply": {}}, {"exit": 3}],
                # Never quiet for a full timeout, but the whole turn must time out.
                "drip": [{"reply": {}}] + [{"delta": "tick"}, {"sleep": 0.2}] * 12 + [settled],
                # Pi 1.10.0 runs each tool command outside its own process group.
                "tool": [{"reply": {}}, {"spawn_detached": "tool"}, {"hang": True}],
            },
        },
    )


async def scenario_pi(ws: Workspace) -> None:
    fake = _fake_pi(ws)
    timeout = 1.5
    args = cli_args(
        "pi",
        ws,
        "--session-id",
        "fake-session",  # The session returned by the fake's get_state.
        "--session-dir",
        str(ws.root / "pi-sessions"),
        "--timeout",
        str(timeout),
        executable=rpc_executable(ws, fake),
    )
    context = uuid.uuid4().hex
    async with Server(ws, args, fake.env) as server, client_for(server) as client:
        async with check("pi: first turn starts RPC, streaming reuses it"):
            await expect_card(client, streaming=True)
            expect(not fake.pids, "Pi started before the first message")
            await expect_reply(client, "first", "all clear", context_id=context)
            await expect_stream(client, "second", "all clear", context_id=context)
            argv = fake.argv
            expect(argv[argv.index("--mode") + 1] == "rpc", f"not in RPC mode: {argv}")
            commands = [frame["type"] for frame in fake.received()]
            expect(commands == ["get_state", "prompt", "prompt"], f"RPC commands: {commands}")
            expect(len(fake.pids) == 1, f"expected one Pi process: {fake.pids}")

        async with check("pi: a second conversation fails with the reason; the first goes on"):
            await expect_one_conversation(client, context, "all clear")

        async with check("pi: cancel stops Pi and all its processes; the same session goes on"):
            ws.track_pids(fake.dir / "moved")
            ws.track_pids(fake.dir / "moved-command")
            pid = fake.pid
            await cancel_mid_stream(ws, client, "slow", context_id=context)
            # Pi kills its command on SIGTERM, but not a child that left the command's group.
            pids = [pid, fake.child_pid("moved-command"), fake.child_pid("moved")]
            alive = await ws.wait_dead(pids)
            expect(not alive, f"processes of Pi survived the cancel: {alive} of {pids}")
            await expect_reply(client, "after cancel", "all clear", context_id=context)
            await expect_reply(client, "one more", "all clear", context_id=context)
            prompts = [frame["message"] for frame in fake.received("prompt")]
            want = ["slow", _STOPPED_NOTE + "after cancel", "one more"]
            expect(prompts[-3:] == want, f"the stopped request was not named once: {prompts}")
            argv = fake.argv
            expect(argv[argv.index("--session-id") + 1] == "fake-session", f"lost session: {argv}")

        async with check("pi: crash after acceptance fails without replay; next turn restarts"):
            starts = len(fake.pids)
            await expect_failure(client, "crash", context_id=context)
            await expect_reply(client, "after crash", "all clear", context_id=context)
            prompts = [frame["message"] for frame in fake.received("prompt")]
            expect(prompts.count("crash") == 1, f"unexpected crash attempts: {prompts}")
            expect(len(fake.pids) == starts + 1, f"expected one restart: {fake.pids}")

        async with check("pi: a busy turn times out and retires the process"):
            pid = fake.pid
            task = await send(client, "drip", context_id=context)
            status = task["status"]
            expect(status["state"] == "TASK_STATE_FAILED", f"state {status}")
            error = f"Agent execution failed: Pi turn timed out after {timeout} seconds"
            expect(status_text(status) == error, f"unexpected timeout: {status}")
            expect(not await ws.wait_dead([pid]), f"Pi {pid} survived timeout")
            await expect_reply(client, "after timeout", "all clear", context_id=context)

        async with check("pi: shutdown stops the idle RPC process"):
            expect(is_alive(fake.pid), "Pi exited before shutdown")
            expect(await server.stop(), "server did not stop on SIGINT")
            alive = await ws.wait_dead(fake.pids)
            expect(not alive, f"Pi processes still alive after shutdown: {alive}")

    async with Server(ws, args, fake.env) as server, client_for(server) as client:
        async with check("pi: shutdown mid-run stops Pi and its tool command"):
            ws.track_pids(fake.dir / "tool")
            streaming = asyncio.create_task(stream(client, "tool", []))
            try:
                tool = await fake.wait_child("tool")
                expect(await server.stop(), "server did not stop on SIGINT")
                alive = await ws.wait_dead([*fake.pids, tool])
                expect(not alive, f"Pi processes still alive after shutdown: {alive}")
            finally:
                streaming.cancel()
                await asyncio.gather(streaming, return_exceptions=True)


async def scenario_antigravity(ws: Workspace) -> None:
    script = ws.root / "fake_agy.py"
    script.symlink_to(Path(__file__).with_name("fake_agy.py"))
    executable = ws.wrapper("fake-agy", [sys.executable, str(script)])
    args = cli_args("antigravity", ws, executable=executable)
    async with Server(ws, args) as server, client_for(server) as client:
        async with check("antigravity: literal prompts, streamed resume and isolated contexts"):
            await expect_card(client, streaming=True)
            first = await expect_reply(client, "--help", "new: --help")
            prompt = "/review two words\nnext line"
            await expect_stream(client, prompt, f"resumed: {prompt}", context_id=first["contextId"])
            await expect_reply(client, "other", "new: other")

        async with check("antigravity: a message that is too long fails with the reason"):
            reason = (
                "The message is too long for the Antigravity CLI: its text and the list of "
                "attached files can take at most 131063 bytes. Shorten the message and send it "
                "again."
            )
            await expect_user_error(client, "x" * 131064, reason)

        async with check("antigravity: cancel kills agy and its detached tool"):
            await cancel_mid_stream(ws, client, "agy-cancel", tag="agy-cancel")

        async with check("antigravity: shutdown kills agy and its detached tool"):
            streaming = asyncio.create_task(stream(client, "agy-shutdown", []))
            try:
                leader, tool = await ws.pids("agy-shutdown")
                expect(os.getsid(tool) == tool, "tool did not start in its own session")
                expect(await server.stop(), "server did not stop on SIGINT")
                alive = await ws.wait_dead([leader, tool])
                expect(not alive, f"agy processes still alive after shutdown: {alive}")
            finally:
                streaming.cancel()
                await asyncio.gather(streaming, return_exceptions=True)

    await _antigravity_files(ws, executable)


async def _antigravity_files(ws: Workspace, executable: Path) -> None:
    """Text file input; --debug and exposed errors are the most talkative settings."""
    contents = [b"private-agy-notes-51c3\n", "private-agy-rows-51c3,\u503c\r\n".encode()]
    parts = [raw_part(contents[0], "text/markdown"), raw_part(contents[1], "text/csv")]
    digests = " ".join(hashlib.sha256(data).hexdigest() for data in contents)
    record = ws.fake_state / "agy-file-dirs"

    def expect_removed(turns: int) -> None:
        """agy saw a directory of its own in every turn so far, and none is left."""
        folders = record.read_text().splitlines()
        expect(len(set(folders)) == len(folders) == turns, f"file directories: {folders}")
        left = [folder for folder in folders if Path(folder).exists()]
        expect(not left and not list(ws.cwd.glob(".a2a-files-*")), f"files left: {left}")

    def prompt(text: str) -> list[dict]:
        return [{"text": text}, *parts]

    args = cli_args(
        "antigravity",
        ws,
        "--file-input",
        "--expose-error-details",
        executable=executable,
        debug=True,
    )
    async with Server(ws, args) as server, client_for(server) as client:
        async with check("antigravity: files reach agy byte for byte and are removed"):
            card = await expect_card(client, streaming=True)
            modes = card["defaultInputModes"]
            expect(modes[0] == "text" and len(modes) == 8, f"input modes: {modes}")
            expect("text/markdown" in modes and "text/csv" in modes, f"input modes: {modes}")
            first = await expect_reply(client, prompt("read"), f"new: {digests}")
            expect_removed(1)
            await expect_stream(
                client, prompt("again"), f"resumed: {digests}", context_id=first["contextId"]
            )
            expect_removed(2)

        async with check("antigravity: a failed file turn cleans up and hides agy's text"):
            task = await send(client, prompt("agy-file-fail"))
            expect(task["status"]["state"] == "TASK_STATE_FAILED", f"state {task['status']}")
            error = status_text(task["status"])
            expected = "Agent execution failed: Antigravity file request failed (RuntimeError)"
            expect(error == expected, f"unexpected error: {error!r}")
            expect_removed(3)

        async with check("antigravity: cancel kills agy, then removes the files"):
            tag = "agy-file-cancel"
            await cancel_mid_stream(ws, client, prompt(tag), tag=tag)
            expect_removed(4)

        async with check("antigravity: shutdown kills agy, then removes the files"):
            tag = "agy-file-shutdown"
            streaming = asyncio.create_task(stream(client, prompt(tag), []))
            try:
                pids = await ws.pids(tag)
                expect(await server.stop(), "server did not stop on SIGINT")
                alive = await ws.wait_dead(pids)
                expect(not alive, f"agy processes still alive after shutdown: {alive}")
                expect_removed(5)
            finally:
                streaming.cancel()
                await asyncio.gather(streaming, return_exceptions=True)

        async with check("antigravity: the debug log holds no file path or content"):
            log = server.log_path.read_text(errors="replace")
            expect("agy-file-fail" in log, "the debug log is missing the prompts")
            private = [".a2a-files-", "private-agy-notes-51c3", "private-agy-rows-51c3"]
            private += [base64.b64encode(data).decode() for data in contents]
            found = [value for value in private if value in log]
            expect(not found, f"private data in the server log: {found}")
