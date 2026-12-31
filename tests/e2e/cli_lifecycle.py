"""Pi RPC and Antigravity process lifecycles through the real CLI and A2A server."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import sys
import uuid
from pathlib import Path

from a2a_adapter.base_adapter import _FAILED_NOTE, _STOPPED_NOTE
from a2a_adapter.integrations._rpc_pool import digest_name
from tests.omp_fake import (
    FAKE_SCRIPT,
    SETTLED,
    START,
    FakeOmp,
    ended,
    frames,
    pi_failure,
)

from .contracts import (
    expect_card,
    expect_failure,
    expect_one_conversation,
    expect_reply,
    expect_separate_conversations,
    expect_stream,
    expect_user_error,
    raw_part,
)
from .harness import (
    Server,
    Workspace,
    artifact_text,
    call,
    cancel_mid_stream,
    check,
    cli_args,
    client_for,
    expect,
    final_status,
    is_alive,
    send,
    status_text,
    stream,
    streamed_text,
)

_LOST_MODEL = "Connection error.: http://user:secret@proxy.test"


def rpc_executable(ws: Workspace, fake: FakeOmp) -> Path:
    # Mark argv with this run's temp path so cleanup can distinguish reused PIDs.
    ws.track_pids(fake.dir / "pids")
    script = fake.dir / "rpc.py"
    script.symlink_to(FAKE_SCRIPT)
    return ws.wrapper(f"{fake.dir.parent.name}-rpc", [sys.executable, str(script)])


async def check_parallel_conversations(
    ws: Workspace, args: list[str], fake: FakeOmp, name: str, session_flag: str, reply: str
) -> None:
    """Pi and omp: a process and a session for each conversation, also at the same time.

    The fake holds the turn "hold" open until the file "go" exists.
    """
    one, other = uuid.uuid4().hex, uuid.uuid4().hex

    def session() -> str:
        """The session of the process that started last."""
        return Path(fake.argv[fake.argv.index(session_flag) + 1]).name

    def pid_of(message: str) -> int:
        entries = [e for e in fake.log() if e["dir"] == "in"]
        return next(e["pid"] for e in entries if e["frame"].get("message") == message)

    async with Server(ws, args, fake.env) as server, client_for(server) as client:
        async with check(f"{name}: every conversation gets its own process and session"):
            before = len(fake.pids)
            await expect_reply(client, "one", reply, context_id=one)
            expect(session() == digest_name(one), f"session {session()!r} for {one}")
            await expect_separate_conversations(client, one, reply)
            expect(len(fake.pids) == before + 3, f"want 3 new processes: {fake.pids}")

        async with check(f"{name}: a cancel stops one of two running conversations"):
            holding = asyncio.create_task(
                expect_stream(client, "hold", "held on", context_id=other)
            )
            try:
                await fake.wait_log(lambda e: e["frame"].get("message") == "hold")
                expect(session() == digest_name(other), f"session {session()!r} for {other}")
                await cancel_mid_stream(ws, client, "slow", context_id=one)
                expect(not holding.done(), "the other conversation ended too")
                expect(is_alive(pid_of("hold")), "the cancel killed the other process")
                expect(pid_of("one") == pid_of("first conversation"), "the process was not reused")
                alive = await ws.wait_dead([pid_of("one")])
                expect(not alive, f"processes still alive after cancel: {alive}")
                (fake.dir / "go").touch()
                await holding
            finally:
                holding.cancel()
                await asyncio.gather(holding, return_exceptions=True)
            await expect_reply(client, "other goes on", reply, context_id=other)
            await expect_reply(client, "one goes on", reply, context_id=one)
            prompts = [frame["message"] for frame in fake.received("prompt")][-2:]
            want = ["other goes on", _STOPPED_NOTE + "one goes on"]
            expect(prompts == want, f"the note went to the wrong conversation: {prompts}")

        async with check(f"{name}: shutdown stops the processes of all conversations"):
            expect(await server.stop(), "server did not stop on SIGINT")
            alive = await ws.wait_dead(fake.pids)
            expect(not alive, f"processes still alive after shutdown: {alive}")

    async with Server(ws, args, fake.env) as server, client_for(server) as client:
        async with check(f"{name}: a conversation keeps its session after a server restart"):
            for context in (one, other):
                await expect_reply(client, "back", reply, context_id=context)
                expect(session() == digest_name(context), f"session {session()!r} for {context}")


def _fake_pi(ws: Workspace) -> FakeOmp:
    # The JSONL commands and deltas are shared. Pi has no unsolicited ready frame
    # and ends turns with agent_settled rather than omp's prompt_result.
    settled = {"frame": {"type": "agent_settled"}}
    begun = [START, "I'll run it.", ended("toolUse"), *pi_failure(_LOST_MODEL, "al", retry=True)]
    lost = [*begun, *pi_failure(_LOST_MODEL), SETTLED]
    saved = [*begun, START, "all clear", ended("stop"), SETTLED]
    lost_turn = [{"reply": {}}, *({"frame": frame} for frame in frames(lost))]
    return FakeOmp(
        ws.root / "pi",
        {
            "startup": {"no_ready": True},
            "prompts": {
                "*": [{"reply": {}}, {"delta": "all "}, {"delta": "clear"}, settled],
                "slow": [
                    {"reply": {}},
                    {"spawn_moved": "moved"},
                    {"delta": "partial"},
                    {"hang": True},
                ],
                "crash": [{"reply": {}}, {"exit": 3}],
                "lost": lost_turn,
                _FAILED_NOTE + "lost": lost_turn,
                "saved": [{"reply": {}}, *({"frame": frame} for frame in frames(saved))],
                "hold": [{"reply": {}}, {"delta": "held "}, {"until_file": "go"}, {"delta": "on"}]
                + [settled],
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
    executable = rpc_executable(ws, fake)
    sessions = ("--session-dir", str(ws.root / "pi-sessions"))
    args = cli_args("pi", ws, *sessions, "--timeout", str(timeout), executable=executable)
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
            session = argv[argv.index("--session-id") + 1]
            expect(session == digest_name(context), f"lost session: {argv}")

        async with check("pi: crash after acceptance fails without replay; next turn restarts"):
            starts = len(fake.pids)
            await expect_failure(client, "crash", context_id=context)
            await expect_reply(client, "after crash", "all clear", context_id=context)
            prompts = [frame["message"] for frame in fake.received("prompt")]
            expect(prompts.count("crash") == 1, f"unexpected crash attempts: {prompts}")
            expect(len(fake.pids) == starts + 1, f"expected one restart: {fake.pids}")

        async with check("pi: a turn that lost its model fails once; a retry of Pi's saves it"):
            pid = fake.pid
            await expect_failure(client, "lost", context_id=context)
            events: list = []
            await stream(client, "lost", events, context_id=context)
            status = final_status(events)
            expect(status["state"] == "TASK_STATE_FAILED", f"state {status}")
            expect(_LOST_MODEL not in str(events), f"the client got Pi's error: {events}")
            text = streamed_text(events)  # of the last message that had any
            expect(text == "al", f"the sent text did not stay: {text!r}")
            expect(_LOST_MODEL in server.log_path.read_text(), "the log does not say why")
            for text in ("after lost", "saved", "after saved"):
                await expect_reply(client, text, "all clear", context_id=context)
            prompts = [frame["message"] for frame in fake.received("prompt")]
            want = ["lost", _FAILED_NOTE + "lost", _FAILED_NOTE + "after lost"]
            want += ["saved", "after saved"]
            expect(prompts[-5:] == want, f"the failed request was not named once: {prompts}")
            expect(fake.pid == pid, "Pi was restarted")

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

    args = cli_args("pi", ws, *sessions, executable=executable)
    await check_parallel_conversations(ws, args, fake, "pi", "--session-id", "all clear")

    args = cli_args("pi", ws, *sessions, "--session-id", "mine", executable=executable)
    async with Server(ws, args, fake.env) as server, client_for(server) as client:
        async with check("pi: --session-id serves one conversation and refuses a second one"):
            await expect_reply(client, "first", "all clear", context_id=context)
            await expect_one_conversation(client, context, "all clear")
            argv = fake.argv
            expect(argv[argv.index("--session-id") + 1] == "mine", f"wrong session: {argv}")


async def scenario_rpc_file_output(ws: Workspace) -> None:
    """Pi and omp: the process outlives the turn, its outbox does not."""
    for name in ("pi", "omp"):
        await _rpc_output(ws, name)


async def _rpc_output(ws: Workspace, name: str) -> None:
    data = "item,qty\nprivate-rpc-export,17\n"
    exported = {**raw_part(data.encode(), "text/csv"), "filename": "report.csv"}
    ack, export = {"reply": {}}, {"export": {"report.csv": data}}
    error = "private-rpc-error"
    if name == "pi":
        ending = [{"frame": SETTLED}]
        failing = [{"frame": ended("error", error)}, *ending]
    else:
        ending = [{"result": {}}]
        failing = [{"result": {"status": "error", "error": {"message": error}}}]
    fake = FakeOmp(
        ws.root / f"{name}-output",
        {
            "startup": {"no_ready": name == "pi"},
            "prompts": {
                "only": [ack, export, *ending],
                "mixed": [
                    ack,
                    {"frame": START},
                    {"delta": "checking"},
                    export,
                    {"export": {"nested": None}},
                    {"frame": START},
                    {"delta": "ready"},
                    *ending,
                ],
                "fail": [ack, export, {"delta": "partial"}, *failing],
                "slow": [ack, export, {"delta": "partial"}, {"until_abort": True}],
                "*": [ack, {"delta": "ok"}, *ending],
            },
        },
    )
    sessions = ("--session-dir", str(ws.root / f"{name}-output-sessions"))
    executable = rpc_executable(ws, fake)
    args = cli_args(name, ws, "--file-output", *sessions, executable=executable, debug=True)

    def files(task):
        return [p for a in task.get("artifacts", []) for p in a["parts"] if "raw" in p]

    async with Server(ws, args, fake.env) as server, client_for(server) as client:
        async with check(f"{name}: a file without text survives GetTask"):
            card = await expect_card(client, streaming=True)
            expect("text/csv" in card["defaultOutputModes"], "missing file output mode")
            task = await send(client, "only")
            stored = await call(client, "GetTask", {"id": task["id"]})
            for result in (task, stored):
                expect(result["status"]["state"] == "TASK_STATE_COMPLETED", "export failed")
                expect(not artifact_text(result), "unexpected text for file-only result")
                expect(files(result) == [exported], "wrong file-only output")
        context = task["contextId"]

        async with check(f"{name}: a file follows the last message of a reused process"):
            events: list = []
            await stream(client, "mixed", events, context_id=context)
            expect(final_status(events)["state"] == "TASK_STATE_COMPLETED", "stream failed")
            text = "ready\n\n[Not sent: `nested` (not a regular file)]"
            expect(streamed_text(events) == text, "wrong streamed reply or skipped-file notice")
            updates = [e["artifactUpdate"] for _, e in events if "artifactUpdate" in e]
            sent = [p for u in updates for p in u["artifact"]["parts"] if "raw" in p]
            task_id = next(e["task"]["id"] for _, e in events if "task" in e)
            stored = await call(client, "GetTask", {"id": task_id})
            expect(sent == files(stored) == [exported], "wrong streamed file")
            expect(stored["history"][-1]["parts"][0]["text"] == "checking", "lost progress")
            expect(not files(await expect_reply(client, "plain", "ok", context_id=context)), "old")
            expect(len(fake.pids) == 1, f"expected one process: {fake.pids}")

        async with check(f"{name}: filtered, failed and canceled turns send no files"):
            filtered = await send(client, "mixed", accepted_output_modes=["image/png"])
            expect(filtered["status"]["state"] == "TASK_STATE_COMPLETED", "filter failed")
            expect(not files(filtered), "sent a file the client does not accept")
            failed = await send(client, "fail")
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", "success after failure")
            expect(not files(failed), "failed turn returned a file")
            await cancel_mid_stream(ws, client, "slow", context_id=context)
            expect(not await ws.wait_dead([fake.pids[0]]), "the process survived the cancel")
            expect(not list(ws.cwd.glob(".a2a-out-*")), "outbox left behind")
            await expect_reply(client, "after cancel", "ok", context_id=context)

    async with check(f"{name}: output data and outbox paths stay out of the debug log"):
        log = server.log_path.read_text(errors="replace")
        for private in (".a2a-out-", "private-rpc-export", error, exported["raw"]):
            expect(bool(log) and private not in log, "private output in debug log")


async def scenario_rpc_files(ws: Workspace) -> None:
    """Pi and omp: text files reach the agent, and are gone before its process is."""
    for name in ("pi", "omp"):
        await _rpc_files(ws, name)


async def _rpc_files(ws: Workspace, name: str) -> None:
    marker, error = "private-rpc-file", "private-rpc-error"
    data = f"a,b\n{marker},1\n".encode()
    csv, digest = raw_part(data, "text/csv"), f".csv:{hashlib.sha256(data).hexdigest()[:12]}"
    ack, read = {"reply": {}}, {"read_files": True}
    if name == "pi":
        ending = [{"frame": SETTLED}]
        failing = [{"frame": ended("error", error)}, *ending]
    else:
        ending = [{"result": {}}]
        failing = [{"result": {"status": "error", "error": {"message": error}}}]
    fake = FakeOmp(
        ws.root / f"{name}-files",
        {
            "startup": {"no_ready": name == "pi"},
            "prompts": {
                "read": [ack, read, *ending],
                "fail": [ack, read, {"stderr": error}, *failing],
                "slow": [ack, read, {"until_abort": True}],
                "*": [ack, {"delta": "ok"}, *ending],
            },
        },
    )
    sessions = ("--session-dir", str(ws.root / f"{name}-files-sessions"))
    executable = rpc_executable(ws, fake)
    args = cli_args(name, ws, "--file-input", *sessions, executable=executable, debug=True)

    async def expect_removed() -> None:
        # CancelTask can publish its terminal status before the invocation has cleaned up.
        async with asyncio.timeout(5):
            while list(ws.cwd.glob(".a2a-files-*")):
                await asyncio.sleep(0.02)

    async with Server(ws, args, fake.env) as server, client_for(server) as client:
        async with check(f"{name}: text files reach a reused process and are removed"):
            modes = (await expect_card(client, streaming=True))["defaultInputModes"]
            expect(modes[0] == "text" and len(modes) == 8, f"input modes: {modes}")
            await expect_reply(client, [{"text": "read"}, csv], digest, context_id="files")
            await expect_removed()
            await expect_stream(client, [csv, {"text": "read"}], digest, context_id="files")
            await expect_removed()
            await expect_reply(client, "plain", "ok", context_id="files")
            expect(len(fake.pids) == 1, f"expected one process: {fake.pids}")

        async with check(f"{name}: a refused, failed or canceled file turn leaves no files"):
            sent = len(fake.received("prompt"))
            refused = await send(client, [{"text": "read"}, raw_part(b"%PDF-", "application/pdf")])
            expect("unsupported file MIME" in status_text(refused["status"]), f"{refused}")
            expect(len(fake.received("prompt")) == sent, "a refused message reached the agent")
            failed = await send(client, [{"text": "fail"}, csv], context_id="files")
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", "success after failure")
            await expect_removed()
            pid = fake.pids[0]
            await cancel_mid_stream(ws, client, [{"text": "slow"}, csv], context_id="files")
            expect(not await ws.wait_dead([pid]), "the process survived the cancel")
            await expect_removed()
            await expect_reply(client, "after cancel", "ok", context_id="files")

        async with check(f"{name}: stopping the server mid-turn removes the files"):
            running = asyncio.create_task(stream(client, [{"text": "slow"}, csv], []))
            try:
                async with asyncio.timeout(5):
                    while not list(ws.cwd.glob(".a2a-files-*/0.csv")):
                        await asyncio.sleep(0.02)
            finally:
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)
            expect(await server.stop(), "server did not stop on SIGINT")
            expect(not list(ws.cwd.glob(".a2a-files-*")), "files left after the shutdown")

    async with check(f"{name}: file data and paths stay out of the debug log"):
        log = server.log_path.read_text(errors="replace")
        for private in (".a2a-files-", marker, error, csv["raw"]):
            expect(bool(log) and private not in log, "private input in debug log")


def agy_executable(ws: Workspace) -> Path:
    script = ws.root / "fake_agy.py"
    script.symlink_to(Path(__file__).with_name("fake_agy.py"))
    return ws.wrapper("fake-agy", [sys.executable, str(script)])


async def scenario_antigravity(ws: Workspace) -> None:
    executable = agy_executable(ws)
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
    await _antigravity_output(ws, executable)


async def _antigravity_output(ws: Workspace, executable: Path) -> None:
    args = cli_args(
        "antigravity", ws, "--file-input", "--file-output", executable=executable, debug=True
    )
    csv = raw_part(b"private-agy-export,17\n", "text/csv")

    def files(task):
        return [p for a in task.get("artifacts", []) for p in a["parts"] if "raw" in p]

    async with Server(ws, args) as server, client_for(server) as client:
        async with check("antigravity: file-only reply survives GetTask"):
            card = await expect_card(client, streaming=True)
            expect("text/csv" in card["defaultOutputModes"], "missing CSV output mode")
            task = await send(client, "agy-export-only")
            stored = await call(client, "GetTask", {"id": task["id"]})
            for result in (task, stored):
                expect(result["status"]["state"] == "TASK_STATE_COMPLETED", "export failed")
                expect(not artifact_text(result), "unexpected text for file-only result")
                expect(files(result) == [{**csv, "filename": "report.csv"}], "wrong CSV")

        async with check("antigravity: streamed export from an input file on resume"):
            events = []
            source = raw_part(b"private-agy-copy,42\n", "text/csv")
            parts = [{"text": "agy-export-mixed"}, source]
            await stream(client, parts, events, context_id=task["contextId"])
            expect(final_status(events)["state"] == "TASK_STATE_COMPLETED", "stream failed")
            text = "resumed: agy-export-mixed\n\n[Not sent: `link` (not a regular file)]"
            expect(streamed_text(events) == text, "wrong streamed reply or skipped-file notice")
            updates = [e["artifactUpdate"] for _, e in events if "artifactUpdate" in e]
            sent = [p for u in updates for p in u["artifact"]["parts"] if "raw" in p]
            task_id = next(e["task"]["id"] for _, e in events if "task" in e)
            stored = await call(client, "GetTask", {"id": task_id})
            expect(sent == files(stored) == [{**source, "filename": "report.csv"}], "wrong file")

        async with check("antigravity: filtered, failed and canceled runs leave no files"):
            filtered = await send(client, "export", accepted_output_modes=["image/png"])
            expect(filtered["status"]["state"] == "TASK_STATE_COMPLETED", "filter failed")
            expect(not files(filtered) and artifact_text(filtered) == "new: export", "filter")
            only = await send(client, "agy-export-only", accepted_output_modes=["image/png"])
            expect(only["status"]["state"] == "TASK_STATE_FAILED", "newline bypassed filtering")
            expect(not only.get("artifacts"), "unexpected content after filtering")
            failed = await send(client, [{"text": "agy-file-fail"}, csv])
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", "expected failure")
            expect(not files(failed), "sent partial files")
            tag = "agy-out-cancel"
            await cancel_mid_stream(ws, client, tag, tag=tag)
            expect(not list(ws.cwd.glob(".a2a-out-*")), "outbox left after cancel")
            expect(not list(ws.cwd.glob(".a2a-files-*")), "inputs left behind")

    async with check("antigravity: no output data or outbox paths in debug logs"):
        log = server.log_path.read_text(errors="replace")
        for private in (".a2a-out-", "private-agy-export", "private-agy-copy", csv["raw"]):
            expect(bool(log) and private not in log, "file data in logs")


async def _antigravity_files(ws: Workspace, executable: Path) -> None:
    """PDF and text file input; --debug and exposed errors are the most talkative settings.

    CI runs this without Pillow: PDFs need no extra.
    """
    contents = [b"private-agy-notes-51c3\n", "private-agy-rows-51c3,\u503c\r\n".encode()]
    contents.append(b"%PDF-1.7\n% private-agy-pdf-51c3\n%%EOF\n")
    types = ["text/markdown", "text/csv", "application/pdf"]
    parts = [raw_part(data, mime) for data, mime in zip(contents, types, strict=True)]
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
            expect(modes[0] == "text" and len(modes) == 9, f"input modes: {modes}")
            expect(set(types) <= set(modes), f"input modes: {modes}")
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
            private.append("private-agy-pdf-51c3")
            private += [base64.b64encode(data).decode() for data in contents]
            found = [value for value in private if value in log]
            expect(not found, f"private data in the server log: {found}")
