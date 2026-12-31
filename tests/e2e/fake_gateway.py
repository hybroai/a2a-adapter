"""OpenClaw and headless dsh CLI dialects for the HTTP checks."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from .fake_agent import STATE, record_pids, start_child, start_tool, write_json

PNG = "https://cdn.example.com/chart.png"
PDF = "https://cdn.example.com/report.pdf"
PRIVATE_REASONING = "private-reasoning-3d70"  # only a failed turn with files prints it
# OpenClaw replies carrying media; none of them touches session state.
MEDIA_OUTPUTS = {
    "media-mixed": {
        "payloads": [
            {"text": "chart:"},
            {"mediaUrl": PNG, "mediaUrls": [PNG, PDF]},
            {"text": "done"},
        ]
    },
    "media-only": {"payloads": [{"mediaUrls": [PNG]}]},
    "media-local-with-text": {"payloads": [{"text": "saved", "mediaUrl": "/workspace/out.png"}]},
    "media-local-only": {"payloads": [{"mediaUrl": "/workspace/out.png"}]},
    "media-fail": {"error": "private error", "payloads": [{"mediaUrl": PNG}]},
}


# This file exists while OpenClaw's Gateway "runs".
GATEWAY = STATE / "openclaw-gateway"
# What `openclaw agent` 2026.12.23 reports when it cannot start a turn.
UNREACHABLE = (
    "Gateway not reachable at ws://127.0.0.1:18789 (ECONNREFUSED).\n"
    "Start it with `openclaw gateway run` or check `openclaw gateway status`."
)
GATEWAY_OWNS = (
    f"Cannot admit agent --local for agent state in state root {STATE}: This operation "
    "requires exclusive offline state ownership. No local mutation was attempted."
)
LOCAL_OWNS = (
    "Another local OpenClaw command (PID 1) is using your data. "
    "Wait for it to finish, then try again."
)


def openclaw_session(argv: list[str]) -> tuple[Path, bool]:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("command", choices=["agent"])
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--json", action="store_true", required=True)
    parser.add_argument("--message-file", choices=["-"], required=True)
    parser.add_argument("--agent", choices=["reviewer"], required=True)
    parser.add_argument("--thinking", choices=["medium"], required=True)
    parser.add_argument("--session-id", required=True)
    args = parser.parse_args(argv)
    session = args.session_id
    if not re.fullmatch(r"verify-[a-z0-9_-]{1,57}", session):
        parser.error(f"invalid session ID: {session}")
    return STATE / "openclaw" / session, args.local


def openclaw_admission(local: bool) -> str | None:
    """Why OpenClaw does not start this turn, if it does not."""
    if not local:
        return None if GATEWAY.exists() else UNREACHABLE
    if GATEWAY.exists():
        return GATEWAY_OWNS
    lock = os.open(STATE / "openclaw-local.lock", os.O_CREAT | os.O_RDWR)  # held until exit
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return LOCAL_OWNS
    return None


def hang_in_gateway() -> None:
    """A turn that goes on in the Gateway until the CLI aborts it there.

    Only a first SIGTERM does that: OpenClaw then removes its handler, so a
    second one ends the CLI at once, and the turn goes on, as after a SIGKILL.
    """

    def abort(*_) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        time.sleep(0.3)
        with contextlib.suppress(ProcessLookupError):
            os.kill(run, signal.SIGKILL)
        os._exit(143)

    # Started through a shell that exits, so the run does not descend from the CLI.
    sleeper = [sys.executable, "-c", "import time; time.sleep(3600)", str(STATE)]
    started = subprocess.run(
        ["sh", "-c", '"$@" >/dev/null 2>&1 & echo $!', "sh", *sleeper],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        start_new_session=True,
        check=True,
    )
    run = int(started.stdout)
    signal.signal(signal.SIGTERM, abort)
    record_pids("openclaw-gateway-run", SimpleNamespace(pid=run))
    time.sleep(60)


def openclaw_reply(prompt: str, session: Path) -> dict:
    if prompt == "fail":
        return {"meta": {"error": "private error"}, "payloads": [{"text": "partial"}]}
    if prompt in MEDIA_OUTPUTS:
        return MEDIA_OUTPUTS[prompt]
    if prompt.startswith("slow"):
        time.sleep(0.5)
    previous = json.loads(session.read_text()) if session.exists() else "none"
    write_json(session, prompt)
    return {"payloads": [{"text": f"previous: {previous}"}, {"text": prompt}]}


def headless_files(prompt: str) -> tuple[str, list[Path], Path | None]:
    """Split what the adapter appends when files are on from the user's text."""
    outbox = re.search(r"\n\nIf the user should get a file from you, .*? in `(.+?)`\.", prompt)
    if outbox:
        prompt = prompt[: outbox.start()]
    text, _, listed = prompt.partition("\n\nThe user attached these files, in this order.")
    files = [Path(path) for path in re.findall(r"^- (.+)$", listed, re.MULTILINE)]
    return text, files, Path(outbox[1]) if outbox else None


def main() -> int:
    if not Path.cwd().samefile(sys.argv[1]):
        raise SystemExit("wrong working directory")
    argv = sys.argv[2:]
    # No --session-id or positional task is accepted by this headless invocation.
    headless = argv == ["--profile", "headless"]
    if headless:
        if not Path(os.environ["DSH_HOME"]).samefile("headless-home"):
            raise SystemExit("wrong DSH_HOME")
    else:
        session, local = openclaw_session(argv)

    prompt = sys.stdin.read()
    files, outbox = [], None
    if headless:
        prompt, files, outbox = headless_files(prompt)
    if not headless and (refusal := openclaw_admission(local)):
        print(json.dumps({"ok": False, "error": {"type": "cli_error", "message": refusal}}))
        return 1
    if prompt == "hang" and not headless and not local:
        hang_in_gateway()
        return 1
    if prompt == "hang":
        tag = "dsh-headless-cancel" if headless else "openclaw-cancel"
        record_pids(tag, start_child(), start_tool())
        time.sleep(60)
        return 1
    if headless:
        if prompt == "fail":
            print("partial output")
            print("private CLI error", file=sys.stderr)
            for path in files:
                print(f"dsh: reasoning:\n{PRIVATE_REASONING} {path}", file=sys.stderr)
            return 1
        if outbox and prompt in ("convert", "file only"):
            data = b"".join(path.read_bytes() for path in files)
            (outbox / "report.csv").write_bytes(data or b"a,b\n")
        if prompt == "inspect":
            seen = [f"{p.suffix}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in files]
            prompt = " ".join(seen)
        # A completed run in which the agent wrote no text prints an empty line.
        print("" if prompt in ("empty", "file only") else f"headless: {prompt}")
    else:
        reply = openclaw_reply(prompt, session)
        print(json.dumps(reply if local else {"runId": "r", "status": "ok", "result": reply}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
