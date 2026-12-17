"""OpenClaw and headless dsh CLI dialects for the HTTP checks."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from .fake_agent import STATE, record_pids, start_child, write_json

PNG = "https://cdn.example.com/chart.png"
PDF = "https://cdn.example.com/report.pdf"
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


def openclaw_session(argv: list[str]) -> Path:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("command", choices=["agent"])
    parser.add_argument("--local", action="store_true", required=True)
    parser.add_argument("--json", action="store_true", required=True)
    parser.add_argument("--message-file", choices=["-"], required=True)
    parser.add_argument("--agent", choices=["reviewer"], required=True)
    parser.add_argument("--thinking", choices=["medium"], required=True)
    parser.add_argument("--session-id", required=True)
    session = parser.parse_args(argv).session_id
    if not re.fullmatch(r"verify-[a-z0-9_-]{1,57}", session):
        parser.error(f"invalid session ID: {session}")
    return STATE / "openclaw" / session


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
        session = openclaw_session(argv)

    prompt = sys.stdin.read()
    if prompt == "hang":
        record_pids("dsh-headless-cancel" if headless else "openclaw-cancel", start_child())
        time.sleep(60)
        return 1
    if headless:
        if prompt == "fail":
            print("partial output")
            print("private CLI error", file=sys.stderr)
            return 1
        if prompt != "empty":
            print(f"headless: {prompt}")
    elif prompt == "fail":
        print(json.dumps({"meta": {"error": "private error"}, "payloads": [{"text": "partial"}]}))
    elif prompt in MEDIA_OUTPUTS:
        print(json.dumps(MEDIA_OUTPUTS[prompt]))
    else:
        previous = json.loads(session.read_text()) if session.exists() else "none"
        write_json(session, prompt)
        print(json.dumps({"payloads": [{"text": f"previous: {previous}"}, {"text": prompt}]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
