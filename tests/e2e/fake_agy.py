"""Offline agy stream-json executable, including a terminal tool in its own session."""

import argparse
import json
import subprocess
import sys

from tests.e2e.fake_agent import STATE, record_pids

CONVERSATION = "fake-agy-conversation"


def emit(event: str, **data) -> None:
    print(json.dumps({"event": event, **data}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output-format", choices=["stream-json"], required=True)
    parser.add_argument("--disable-slash-commands", action="store_true", required=True)
    parser.add_argument("--dangerously-skip-permissions", action="store_true")
    parser.add_argument("--conversation", choices=[CONVERSATION])
    parser.add_argument("--print", required=True, dest="prompt")
    args = parser.parse_args()

    emit("init", conversation_id=CONVERSATION)
    child = None
    if args.prompt in ("agy-cancel", "agy-shutdown"):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)", str(STATE)],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        record_pids(args.prompt, child)

    prefix = "resumed: " if args.conversation else "new: "
    for delta in (prefix, args.prompt):
        emit("step_update", step_update={"step_type": "agent_response", "text_delta": delta})
    if child:
        child.wait()
    emit("result", result={"status": "SUCCESS", "conversation_id": CONVERSATION})


if __name__ == "__main__":
    main()
