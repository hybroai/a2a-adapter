"""Offline agy stream-json executable, including a terminal tool in its own session.

With a file list in the prompt, it opens each path from its own working
directory, records the files' directory in ``$FAKE_AGENT_STATE/agy-file-dirs``
(one per line) and replies with their SHA-256 digests instead of the prompt.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from tests.e2e.fake_agent import STATE, record_pids, start_tool

CONVERSATION = "fake-agy-conversation"
BLOCKING = ("agy-cancel", "agy-shutdown", "agy-file-cancel", "agy-file-shutdown", "agy-out-cancel")
FILE_LINE = re.compile(r"^- (\.a2a-files-[^/\s]+/\d+\.\w+)$", re.MULTILINE)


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
    tag = args.prompt.split("\n", 1)[0]
    reply = args.prompt
    files = [Path(path) for path in FILE_LINE.findall(args.prompt)]
    if files:
        with open(STATE / "agy-file-dirs", "a") as record:
            record.write(f"{files[0].parent.resolve()}\n")
        reply = " ".join(hashlib.sha256(path.read_bytes()).hexdigest() for path in files)
    if match := re.search(r"`(\.a2a-out-[^/`]+/files)`", args.prompt):
        folder = Path(match[1])
        reply = tag
        data = files[0].read_bytes() if files else b"private-agy-export,17\n"
        (folder / "report.csv").write_bytes(data)
        if tag == "agy-export-only":
            emit("step_update", step_update={"step_type": "agent_response", "text_delta": "\n"})
            emit("result", result={"status": "SUCCESS", "conversation_id": CONVERSATION})
            return
        if tag == "agy-export-mixed":
            (folder / "link").symlink_to(files[0].resolve())
    if tag == "agy-file-fail":
        private = f"{files[0].resolve()}: {files[0].read_text()}"
        print(private, file=sys.stderr, flush=True)
        emit("result", result={"status": "ERROR", "error": private})
        sys.exit(3)

    child = None
    if tag in BLOCKING:
        child = start_tool()
        record_pids(tag, child)

    prefix = "resumed: " if args.conversation else "new: "
    for delta in (prefix, reply):
        emit("step_update", step_update={"step_type": "agent_response", "text_delta": delta})
    if child:
        child.wait()
    emit("result", result={"status": "SUCCESS", "conversation_id": CONVERSATION})


if __name__ == "__main__":
    main()
