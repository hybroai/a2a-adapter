"""Synchronous SDK boundary, imported only by the dsh E2E server."""

import base64
import hashlib
import json
import os
import re
import threading
from pathlib import Path
from types import SimpleNamespace

from .errors import JsonRpcError

_FILE_LIST = "\n\nThe user attached these files"

# Session history outlives a runtime but not the server process.
_history: dict[str, str] = {}


class DeepSeekHarness:
    def __init__(self, **options):
        self.closed = threading.Event()

    def resume_session(self, session_id):
        if session_id not in _history:
            raise JsonRpcError(f'session "{session_id}" not found')
        return Session(self.closed, session_id, resumed=True)

    def start_session(self, session_id):
        if session_id in _history:
            raise JsonRpcError("session already exists")
        return Session(self.closed, session_id, resumed=False)

    def close(self):
        self.closed.set()


def _notification(session_id, text):
    content = [{"type": "reasoning", "text": "private"}, {"type": "text", "text": text}]
    event = {"type": "assistant/message", "data": {"message": {"content": content}}}
    return SimpleNamespace(
        method="session.event", payload={"sessionId": session_id, "event": event}
    )


def _take_files(prompt):
    """Cut the file list off the last text block; return each listed file's path and content."""
    files = []
    for block in prompt if isinstance(prompt, list) else ():
        if block["type"] != "text":
            continue
        block["text"], found, listed = block["text"].partition(_FILE_LIST)
        for line in listed.splitlines()[1:] if found else ():
            path = line.removeprefix("- ")
            if not os.path.isabs(path):
                raise ValueError("expected absolute file paths")
            with open(path, "rb") as file:
                files.append((path, file.read()))
    return files


def _record_prompt(path, prompt, resumed, files):
    """Check rc2 Session.run blocks independently; persist only MIME and digests."""
    record = {"resume": resumed}
    if files:
        record["files"] = [
            [os.path.splitext(name)[1], hashlib.sha256(data).hexdigest()] for name, data in files
        ]
    try:
        if isinstance(prompt, str):
            record["text"] = hashlib.sha256(prompt.encode()).hexdigest()
            return
        if not isinstance(prompt, list):
            raise ValueError("expected a list of SDK blocks")
        blocks = []
        for block in prompt:
            if block["type"] == "text" and block.keys() == {"type", "text"}:
                blocks.append(["text", hashlib.sha256(block["text"].encode()).hexdigest()])
            elif block["type"] == "image" and block.keys() == {"type", "mimeType", "data"}:
                data = base64.b64decode(block["data"].encode("ascii"), validate=True)
                blocks.append(["image", block["mimeType"], hashlib.sha256(data).hexdigest()])
            else:
                raise ValueError("unexpected SDK block")
        record["blocks"] = blocks
    finally:
        # Even a malformed attempt must count when checking rejection or replay.
        with open(path, "a", encoding="utf-8") as log:
            print(json.dumps(record), file=log)


def _export(prompt, cwd):
    text = prompt if isinstance(prompt, str) else prompt.pop()["text"]
    folder = Path(re.search(r"`([^`]+\.a2a-out-[^`]+)`", text)[1])
    if (
        not folder.is_absolute()
        or folder.parent.parent != Path(cwd).resolve()
        or folder.name != "files"
    ):
        raise ValueError("Expected an absolute outbox in the working directory")
    (folder / "report.csv").write_bytes(b"item,qty\nprivate-export,17\n")
    if isinstance(prompt, list):
        if len(_take_files(prompt)) != 1:
            raise ValueError("Missing input file")
        return "stream"
    return text.splitlines()[0]


class Session:
    def __init__(self, closed, session_id, *, resumed):
        self.closed = closed
        self.id = session_id
        self.resumed = resumed

    def run(self, prompt, *, on_notification=None):
        if self.closed.is_set():
            raise RuntimeError("closed runtime")
        if cwd := os.environ.get("FAKE_DSH_OUTPUT_CWD"):
            prompt = _export(prompt, cwd)
            if prompt == "file-only":
                _history[self.id] = prompt
                return SimpleNamespace(final_response="", finish_reason="completed", events=[])
        if path := os.environ.get("FAKE_DSH_INPUT_LOG"):
            files = _take_files(prompt)
            _record_prompt(path, prompt, self.resumed, files)
            if isinstance(prompt, list):
                control = prompt[0].get("text")
                if control == "fail":
                    on_notification(_notification(self.id, "partial"))
                    detail = f"private-dsh-error: {files} {prompt[1:]}"
                    reason = {"error": {"code": "attachment", "message": detail}}
                    event = {"type": "turn/end", "data": {"reason": reason}}
                    return SimpleNamespace(
                        final_response="partial", finish_reason="failed", events=[event]
                    )
                prompt = "hang" if control == "hang" else "stream"
        if prompt == "fail":
            reason = {"error": {"code": "provider", "message": "private failure"}}
            event = {"type": "turn/end", "data": {"reason": reason}}
            return SimpleNamespace(final_response="", finish_reason="failed", events=[event])
        if prompt in ("stream", "hang"):
            on_notification(_notification("other-session", "unrelated"))
            on_notification(_notification(self.id, "checking"))
            on_notification(_notification(self.id, "ready"))
            if prompt == "hang":
                if not self.closed.wait(15):
                    raise JsonRpcError("runtime was never closed")
                raise RuntimeError("interrupted by close")
            reply = "ready"
        else:
            kind = "resumed" if self.resumed else "previous"
            reply = f"{kind}: {_history.get(self.id, 'none')}\n\n{prompt}"
        _history[self.id] = prompt
        return SimpleNamespace(final_response=reply, finish_reason="completed", events=[])
