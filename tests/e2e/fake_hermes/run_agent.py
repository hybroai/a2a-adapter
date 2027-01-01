"""Stands in for Hermes's agent, for the parts that HermesAdapter uses."""

import base64
import hashlib
import re
import threading
import time
from pathlib import Path

from hermes_constants import get_hermes_home
from terminal_backends.credential_files import SANDBOX_HOME

REACTION = 0.5  # how long a real agent can need to notice an interrupt


def _seen(message) -> tuple[str, list[str], list[Path]]:
    """The message's text, what it holds as ``kind:digest`` in order, and its files."""
    parts = [{"type": "text", "text": message}] if isinstance(message, str) else message
    text, seen, paths = "", [], []
    for part in parts:
        if part["type"] == "text":
            text = part["text"]
            for listed in re.findall(r"^- (.+)$", text, re.MULTILINE):
                path = Path(listed.replace(SANDBOX_HOME, str(get_hermes_home())))
                paths.append(path)
                seen.append(f"{path.suffix}:{hashlib.sha256(path.read_bytes()).hexdigest()}")
        else:
            kind, data = re.fullmatch(r"data:(.+);base64,(.+)", part["image_url"]["url"]).groups()
            seen.append(f"{kind}:{hashlib.sha256(base64.b64decode(data)).hexdigest()}")
    return text, seen, paths


class AIAgent:
    def __init__(self, *, session_id, session_db, platform, **_options):
        assert platform == "a2a"
        self._session_id = session_id
        self._db = session_db
        self._interrupted = threading.Event()

    def interrupt(self):
        self._interrupted.set()

    def run_conversation(
        self, user_message, conversation_history=None, task_id=None, stream_callback=None
    ):
        assert task_id == self._session_id
        text, seen, paths = _seen(user_message)
        command = text.split("\n")[0]
        if command == "fail":
            error = f"private error about {paths}"
            return {"failed": True, "error": error, "final_response": f"Error: {error}"}
        if command == "hang":
            if stream_callback:
                stream_callback("working")
            self._interrupted.wait(30)
            time.sleep(REACTION)
            kept = all(path.is_file() for path in paths)
            (get_hermes_home() / "ended").write_text("files kept" if kept else "files gone")
            return {"interrupted": True, "final_response": "Operation interrupted."}
        said = " ".join(seen) or command
        previous = [entry["content"] for entry in conversation_history or []]
        self._db.append(self._session_id, said)
        return {"final_response": f"previous: {previous[-1] if previous else 'none'}\n\n{said}"}
