"""Synchronous SDK boundary, imported only by the dsh E2E server."""

import threading
from types import SimpleNamespace

from .errors import JsonRpcError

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


class Session:
    def __init__(self, closed, session_id, *, resumed):
        self.closed = closed
        self.id = session_id
        self.resumed = resumed

    def run(self, prompt, *, on_notification=None):
        if self.closed.is_set():
            raise RuntimeError("closed runtime")
        if prompt == "fail":
            reason = {"error": {"code": "provider", "message": "private failure"}}
            event = {"type": "turn/end", "data": {"reason": reason}}
            return SimpleNamespace(final_response="", finish_reason="failed", events=[event])
        if prompt in ("stream", "hang"):
            on_notification(_notification("other-session", "unrelated"))
            on_notification(_notification(self.id, "checking"))
            # The executor holds the latest message until another arrives or the turn ends.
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
