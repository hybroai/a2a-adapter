"""A fake ``omp --mode rpc`` for the omp adapter tests, and helpers to drive it.

Run as a script, it speaks omp's JSONL RPC protocol (v1) on stdin/stdout:
it sends ``ready`` (and the unsolicited frames real omp sends after it),
answers ``get_state``, ``open_session`` and ``abort``, and plays a scripted
behaviour for each ``prompt``. Every command it reads and every frame it
writes is appended, in order, to ``$OMP_FAKE_DIR/log.jsonl``; it writes its
pid to ``$OMP_FAKE_DIR/pid`` (and appends it to ``pids``), its argv to
``argv.json``, and on SIGTERM creates ``sigterm`` (which no omp test expects) and, unless
``ignore_term`` is set, kills the process group of each ``spawn_moved`` command,
as Pi does.

The behaviour comes from the JSON scenario in ``$OMP_FAKE_SCENARIO``:

- ``startup``: ``{"exit": code, "stderr": text}`` exits before ``ready``;
  ``{"no_ready": true}`` never sends it; ``{"first_frame": {...}}`` sends that
  instead; ``{"notice": text}`` sends an error notice, then exits 1;
  ``{"ready_delay": s}`` waits first.
- ``after_ready``: actions run right after ``ready``.
- ``open_session``: overrides for the reply: ``success``, ``error``,
  ``cancelled``, ``resumed``, ``delay``.
- ``get_state``: a list consumed one entry per call: ``true``/``false``
  (``isSettled``), ``"fail"`` (``success:false``), or
  ``{"settled": bool, "delay": s}``. Once empty, every answer is settled.
- ``prompts``: actions per prompt message (``"*"`` matches any other one).
  Default: reply, one delta "ok", ``prompt_result`` completed, settled.
- ``replies``: for any other command type, the reply's fields (``success``,
  ``error``, ``data``), or a list of them used in order (the last one stays).
  A type without an entry is an unknown command.
- ``ignore_term``: ``true`` keeps running on SIGTERM.
- ``on_abort``: actions run when an ``abort`` arrives. Default: the abort
  reply, ``prompt_result`` aborted (settled), ``session_settled``.

Actions (one key each): ``reply`` (prompt response: ``{}``, ``{"data": ...}``
or ``{"success": false, "error": ...}``), ``delta``, ``frame`` (raw; the
string ``"$PROMPT"`` is replaced by the current prompt id), ``result``
(``{"status", "settled", "error", "agentInvoked"}``), ``settled``
(``session_settled``), ``abort_reply`` (``{}`` or ``{"success": false}``),
``sleep``, ``wait`` (a command matching the given keys, received after the
current prompt), ``until_abort`` (end the script once an abort arrives),
``until_file`` (wait until the named file exists in ``$OMP_FAKE_DIR``),
``read_files`` (a delta with the suffix and a digest of each file the prompt
lists), ``export`` (files, by name, for the outbox the prompt names; ``null`` makes a
folder), ``hang``, ``exit``, ``batch`` (the frames of the inner actions in one write),
``spawn_detached`` / ``spawn_inherit`` (a 60 s sleep in a session of its
own, with its pid written to the named file; ``spawn_inherit`` keeps the
fake's stdout and stderr), ``spawn_moved`` (a command in a session of its own
whose child moved to yet another group; the child's pid goes to the named file
and the command's to ``<name>-command``), ``stderr``, ``raw`` (a line written as is,
latin-1 encoded) and ``raw_size`` (a JSON string line of that many bytes).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

FAKE_SCRIPT = Path(__file__).resolve()

_DEFAULT_PROMPT = [
    {"reply": {}},
    {"delta": "ok"},
    {"result": {"status": "completed"}},
    {"settled": True},
]
_DEFAULT_ABORT = [
    {"abort_reply": {}},
    {"result": {"status": "aborted"}},
    {"settled": True},
]


# The command of ``spawn_moved``: argv is the fake's directory; it prints its child's pid.
_MOVED_COMMAND = """
import subprocess, sys, time
sleep = [sys.executable, "-c", "import time; time.sleep(60)", sys.argv[1]]
child = subprocess.Popen(sleep, stdout=subprocess.DEVNULL, process_group=0)
print(child.pid, flush=True)
time.sleep(60)
"""
_command_groups: list[int] = []  # the running spawn_moved commands


# ──── The agent's messages, for Pi and omp alike ────

START = {"type": "message_start", "message": {"role": "assistant"}}
USER = {"type": "message_start", "message": {"role": "user"}}
RESTART = {"type": "message_update", "assistantMessageEvent": {"type": "start"}}


def frames(events: list[Any]) -> list[dict[str, Any]]:
    """``events`` as JSONL frames; a string is a piece of text."""
    return [
        (
            {
                "type": "message_update",
                "assistantMessageEvent": {"type": "text_delta", "delta": event},
            }
            if isinstance(event, str)
            else event
        )
        for event in events
    ]


def new_messages(pieces: list[str]) -> list[str]:
    """The pieces marked as the start of a message after the first."""
    return [piece for piece in pieces if hasattr(piece, "messages")]


# What the agent does, and the pieces of text the adapter yields.
MESSAGES = {
    "one-message": ([START, "o", "ne"], ["o", "ne"]),
    "two-messages": ([START, "o", "ne", START, "t", "wo"], ["o", "ne", "\n\nt", "wo"]),
    "blank-lines-first": ([START, "one", START, "\n", "  two"], ["one", "\n\n  two"]),
    "white-space-only": ([START, "one", START, " \n"], ["one"]),
    "blank-between": ([START, "one", START, "\n", START, "two"], ["one", "\n\ntwo"]),
    "malformed-start": ([START, "o", {"type": "message_start", "message": "x"}, "ne"], ["o", "ne"]),
    "no-text": ([START, START, "one", START], ["one"]),
    "a-users-message": ([START, "o", USER, "ne"], ["o", "ne"]),
}


# ──── How Pi (1.10.0) reports a model that fails ────

SETTLED = {"type": "agent_settled", "aborted": False}


def ended(stop_reason: str, error: str = "") -> dict[str, Any]:
    """The end of an assistant message."""
    message = {"role": "assistant", "content": [], "stopReason": stop_reason}
    if error:
        message["errorMessage"] = error
    return {"type": "message_end", "message": message}


def pi_failure(error: str, *text: str, retry: bool = False) -> list[Any]:
    """One failed attempt; after the last one (not ``retry``) Pi gives up."""
    notice = (
        {"type": "auto_retry_start", "attempt": 1, "maxAttempts": 3, "errorMessage": error}
        if retry
        else {"type": "auto_retry_end", "success": False, "attempt": 1, "finalError": error}
    )
    end = ended("error", error)
    turn_end = {"type": "turn_end", "message": end["message"], "toolResults": []}
    agent_end = {"type": "agent_end", "messages": [end["message"]], "willRetry": retry}
    return [{"type": "agent_start"}, START, *text, end, turn_end, agent_end, notice]


# ──── The fake process ────


def _publish(path: Path, pid: int) -> None:
    """Write *pid* in one step; two fakes may do it at the same time."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(str(pid))
    os.replace(temporary, path)


def _session_id() -> str:
    """Pi opens the session of its ``--session-id``."""
    if "--session-id" in sys.argv:
        return sys.argv[sys.argv.index("--session-id") + 1]
    return "fake-session"


class _Fake:
    def __init__(self, directory: Path, scenario: dict[str, Any]) -> None:
        self.dir = directory
        self.scenario = scenario
        self.lock = threading.Lock()
        self.cond = threading.Condition()
        self.received: list[dict[str, Any]] = []
        self.prompt_id: str | None = None
        self.prompt_index = 0  # index in received of the current prompt
        self.abort_id: str | None = None
        self.get_state_answers = list(scenario.get("get_state", []))

    # Output

    def _log(self, direction: str, frame: Any) -> None:
        entry = {"t": time.monotonic(), "pid": os.getpid(), "dir": direction, "frame": frame}
        with open(self.dir / "log.jsonl", "a") as log:
            log.write(json.dumps(entry) + "\n")

    def emit(self, frames: list[dict[str, Any]]) -> None:
        if not frames:
            return
        with self.lock:
            data = b""
            for frame in frames:
                self._log("out", frame)
                data += (json.dumps(frame) + "\n").encode()
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()

    def response(self, request_id: Any, command: str, **fields: Any) -> dict[str, Any]:
        frame: dict[str, Any] = {"type": "response", "command": command, "success": True}
        if request_id is not None:
            frame["id"] = request_id
        frame.update(fields)
        return frame

    # Actions

    def _substitute(self, value: Any) -> Any:
        if value == "$PROMPT":
            return self.prompt_id
        if isinstance(value, dict):
            return {k: self._substitute(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._substitute(v) for v in value]
        return value

    def _frames(self, action: dict[str, Any], prompt_id: str | None) -> list[dict[str, Any]]:
        if "reply" in action:
            spec = action["reply"] or {}
            fields: dict[str, Any] = {}
            if spec.get("success", True) is False:
                fields["success"] = False
                fields["error"] = spec.get("error", "rejected")
            elif "data" in spec:
                fields["data"] = spec["data"]
            return [self.response(prompt_id, "prompt", **fields)]
        if "delta" in action:
            return [
                {
                    "type": "message_update",
                    "assistantMessageEvent": {"type": "text_delta", "delta": action["delta"]},
                }
            ]
        if "frame" in action:
            return [self._substitute(action["frame"])]
        if "result" in action:
            spec = action["result"]
            frame = {
                "type": "prompt_result",
                "id": spec.get("id", prompt_id),
                "agentInvoked": spec.get("agentInvoked", True),
                "status": spec.get("status", "completed"),
                "sessionSettled": spec.get("settled", True),
            }
            if "error" in spec:
                frame["error"] = spec["error"]
            return [frame]
        if "settled" in action:
            return [{"type": "session_settled"}]
        if "abort_reply" in action:
            spec = action["abort_reply"] or {}
            fields = {}
            if spec.get("success", True) is False:
                fields = {"success": False, "error": "abort failed"}
            return [self.response(self.abort_id, "abort", **fields)]
        return []

    def _attached(self, start: int) -> str:
        """Read the files the prompt lists, as an agent whose session moved elsewhere would."""
        paths = re.findall(r"^- (.*\.a2a-files-.*)$", self.received[start - 1]["message"], re.M)
        if not paths or not all(os.path.isabs(path) for path in paths):
            raise ValueError("Expected absolute paths of attached files")
        return " ".join(
            f"{Path(path).suffix}:{hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]}"
            for path in paths
        )

    def run(self, actions: list[dict[str, Any]], prompt_id: str | None, start: int) -> None:
        for action in actions:
            if "batch" in action:
                frames: list[dict[str, Any]] = []
                for inner in action["batch"]:
                    frames.extend(self._frames(inner, prompt_id))
                self.emit(frames)
            elif "export" in action:
                message = self.received[start - 1]["message"]
                path = Path(re.search(r"`([^`]*\.a2a-out-[^`]+)`", message)[1])
                if path.resolve().parent.parent != Path.cwd() or path.name != "files":
                    raise ValueError("Expected a per-turn outbox in the workspace")
                for name, text in action["export"].items():
                    if Path(name).name != name or name in ("", ".."):
                        raise ValueError("Expected a single filename")
                    if text is None:
                        (path / name).mkdir()
                    else:
                        (path / name).write_bytes(text.encode())
            elif "read_files" in action:
                self.emit(self._frames({"delta": self._attached(start)}, prompt_id))
            elif "sleep" in action:
                time.sleep(action["sleep"])
            elif "wait" in action:
                self.wait_for(action["wait"], start)
            elif "until_abort" in action:
                self.wait_for({"type": "abort"}, start)
                return
            elif "until_file" in action:
                while not (self.dir / action["until_file"]).exists():
                    time.sleep(0.02)
            elif "hang" in action:
                while True:
                    time.sleep(60)
            elif "exit" in action:
                sys.stdout.flush()
                os._exit(action["exit"])
            elif "spawn_detached" in action or "spawn_inherit" in action:
                inherit = "spawn_inherit" in action
                name = action["spawn_inherit" if inherit else "spawn_detached"]
                null = subprocess.DEVNULL
                streams: dict[str, Any] = {} if inherit else {"stdout": null, "stderr": null}
                child = subprocess.Popen(
                    # The directory in argv tells this child from a reused PID.
                    [sys.executable, "-c", "import time; time.sleep(60)", str(self.dir)],
                    stdin=null,
                    start_new_session=True,
                    **streams,
                )
                path = self.dir / name
                _publish(path, child.pid)
            elif "spawn_moved" in action:
                name = action["spawn_moved"]
                null = subprocess.DEVNULL
                command = subprocess.Popen(
                    [sys.executable, "-c", _MOVED_COMMAND, str(self.dir)],
                    stdin=null,
                    stdout=subprocess.PIPE,
                    stderr=null,
                    start_new_session=True,
                )
                _command_groups.append(command.pid)
                (self.dir / f"{name}-command").write_text(str(command.pid))
                (self.dir / name).write_text(command.stdout.readline().decode())
            elif "stderr" in action:
                sys.stderr.write(action["stderr"])
                sys.stderr.flush()
            elif "raw" in action or "raw_size" in action:
                if "raw" in action:
                    data = action["raw"].encode("latin-1")  # "\u00ff" -> a non-UTF-8 byte
                else:
                    data = b'"' + b"x" * action["raw_size"] + b'"'
                with self.lock:
                    self._log("out", {"type": "raw", "size": len(data)})
                    sys.stdout.buffer.write(data + b"\n")
                    sys.stdout.buffer.flush()
            else:
                self.emit(self._frames(action, prompt_id))

    def wait_for(self, match: dict[str, Any], start: int) -> None:
        with self.cond:
            while True:
                for command in self.received[start:]:
                    if all(command.get(k) == v for k, v in match.items()):
                        return
                self.cond.wait()

    # Commands

    def handle(self, command: dict[str, Any]) -> None:
        kind = command.get("type")
        request_id = command.get("id")
        if kind == "prompt":
            prompts = self.scenario.get("prompts", {})
            message = command.get("message")
            key = re.split(
                r"\n\n(?:The user attached these files|If the user should get a file from you),",
                message,
                maxsplit=1,
            )[0]
            actions = prompts.get(key, prompts.get("*", _DEFAULT_PROMPT))
            with self.cond:
                self.prompt_id = request_id
                self.prompt_index = len(self.received)
            self._spawn(self.run, actions, request_id, self.prompt_index)
        elif kind == "abort":
            self.abort_id = request_id
            actions = self.scenario.get("on_abort", _DEFAULT_ABORT)
            self._spawn(self.run, actions, self.prompt_id, len(self.received))
        elif kind == "get_state":
            self._spawn(self._get_state, request_id)
        elif kind == "open_session":
            self._spawn(self._open_session, command)
        elif kind == "extension_ui_response":
            pass
        else:
            unknown = {"success": False, "error": "unknown command"}
            reply = self.scenario.get("replies", {}).get(kind, unknown)
            if isinstance(reply, list):
                reply = reply.pop(0) if len(reply) > 1 else reply[0]
            self.emit([self.response(request_id, kind, **reply)])

    def _get_state(self, request_id: Any) -> None:
        default_model = self.scenario.get(
            "model",
            {"provider": "fakeprov", "id": "fake-model", "input": ["text", "image"]},
        )
        model = default_model
        answer: Any = self.get_state_answers.pop(0) if self.get_state_answers else True
        if isinstance(answer, dict):
            time.sleep(answer.get("delay", 0))
            if "error" in answer:
                self.emit(
                    [self.response(request_id, "get_state", success=False, error=answer["error"])]
                )
                return
            model = answer.get("model", default_model)
            answer = answer.get("settled", True)
        if answer == "fail":
            self.emit([self.response(request_id, "get_state", success=False, error="busy")])
            return
        data = {
            "sessionId": _session_id(),
            "sessionFile": str(self.dir / "session.jsonl"),
            "isSettled": bool(answer),
            "model": model,
        }
        self.emit([self.response(request_id, "get_state", data=data)])

    def _open_session(self, command: dict[str, Any]) -> None:
        spec = self.scenario.get("open_session", {})
        time.sleep(spec.get("delay", 0))
        if spec.get("success", True) is False:
            frame = self.response(
                command.get("id"), "open_session", success=False, error=spec.get("error", "failed")
            )
        else:
            data = {
                "cancelled": spec.get("cancelled", False),
                "resumed": spec.get("resumed", False),
                "sessionId": _session_id(),
                "sessionFile": str(self.dir / "session.jsonl"),
            }
            frame = self.response(command.get("id"), "open_session", data=data)
        self.emit([frame])

    @staticmethod
    def _spawn(target, *args: Any) -> None:
        threading.Thread(target=target, args=args, daemon=True).start()

    def serve(self) -> None:
        for line in sys.stdin.buffer:
            try:
                command = json.loads(line)
            except json.JSONDecodeError:
                continue
            with self.cond:
                self._log("in", command)
                self.received.append(command)
                self.cond.notify_all()
            self.handle(command)


def _main() -> None:
    directory = Path(os.environ["OMP_FAKE_DIR"])
    scenario = json.loads(os.environ.get("OMP_FAKE_SCENARIO", "{}"))
    (directory / "argv.json").write_text(json.dumps(sys.argv[1:]))
    with open(directory / "pids", "a") as pids:
        pids.write(f"{os.getpid()}\n")
    _publish(directory / "pid", os.getpid())

    def on_term(*_: Any) -> None:
        (directory / "sigterm").touch()
        if not scenario.get("ignore_term"):
            for pgid in _command_groups:
                os.killpg(pgid, signal.SIGKILL)
            os._exit(143)

    signal.signal(signal.SIGTERM, on_term)

    fake = _Fake(directory, scenario)
    startup = scenario.get("startup", {})
    time.sleep(startup.get("ready_delay", 0))
    if "exit" in startup:
        sys.stderr.write(startup.get("stderr", ""))
        sys.stderr.flush()
        os._exit(startup["exit"])
    if startup.get("no_ready"):
        fake.serve()
        return
    if "notice" in startup:
        fake.emit([{"type": "notice", "level": "error", "message": startup["notice"]}])
        os._exit(1)
    if "first_frame" in startup:
        fake.emit([startup["first_frame"]])
    else:
        fake.emit(
            [
                {
                    "type": "ready",
                    "protocolVersion": 1,
                    "supportedProtocolVersions": [1, 2],
                    "maxFrameBytes": 1048576,
                    "maxReassembledFrameBytes": 67108864,
                },
                {"type": "extension_ui_request", "id": "w-0", "method": "setWidget"},
                {"type": "advisor_cost_changed"},
                {"type": "available_commands_update", "commands": []},
            ]
        )
    fake.run(scenario.get("after_ready", []), None, 0)
    fake.serve()


# ──── Test-side helpers ────


class FakeOmp:
    """One test's fake omp: its command, environment, log and processes."""

    def __init__(self, tmp_path: Path, scenario: dict[str, Any] | None = None) -> None:
        self.dir = Path(tmp_path) / "fake-omp"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.scenario = scenario or {}

    @property
    def command(self) -> list[str]:
        return [sys.executable, str(FAKE_SCRIPT)]

    @property
    def env(self) -> dict[str, str]:
        return {"OMP_FAKE_DIR": str(self.dir), "OMP_FAKE_SCENARIO": json.dumps(self.scenario)}

    def log(self) -> list[dict[str, Any]]:
        path = self.dir / "log.jsonl"
        if not path.exists():
            return []
        entries = []
        for line in path.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                entries.append(json.loads(line))
        return entries

    def received(self, kind: str | None = None) -> list[dict[str, Any]]:
        return [
            e["frame"]
            for e in self.log()
            if e["dir"] == "in" and (kind is None or e["frame"].get("type") == kind)
        ]

    def sent(self, kind: str | None = None) -> list[dict[str, Any]]:
        return [
            e["frame"]
            for e in self.log()
            if e["dir"] == "out" and (kind is None or e["frame"].get("type") == kind)
        ]

    def index(self, predicate) -> int:
        """Position in the log of the first entry matching ``predicate(entry)``, or -1."""
        for i, entry in enumerate(self.log()):
            if predicate(entry):
                return i
        return -1

    async def wait_log(self, predicate, timeout: float = 5) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not any(predicate(e) for e in self.log()):
            if loop.time() >= deadline:
                raise AssertionError("the fake omp log never showed the expected entry")
            await asyncio.sleep(0.01)

    async def wait_received(self, kind: str, count: int = 1, timeout: float = 5) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while len(self.received(kind)) < count:
            if loop.time() >= deadline:
                raise AssertionError(f"the fake omp never received {count} {kind!r}")
            await asyncio.sleep(0.01)

    async def wait_sent(self, kind: str, count: int = 1, timeout: float = 5) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while len(self.sent(kind)) < count:
            if loop.time() >= deadline:
                raise AssertionError(f"the fake omp never sent {count} {kind!r}")
            await asyncio.sleep(0.01)

    @property
    def pid(self) -> int:
        return int((self.dir / "pid").read_text())

    @property
    def pids(self) -> list[int]:
        path = self.dir / "pids"
        return [int(p) for p in path.read_text().split()] if path.exists() else []

    def child_pid(self, name: str) -> int | None:
        path = self.dir / name
        return int(path.read_text()) if path.exists() else None

    async def wait_child(self, name: str, timeout: float = 5) -> int:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while (pid := self.child_pid(name)) is None:
            if loop.time() >= deadline:
                raise AssertionError(f"the fake omp never started {name}")
            await asyncio.sleep(0.01)
        return pid

    @property
    def argv(self) -> list[str]:
        return json.loads((self.dir / "argv.json").read_text())

    @property
    def sigtermed(self) -> bool:
        return (self.dir / "sigterm").exists()

    def kill_all(self) -> None:
        """Cleanup: SIGKILL every fake and child this test started."""
        pids = list(self.pids)
        for path in self.dir.iterdir():
            if path.name.startswith("child"):
                with contextlib.suppress(ValueError):
                    pids.append(int(path.read_text()))
        for pid in pids:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)


def is_received(kind: str, **fields: Any):
    """Log predicate: a command of ``kind`` the fake read."""

    def predicate(entry: dict[str, Any]) -> bool:
        frame = entry["frame"]
        return (
            entry["dir"] == "in"
            and frame.get("type") == kind
            and all(frame.get(k) == v for k, v in fields.items())
        )

    return predicate


def is_sent(kind: str, **fields: Any):
    """Log predicate: a frame of ``kind`` the fake wrote."""

    def predicate(entry: dict[str, Any]) -> bool:
        frame = entry["frame"]
        return (
            entry["dir"] == "out"
            and frame.get("type") == kind
            and all(frame.get(k) == v for k, v in fields.items())
        )

    return predicate


if __name__ == "__main__":
    _main()
