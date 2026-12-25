"""Loopback A2A server, client and process lifecycle for offline checks."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[2]
FAKE_AGENT = Path(__file__).with_name("fake_agent.py")
V1 = {"A2A-Version": "1.0"}
CARD_PATH = "/.well-known/agent-card.json"
STARTUP_TIMEOUT = 20.0
STOP_TIMEOUT = 5.0
DEAD_TIMEOUT = 5.0
GENERIC_ERROR = "Agent execution failed (task {}). Details are in the server log."

# ──── Results ────

results: list[tuple[str, bool, str]] = []


class CheckFailed(AssertionError):
    pass


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


@contextlib.asynccontextmanager
async def check(name: str):
    """Run one check; record and print PASS or FAIL. Never raises."""
    start = time.monotonic()
    try:
        yield
    except Exception as error:  # a failed check must not stop the others
        if isinstance(error, CheckFailed):
            detail = str(error)
        elif isinstance(error, httpx.TimeoutException):
            detail = f"no response from the server ({type(error).__name__})"
        else:
            detail = f"{type(error).__name__}: {error}"
        results.append((name, False, detail))
        print(f"FAIL  {name} ({time.monotonic() - start:.2f}s): {detail}", flush=True)
    else:
        results.append((name, True, ""))
        print(f"PASS  {name} ({time.monotonic() - start:.2f}s)", flush=True)


# ──── Processes ────


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    stat = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    )
    return not stat.stdout.strip().startswith("Z")


def command_line(pid: int) -> str | None:
    """``pid``'s command line, or None if ``ps`` could not tell."""
    result = subprocess.run(
        ["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or None


async def exited(proc: subprocess.Popen, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while proc.poll() is None and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    return proc.poll() is not None


class Workspace:
    """Temp dirs shared by one run: agent cwd, state home, fake-agent state."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.cwd = root / "project"
        self.state_home = root / "xdg-state"
        self.fake_state = root / "fake-agent"
        self._pid_files: list[Path] = []
        for path in (self.cwd, self.state_home, self.fake_state):
            path.mkdir()
        # Explicit executables keep the server off the user's PATH.
        self.executable = self.wrapper("fake-cli", [sys.executable, str(FAKE_AGENT)])

    def wrapper(self, name: str, command: list[str]) -> Path:
        path = self.root / name
        path.write_text(f'#!/bin/sh\nexec {shlex.join(command)} "$@"\n')
        path.chmod(0o755)
        return path

    async def pids(self, tag: str, timeout: float = 5.0) -> list[int]:
        """PIDs the fake agent recorded for ``tag``, once it has recorded them."""
        path = self.fake_state / "pids" / f"{tag}.json"
        deadline = time.monotonic() + timeout
        while not path.exists():
            expect(time.monotonic() < deadline, f"fake agent never recorded PIDs for {tag}")
            await asyncio.sleep(0.02)
        return json.loads(path.read_text())

    def track_pids(self, path: Path) -> None:
        """Include a fake's PID log in the final leak check and interrupt cleanup."""
        self._pid_files.append(path)

    def all_pids(self) -> list[int]:
        pids_dir = self.fake_state / "pids"
        pids = [
            int(pid)
            for path in self._pid_files
            if path.exists()
            for pid in path.read_text().split()
        ]
        for path in pids_dir.glob("*.json"):
            pids.extend(json.loads(path.read_text()))
        return pids

    def is_ours(self, pid: int, *, unknown: bool) -> bool:
        """Alive and still this run's fake agent or its child, not a reused PID.

        Each fake's argv names its script; fake_agent.py's child names this run's
        state dir. ``unknown`` is the answer when ``ps`` cannot tell.
        """
        if not is_alive(pid):
            return False
        command = command_line(pid)
        if command is None:
            return unknown
        return any(str(path) in command for path in (FAKE_AGENT, self.root))

    async def wait_dead(self, pids: list[int], timeout: float = DEAD_TIMEOUT) -> list[int]:
        """PIDs still alive after ``timeout``. Errs toward alive: a leak never passes."""
        deadline = time.monotonic() + timeout
        while True:
            alive = [pid for pid in pids if self.is_ours(pid, unknown=True)]
            if not alive or time.monotonic() >= deadline:
                return alive
            await asyncio.sleep(0.05)

    def kill_leftovers(self) -> None:
        """SIGKILL recorded fake-agent PIDs that are still alive and still ours.

        A PID that died earlier may have been reused, so a process is killed
        only if its command line names the fake agent or this run's state dir.
        """
        for pid in self.all_pids():
            if self.is_ours(pid, unknown=False):  # never kill what we cannot identify
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)


class Server:
    """One ``a2a-adapter`` server process on a free port."""

    def __init__(self, ws: Workspace, args: list[str], env: dict[str, str] | None = None):
        self.ws = ws
        self.args = args
        self.extra_env = env or {}
        self.proc: subprocess.Popen | None = None
        self.port = 0
        self.log_path = ws.root / f"server-{uuid.uuid4().hex[:6]}.log"
        # A unique card name, so readiness cannot mistake another server for this one.
        self.name = f"verify-{uuid.uuid4().hex[:8]}"

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def __aenter__(self) -> "Server":
        env = {
            **os.environ,
            "XDG_STATE_HOME": str(self.ws.state_home),
            "FAKE_AGENT_STATE": str(self.ws.fake_state),
            **self.extra_env,
            # Keep the checkout and scenario fakes ahead of inherited packages,
            # even when Python omits the working directory from sys.path.
            "PYTHONPATH": os.pathsep.join(
                filter(None, [str(REPO), self.extra_env.get("PYTHONPATH"), os.getenv("PYTHONPATH")])
            ),
        }
        if "A2A_AUTH_TOKEN" not in self.extra_env:
            env.pop("A2A_AUTH_TOKEN", None)
        try:
            return await self._start(env)
        except BaseException:  # also Ctrl+C or SIGTERM mid-start: no half-started server
            await self.stop()
            raise

    async def _start(self, env: dict[str, str]) -> "Server":
        for _ in range(3):  # another process may grab the free port first
            self.port = free_port()
            args = list(self.args)
            separator = args.index("--") if "--" in args else len(args)
            args[separator:separator] = ["--port", str(self.port), "--name", self.name]
            with open(self.log_path, "ab") as log:
                self.proc = subprocess.Popen(
                    [sys.executable, *args],
                    cwd=REPO,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            started = time.monotonic()
            if await self._ready():
                took = time.monotonic() - started
                if took > 3:
                    print(f"note: server took {took:.1f}s to start", flush=True)
                return self
            await self.stop()
        raise RuntimeError(f"server did not start; log:\n{self.log_tail()}")

    async def _ready(self) -> bool:
        deadline = time.monotonic() + STARTUP_TIMEOUT
        async with httpx.AsyncClient(timeout=1.0, trust_env=False) as client:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    return False
                with contextlib.suppress(httpx.HTTPError, ValueError):
                    resp = await client.get(self.url + CARD_PATH)
                    card = resp.json() if resp.status_code == 200 else None
                    if isinstance(card, dict) and card.get("name") == self.name:
                        return self.proc.poll() is None
                await asyncio.sleep(0.05)
        return False

    async def stop(self) -> bool:
        """SIGINT (stops running agents at once), then SIGKILL if it hangs.

        Returns False if SIGINT did not stop the server in time.
        """
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return True
        proc.send_signal(signal.SIGINT)
        try:
            await exited(proc, STOP_TIMEOUT)
        finally:  # also when a second interrupt cancels the wait
            stopped = proc.poll() is not None
            if not stopped:
                proc.kill()
                proc.wait()
        return stopped

    async def __aexit__(self, exc_type, *exc) -> None:
        stopped = await self.stop()
        if not stopped and exc_type is None:
            raise CheckFailed(f"server did not stop on SIGINT within {STOP_TIMEOUT}s")

    def log_tail(self, lines: int = 30) -> str:
        with contextlib.suppress(OSError):
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-lines:])
        return "(no log)"


def cli_args(
    agent: str, ws: Workspace, *extra: str, executable: Path | None = None, debug: bool = False
) -> list[str]:
    return [
        "-m",
        "a2a_adapter.cli",
        agent,
        "--executable",
        str(executable or ws.executable),
        "--cwd",
        str(ws.cwd),
        "--host",
        "127.0.0.1",
        "--debug" if debug else "--quiet",
        *extra,
    ]


# ──── A2A client helpers ────


def rpc(method: str, params: dict) -> dict:
    return {"jsonrpc": "2.0", "id": uuid.uuid4().hex, "method": method, "params": params}


Prompt = str | list[dict]


def message(
    text: Prompt,
    *,
    task_id: str | None = None,
    context_id: str | None = None,
    accepted_output_modes: list[str] | None = None,
) -> dict:
    parts = [{"text": text}] if isinstance(text, str) else text
    msg = {"role": "ROLE_USER", "messageId": uuid.uuid4().hex, "parts": parts}
    if task_id:
        msg["taskId"] = task_id
    if context_id:
        msg["contextId"] = context_id
    params = {"message": msg}
    if accepted_output_modes is not None:
        params["configuration"] = {"acceptedOutputModes": accepted_output_modes}
    return params


def status_text(status: dict) -> str:
    return "".join(p.get("text", "") for p in status.get("message", {}).get("parts", []))


def artifact_text(task: dict) -> str:
    return "".join(p.get("text", "") for a in task.get("artifacts", []) for p in a["parts"])


def streamed_text(events: list) -> str:
    """The artifact's text after a stream; the second item of each event is its content.

    A piece without ``append`` replaces what came before it.
    """
    text = ""
    for _, event in events:
        update = event.get("artifactUpdate", event)
        if "artifact" in update:
            piece = artifact_text({"artifacts": [update["artifact"]]})
            text = text + piece if update.get("append") else piece
    return text


async def call(client: httpx.AsyncClient, method: str, params: dict, **headers) -> dict:
    resp = await client.post("/", json=rpc(method, params), headers={**V1, **headers})
    expect(resp.status_code == 200, f"{method} returned HTTP {resp.status_code}: {resp.text}")
    body = resp.json()
    expect("error" not in body, f"{method} returned an error: {body.get('error')}")
    return body["result"]


async def send(client: httpx.AsyncClient, text: Prompt, **ids) -> dict:
    return (await call(client, "SendMessage", message(text, **ids)))["task"]


async def stream(client: httpx.AsyncClient, text: Prompt, events: list, **ids) -> None:
    """SendStreamingMessage; appends (arrival time, result) to ``events``."""
    await read_stream(client, rpc("SendStreamingMessage", message(text, **ids)), events)


async def read_stream(client: httpx.AsyncClient, body: dict, events: list) -> None:
    async with client.stream("POST", "/", json=body, headers=V1) as resp:
        expect(resp.status_code == 200, f"stream returned HTTP {resp.status_code}")
        async for line in resp.aiter_lines():
            if line.startswith("data:"):
                event = json.loads(line[5:])
                expect("error" not in event, f"stream error event: {event.get('error')}")
                events.append((time.monotonic(), event["result"]))


def final_status(events: list) -> dict:
    expect(bool(events), "stream sent no events")
    for _, event in events[:-1]:
        update = event.get("statusUpdate") or event.get("task")
        if update:
            state = update["status"]["state"]
            expect(
                state in ("TASK_STATE_SUBMITTED", "TASK_STATE_WORKING"), f"early status: {state}"
            )
    last = events[-1][1]
    update = last.get("statusUpdate") or last.get("task")
    expect(update is not None, f"stream did not end with a status: {last}")
    return update["status"]


def client_for(server: Server, timeout: float = 15.0, **headers) -> httpx.AsyncClient:
    # trust_env=False: never route 127.0.0.1 through an HTTP(S)_PROXY from the environment.
    return httpx.AsyncClient(base_url=server.url, timeout=timeout, headers=headers, trust_env=False)


async def task_id_of_running(client: httpx.AsyncClient, sent: asyncio.Task) -> str:
    """The id of the one working task: SendMessage blocks, so ask ListTasks."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        expect(not sent.done(), "SendMessage finished before it could be canceled")
        listed = await call(client, "ListTasks", {})
        working = [
            t for t in listed.get("tasks", []) if t["status"]["state"] == "TASK_STATE_WORKING"
        ]
        if len(working) == 1:
            return working[0]["id"]
        await asyncio.sleep(0.05)
    raise CheckFailed("no working task to cancel")


async def cancel_mid_run(
    ws: Workspace, client: httpx.AsyncClient, text: Prompt, *, tag: str, **ids
) -> None:
    """Cancel a blocking SendMessage only once its CLI has actually started."""
    sent = asyncio.create_task(send(client, text, **ids))
    try:
        pids = await ws.pids(tag)
        task_id = await task_id_of_running(client, sent)
        canceled = await call(client, "CancelTask", {"id": task_id})
        expect(canceled["status"]["state"] == "TASK_STATE_CANCELED", f"cancel {canceled['status']}")
        result = await asyncio.wait_for(sent, 10)
        expect(
            result["status"]["state"] == "TASK_STATE_CANCELED",
            f"SendMessage returned {result['status']}",
        )
        alive = await ws.wait_dead(pids)
        expect(not alive, f"processes still alive after cancel: {alive}")
    finally:
        if not sent.done():
            sent.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sent


async def cancel_mid_stream(
    ws: Workspace, client: httpx.AsyncClient, text: Prompt, *, tag: str | None = None, **ids
) -> None:
    events: list = []
    streaming = asyncio.create_task(stream(client, text, events, **ids))
    try:
        # Without a tag the caller checks its own fake's processes.
        pids = await ws.pids(tag) if tag else []
        deadline = time.monotonic() + 5
        while not any("artifactUpdate" in e for _, e in events):
            expect(time.monotonic() < deadline, "no chunk arrived before the cancel")
            await asyncio.sleep(0.02)
        task_id = events[0][1]["task"]["id"]
        canceled = await call(client, "CancelTask", {"id": task_id})
        expect(canceled["status"]["state"] == "TASK_STATE_CANCELED", f"cancel {canceled['status']}")
        await asyncio.wait_for(streaming, 10)
        status = final_status(events)
        expect(status["state"] == "TASK_STATE_CANCELED", f"stream ended {status}")
        if pids:
            alive = await ws.wait_dead(pids)
            expect(not alive, f"processes still alive after cancel: {alive}")
    finally:
        if not streaming.done():
            streaming.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await streaming
