"""Pi coding agent adapter for the A2A Protocol."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
from asyncio.subprocess import PIPE, Process, create_subprocess_exec
from collections import deque
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import suppress
from typing import Any

from .._file_output import OUTPUT_TYPES
from .._image_input import (
    ImageInputPolicy,
    RpcTurnGate,
    model_supports_images,
    starts_with_slash_command,
)
from ..base_adapter import (
    AdapterMetadata,
    _FAILED_NOTE,
    _ONE_CONVERSATION,
    _STOPPED_NOTE,
    _MessageTexts,
    _cancel_and_wait,
    _child_env,
    _descendants,
    _forget_own_group,
    _forget_own_group_if_empty,
    _identities,
    _kill_process_tree,
    _kill_survivors,
    _owns_group,
    _spawn_cli,
    _spawn_owned,
    _wait_reaped,
    default_state_dir,
)
from ..exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from ._rpc_pool import RpcFileTurn, RpcPoolAdapter, digest_name

logger = logging.getLogger(__name__)

_BLOCKING_EXTENSION_UI_METHODS = {"select", "confirm", "input", "editor"}


_GROUP_POLL_INTERVAL = 0.5  # how often to check whether Pi's exited group is empty
_IMAGE_STDOUT_LIMIT = 128 * 1024 * 1024
_DEFAULT_IMAGE_INPUT_LIMIT = 64 * 1024 * 1024


def _validate_pi_image_args(cli_args: Sequence[str]) -> None:
    if not any(arg in {"--no-extensions", "-ne"} for arg in cli_args):
        raise ValueError(
            "Pi image_input requires --no-extensions in cli_args so extensions cannot "
            "consume or replace image prompts."
        )
    for arg in cli_args:
        if arg.split("=", 1)[0] in {"-e", "--extension"}:
            raise ValueError("Pi image_input cannot be combined with extension loading flags.")


class PiRpcError(RuntimeError):
    """Base error for Pi RPC failures."""


class PiCommandError(PiRpcError):
    """Pi rejected an RPC command."""


class PiCommandTimeoutError(PiRpcError):
    """Pi did not acknowledge an RPC command before its deadline."""


class PiProtocolError(PiRpcError):
    """Pi emitted malformed or inconsistent protocol output."""


class PiTurnAbortedError(PiRpcError):
    """The active Pi turn was aborted."""


class PiTurnTimeoutError(PiRpcError, UserFacingError):
    """The active Pi turn exceeded its configured timeout."""


class PiImageInputError(PiRpcError, UserFacingError):
    """A fixed, client-safe error for an image turn Pi could not confirm."""


class PiProcessLostError(PiRpcError):
    """The Pi process exited during a turn.

    ``accepted`` distinguishes safe pre-acceptance failures from an uncertain
    outcome after Pi accepted a prompt and may have executed side effects.
    """

    def __init__(self, message: str, *, accepted: bool) -> None:
        super().__init__(message)
        self.accepted = accepted


class _ProcessExitedError(PiRpcError):
    """Internal process-exit signal used by pending requests and event readers."""


def _message_error(message: dict[str, Any]) -> PiRpcError | None:
    """The error an assistant message ended with; None when it is complete."""
    reason = message.get("stopReason")
    if reason == "aborted":
        return PiTurnAbortedError("Pi turn was aborted")
    if reason == "error":
        detail = str(message.get("errorMessage") or "").strip()
        return PiRpcError(f"Pi turn failed: {detail}" if detail else "Pi turn failed")
    return None


class _ImageTurn:
    def __init__(self, expected: int, deadline: float | None) -> None:
        self.expected = expected
        self.checked = False
        self.deadline = deadline
        self.timer: asyncio.TimerHandle | None = None


class PiRpcProcess:
    """Own one long-lived Pi RPC process and one durable Pi session."""

    def __init__(
        self,
        *,
        command: Sequence[str],
        cli_args: Sequence[str] | None = None,
        working_dir: str,
        session_id: str,
        session_dir: str,
        env_vars: dict[str, str] | None = None,
        provider: str | None = None,
        model: str | None = None,
        timeout: float = 600,
        startup_timeout: float = 30,
        cancel_grace_timeout: float = 10,
        image_mode: bool = False,
        file_mode: bool = False,
        stdout_limit: int | None = None,
        max_input_bytes: int = _DEFAULT_IMAGE_INPUT_LIMIT,
    ) -> None:
        if not command:
            raise ValueError("Pi command must not be empty")
        if isinstance(cli_args, str):
            raise TypeError("cli_args must be a sequence of arguments, not a string")
        if "--" in (cli_args or []):
            raise ValueError("cli_args must not contain '--'")

        self.command = list(command)
        self.cli_args = list(cli_args or [])
        self.working_dir = working_dir
        self.session_id = session_id
        self.session_dir = session_dir
        self.env_vars = dict(env_vars) if env_vars else {}
        self.provider = provider
        self.model = model
        self.timeout = timeout
        self.startup_timeout = startup_timeout
        self.cancel_grace_timeout = cancel_grace_timeout
        self._private_errors = image_mode or file_mode
        self._file_mode = file_mode
        self.stdout_limit = stdout_limit or (
            _IMAGE_STDOUT_LIMIT if image_mode else 10 * 1024 * 1024
        )
        self.max_input_bytes = max_input_bytes
        self._image_turn: _ImageTurn | None = None

        self._process: Process | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._events: asyncio.Queue[dict[str, Any] | BaseException] = asyncio.Queue()
        self._write_lock = asyncio.Lock()
        self._request_number = 0
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._watch_task: asyncio.Task[None] | None = None
        self._group_task: asyncio.Task[None] | None = None
        self._failure: BaseException | None = None
        self._closing = False
        self._close_task: asyncio.Task[None] | None = None
        self._turn_active = False
        self.run_started = False  # the last prompt is in the session: Pi began to work on it
        # The last outbox turn's failed attempt, if Pi ended well after it but added no
        # text: only a file can then be the answer.
        self.retried_error: PiRpcError | None = None
        self._stderr_tail: deque[bytes] = deque(maxlen=64)

    @property
    def is_running(self) -> bool:
        return (
            self._process is not None
            and self._process.returncode is None
            and self._failure is None
            and not self._closing
        )

    async def start(self) -> None:
        """Start Pi and verify protocol readiness with ``get_state``."""
        if self.is_running:
            return
        if self._process is not None:
            raise PiRpcError("A PiRpcProcess instance cannot be restarted")
        if not os.path.isdir(self.working_dir):
            raise FileNotFoundError(f"Working directory does not exist: '{self.working_dir}'")

        os.makedirs(self.session_dir, exist_ok=True)
        args = [
            *self.command,
            *self.cli_args,
            "--mode",
            "rpc",
            "--session-id",
            self.session_id,
            "--session-dir",
            self.session_dir,
        ]
        if self.provider:
            args.extend(["--provider", self.provider])
        if self.model:
            args.extend(["--model", self.model])

        env = _child_env(self.env_vars)

        try:
            self._process = await _spawn_owned(
                create_subprocess_exec,
                *args,
                _spawner=_spawn_cli,
                stdin=PIPE,
                stdout=PIPE,
                stderr=PIPE,
                cwd=self.working_dir,
                env=env,
                limit=self.stdout_limit,
                # Pi (1.10.0) starts each shell command in a process group of
                # its own. It stops those itself on SIGTERM, not on SIGKILL.
                sweep_descendants=True,
            )
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Pi executable not found at '{self.command[0]}'. "
                "Install Pi or provide a source command with pi_command."
            ) from error

        self._stdout_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())
        self._watch_task = asyncio.create_task(self._watch_process())
        self._group_task = asyncio.create_task(self._watch_group())

        try:
            response = await self.request({"type": "get_state"}, timeout=self.startup_timeout)
            actual_session_id = response.get("data", {}).get("sessionId")
            if actual_session_id != self.session_id:
                raise PiProtocolError(
                    "Pi readiness check returned an unexpected session ID: "
                    f"{actual_session_id!r}"
                )
        except BaseException:
            await asyncio.shield(self.close())
            raise

    async def request(
        self,
        command: dict[str, Any],
        *,
        timeout: float | None = None,
        max_bytes: int | None = None,
        before_write: Callable[[], None] | None = None,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        """Send one correlated RPC command and await its response."""
        if not self.is_running:
            if self._failure:
                raise self._failure
            raise PiRpcError("Pi RPC process is not running")

        loop = asyncio.get_running_loop()
        limit = timeout or self.timeout
        if deadline is not None:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise PiCommandTimeoutError(f"Pi RPC command {command.get('type')!r} timed out")
            limit = remaining if limit is None else min(limit, remaining)

        self._request_number += 1
        request_id = f"a2a-{self._request_number}"
        payload = dict(command)
        payload["id"] = request_id

        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[request_id] = future

        try:
            await self._write_payload(
                payload,
                max_bytes=max_bytes,
                before_write=before_write,
                deadline=deadline,
            )
            if deadline is not None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise asyncio.TimeoutError
                limit = remaining if limit is None else min(limit, remaining)
            # Not wait_for(): on Python 3.11 it swallows a cancel that lands
            # just as the reply arrives.
            async with asyncio.timeout(limit):
                response = await asyncio.shield(future)
        except asyncio.TimeoutError:
            self._pending.pop(request_id, None)
            future.cancel()
            raise PiCommandTimeoutError(
                f"Pi RPC command {command.get('type')!r} timed out"
            ) from None
        except asyncio.CancelledError:
            self._pending.pop(request_id, None)
            future.cancel()
            raise
        except Exception:
            self._pending.pop(request_id, None)
            raise

        if not response.get("success", False):
            if self._private_errors:
                raise PiCommandError("Pi rejected an RPC command")
            error = response.get("error") or "unknown Pi RPC error"
            raise PiCommandError(f"Pi rejected {command.get('type')!r}: {error}")
        return response

    async def prompt(
        self,
        message: str,
        images: Sequence[dict[str, str]] | None = None,
        *,
        deadline: float | None = None,
        can_send: Callable[[], None] | None = None,
    ) -> AsyncIterator[str]:
        """Run one prompt, yielding text deltas until ``agent_settled``."""
        if self._turn_active:
            raise PiRpcError("Pi already has an active turn")

        image_turn = bool(images)
        image_state = _ImageTurn(len(images), deadline) if image_turn else None
        loop = asyncio.get_running_loop()
        # Only a turn with files, an outbox or images has a deadline; a slash command has none.
        file_turn = self._file_mode and deadline is not None
        self._turn_active = True
        self.run_started = False
        self.retried_error = None
        self._image_turn = image_state
        accepted = False
        turn_error: PiRpcError | None = None
        ended_well = False
        texts = _MessageTexts()

        try:
            try:
                command: dict[str, Any] = {"type": "prompt", "message": message}
                if image_turn:
                    command["images"] = list(images)
                response = await self.request(
                    command,
                    max_bytes=self.max_input_bytes if image_turn else None,
                    before_write=can_send,
                    deadline=deadline,
                )
                data = response.get("data")
                disposition = data.get("disposition") if isinstance(data, dict) else None
                if image_turn:
                    if disposition != "started":
                        await self.close()
                        if disposition == "handled":
                            raise PiImageInputError(
                                "Pi handled the image prompt locally instead of running it."
                            )
                        if disposition == "queued":
                            raise PiImageInputError(
                                "Pi queued the image prompt instead of running it."
                            )
                        raise PiImageInputError("Pi did not confirm starting the image prompt.")
                elif file_turn and disposition in ("queued", "handled"):
                    await self.close()
                    raise PiCommandError("Pi did not start the file request.")
                accepted = True
            except (_ProcessExitedError, OSError) as error:
                if image_turn:
                    await self.close()
                raise self._process_lost(error, accepted=False) from error
            except PiCommandError:
                if image_turn:
                    # User/assistant events may precede even a negative ack.
                    # They have no request id, so never reuse this event queue.
                    await self.close()
                raise
            except PiCommandTimeoutError:
                # The prompt may have been accepted even though its response
                # was lost or delayed. Retire the process so session-scoped
                # events cannot leak into the next turn.
                await self.close()
                raise

            # The timeout bounds the whole turn, so each read gets the time
            # that is left. One asyncio.timeout() around the loop would fire
            # while this generator is suspended at ``yield`` and cancel the
            # consumer at an unrelated await. Time the consumer spends between
            # chunks counts toward the deadline.
            if image_turn:
                assert image_state is not None
                turn_deadline = image_state.deadline
                if turn_deadline is None and self.timeout is not None:
                    turn_deadline = loop.time() + self.timeout
                image_state.deadline = turn_deadline
                if turn_deadline is not None:
                    image_state.timer = loop.call_at(
                        turn_deadline, self._on_image_deadline, image_state
                    )
                deadline = turn_deadline
            elif deadline is None:
                deadline = None if self.timeout is None else loop.time() + self.timeout
            try:
                while True:
                    remaining = None if deadline is None else deadline - loop.time()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError
                    # Wraps this one await, never the ``yield`` below.
                    async with asyncio.timeout(remaining):
                        event = await self._events.get()
                    if isinstance(event, (PiTurnTimeoutError, PiImageInputError)):
                        raise event
                    if isinstance(event, BaseException):
                        raise self._process_lost(event, accepted=accepted) from event

                    event_type = event.get("type")
                    if event_type == "agent_start":
                        self.run_started = True
                    elif event_type == "message_update":
                        delta = event.get("assistantMessageEvent", {})
                        if delta.get("type") == "text_delta":
                            text = delta.get("delta", "")
                            if text and (piece := texts.add(str(text))):
                                if piece.strip():
                                    turn_error = None
                                yield piece
                    elif event_type == "message_start":
                        begun = event.get("message")
                        if isinstance(begun, dict) and begun.get("role") == "assistant":
                            texts.start()
                    elif event_type == "message_end":
                        # Pi retries by itself: an error stands until it says more.
                        done = event.get("message")
                        if isinstance(done, dict) and done.get("role") == "assistant":
                            error = _message_error(done)
                            ended_well = error is None
                            turn_error = error or turn_error
                    elif event_type == "agent_settled":
                        if file_turn and event.get("aborted"):
                            raise PiTurnAbortedError("Pi turn was aborted")
                        if file_turn and ended_well:
                            self.retried_error = turn_error
                        elif turn_error:
                            raise turn_error
                        return
            except TimeoutError:
                await self.close()
                raise PiTurnTimeoutError(
                    f"Pi turn timed out after {self.timeout} seconds"
                ) from None
        except (asyncio.CancelledError, GeneratorExit):
            # The caller is gone: don't leave its turn running in Pi.
            await self.close()
            raise
        finally:
            if image_state is not None and image_state.timer is not None:
                image_state.timer.cancel()
            if self._image_turn is image_state:
                self._image_turn = None
            self._turn_active = False
            if image_turn and self._close_task is not None:
                await asyncio.shield(self._close_task)

    def _on_image_deadline(self, state: _ImageTurn) -> None:
        state.timer = None
        if self._image_turn is state:
            self._signal_failure(
                PiTurnTimeoutError(f"Pi turn timed out after {self.timeout} seconds")
            )
            # A consumer may be paused at yield. Start the same teardown that
            # prompt(), abort() and adapter shutdown join, not a second reaper.
            self._begin_close()

    async def abort(self) -> None:
        """End the active turn by closing Pi, or join the close under way.

        Pi's own ``abort`` command is not used: it kills the commands before
        _terminate_process() can list what they started. On SIGTERM Pi marks
        the turn as aborted in its session file as well.
        """
        if self._turn_active or self._closing:
            await self.close()

    async def close(self) -> None:
        """Close the process and all background protocol tasks.

        The close runs once, as its own task: cancelling a caller (or a
        repeat call) does not cut it short, and every caller waits for it.
        """
        await asyncio.shield(self._begin_close())

    def _begin_close(self) -> asyncio.Task[None]:
        if self._close_task is None:
            self._closing = True
            self._close_task = asyncio.create_task(self._close(asyncio.current_task()))
        return self._close_task

    async def _close(self, caller: asyncio.Task | None) -> None:
        # A registered process group is signalled even after Pi exited on its
        # own: Pi's tool children can outlive it.
        if self._process is not None and (
            self._process.returncode is None or _owns_group(self._process)
        ):
            self._signal_failure(PiRpcError("Pi RPC process is closing"))
            try:
                await self._terminate_process()
            except BaseException:
                # Cancelled during the SIGTERM grace (e.g. loop shutdown):
                # don't leave the group half-stopped.
                self.kill_now()
                raise

        tasks = [self._stdout_task, self._stderr_task, self._watch_task, self._group_task]
        for task in tasks:
            if task is not None and task is not caller and not task.done():
                task.cancel()
        for task in tasks:
            if task is not None and task is not caller:
                with suppress(asyncio.CancelledError):
                    await task

    async def _read_stdout(self) -> None:
        process = self._process
        assert process is not None and process.stdout is not None

        try:
            while True:
                try:
                    line = await process.stdout.readline()
                except ValueError:
                    self._signal_failure(PiProtocolError("Pi emitted an oversized JSONL line."))
                    await self.close()
                    return
                if not line:
                    return
                try:
                    value = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    detail = "" if self._private_errors else f": {error}"
                    protocol_error = PiProtocolError(f"Pi emitted malformed JSONL{detail}")
                    self._signal_failure(protocol_error)
                    await self.close()
                    return

                if not isinstance(value, dict):
                    protocol_error = PiProtocolError(
                        "Pi emitted a JSONL record that was not an object"
                    )
                    self._signal_failure(protocol_error)
                    await self.close()
                    return

                if value.get("type") == "response" and value.get("id"):
                    request_id = str(value["id"])
                    future = self._pending.pop(request_id, None)
                    if future is not None and not future.done():
                        future.set_result(value)
                    continue

                if value.get("type") == "extension_ui_request":
                    method = value.get("method")
                    request_id = value.get("id")
                    if method in _BLOCKING_EXTENSION_UI_METHODS and request_id:
                        await self._write_payload(
                            {
                                "type": "extension_ui_response",
                                "id": request_id,
                                "cancelled": True,
                            }
                        )
                    continue

                if self._private_errors:
                    image_error = self._image_event_error(value)
                    if image_error is not None:
                        self._signal_failure(image_error)
                        await self.close()
                        return
                    value = self._safe_event(value)
                await self._events.put(value)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            detail = "" if self._private_errors else f": {error}"
            self._signal_failure(PiProtocolError(f"Pi stdout reader failed{detail}"))

    def _image_event_error(self, value: dict[str, Any]) -> PiImageInputError | None:
        state = self._image_turn
        if state is None or state.checked:
            return None
        kind = value.get("type")
        message = value.get("message")
        role = message.get("role") if isinstance(message, dict) else None
        if kind == "message_start" and role == "user":
            content = message.get("content")
            count = (
                sum(
                    1
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "image"
                )
                if isinstance(content, list)
                else 0
            )
            if count != state.expected:
                return PiImageInputError("Pi did not receive the submitted images.")
            state.checked = True
            return None
        if (
            kind == "message_update"
            or (kind in ("message_start", "message_end") and role == "assistant")
            or kind in ("agent_end", "agent_settled")
        ):
            return PiImageInputError(
                "Pi did not confirm the submitted images before producing a result."
            )
        return None

    @staticmethod
    def _safe_event(value: dict[str, Any]) -> dict[str, Any]:
        """Drop echoed content and base64 before an event enters the turn queue."""
        kind = value.get("type")
        if kind == "message_update":
            event = value.get("assistantMessageEvent")
            if isinstance(event, dict):
                safe: dict[str, Any] = {"type": event.get("type")}
                if event.get("type") == "text_delta":
                    safe["delta"] = event.get("delta", "")
                return {"type": kind, "assistantMessageEvent": safe}
            return {"type": kind}
        if kind == "message_start":
            message = value.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                count = (
                    sum(
                        1
                        for block in content
                        if isinstance(block, dict) and block.get("type") == "image"
                    )
                    if isinstance(content, list)
                    else 0
                )
                return {
                    "type": kind,
                    "message": {"role": message.get("role"), "image_count": count},
                }
        if kind == "message_end":
            message = value.get("message")
            if isinstance(message, dict):
                kept = {key: message.get(key) for key in ("role", "stopReason")}
                return {"type": kind, "message": kept}
        if kind == "agent_settled" and value.get("aborted"):
            return {"type": kind, "aborted": True}
        return {"type": kind} if isinstance(kind, str) else {}

    async def _read_stderr(self) -> None:
        process = self._process
        assert process is not None and process.stderr is not None
        try:
            while True:
                chunk = await process.stderr.read(8192)
                if not chunk:
                    return
                if not self._private_errors:
                    self._stderr_tail.append(chunk)
        except asyncio.CancelledError:
            raise

    async def _watch_process(self) -> None:
        process = self._process
        assert process is not None
        # Known gap: wait() returns only once all of Pi's pipes close, so while
        # a grandchild still holds them Pi's own death goes unnoticed here.
        return_code = await process.wait()
        if not self._closing:
            message = f"Pi RPC process exited with code {return_code}"
            if not self._private_errors:
                stderr = (
                    b"".join(self._stderr_tail).decode("utf-8", errors="replace")[-2000:].strip()
                )
                if stderr:
                    logger.error("%s; stderr tail: %s", message, stderr)
            self._signal_failure(_ProcessExitedError(message))

    async def _watch_group(self) -> None:
        """Forget Pi's process group once Pi exited and the group is empty.

        Pi's tool children may outlive it: until then the group stays ours,
        so close(), kill_now() and the exit hook still kill them. Runs apart
        from _watch_process, whose wait() also waits for every pipe to close
        (a child in its own session can hold them long after the group empties).
        """
        process = self._process
        assert process is not None
        while _owns_group(process):
            await asyncio.sleep(_GROUP_POLL_INTERVAL)
            _forget_own_group_if_empty(process)

    async def _write_payload(
        self,
        payload: dict[str, Any],
        *,
        max_bytes: int | None = None,
        before_write: Callable[[], None] | None = None,
        deadline: float | None = None,
    ) -> None:
        process = self._process
        if process is None or process.stdin is None or not self.is_running:
            raise PiRpcError("Pi RPC process is not running")
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode()
        if max_bytes is not None and len(encoded) - 1 > max_bytes:
            raise PiImageInputError("The image request exceeds the RPC input limit.")

        async def write() -> None:
            async with self._write_lock:
                if process is None or process.stdin is None or not self.is_running:
                    raise PiRpcError("Pi RPC process is not running")
                if before_write is not None:
                    before_write()
                if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError
                process.stdin.write(encoded)
                await process.stdin.drain()

        if deadline is None:
            await write()
        else:
            async with asyncio.timeout_at(deadline):
                await write()

    def _signal_failure(self, error: BaseException) -> None:
        if self._failure is not None:
            return
        self._failure = error
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()
        self._events.put_nowait(error)

    def kill_now(self) -> None:
        """SIGKILL Pi and its process tree immediately (signal-handler safe)."""
        if self._process is not None:
            _kill_process_tree(self._process)
            # SIGKILL can't be ignored: the group is done, and its ID must not
            # be signalled again once it is reused.
            _forget_own_group(self._process)

    async def _terminate_process(self) -> None:
        """SIGTERM Pi's process group, wait the grace period, then SIGKILL it.

        On SIGTERM Pi closes its MCP servers and kills each command's own
        process group, but not a process that a command moved into another
        group. Nothing leads to that one once the command is gone, so Pi's
        descendants are listed first and what is left of them is killed. (Not
        found: one started or moved in the milliseconds between the two.)

        For a group we spawned, the group is signalled even when Pi already
        exited, since its tool children may not have; only the waits are
        skipped then.
        """
        process = self._process
        if process is None:
            return
        owned = _owns_group(process)
        if process.returncode is not None and not owned:
            return

        leader_running = process.returncode is None
        outside: set[str] = set()
        if leader_running and owned:
            outside = _identities(p for p in _descendants(process.pid) if p[1] != process.pid)
        _kill_process_tree(process, signal.SIGTERM)
        if leader_running:
            try:
                await asyncio.wait_for(process.wait(), timeout=self.cancel_grace_timeout)
                if not owned:
                    return
            except asyncio.TimeoutError:
                pass
            finally:  # also when this close is cancelled
                _kill_survivors(outside)
        _kill_process_tree(process)
        # SIGKILL can't be ignored: the group is done, and its ID may be
        # reused once its members are reaped.
        _forget_own_group(process)
        if leader_running:
            await _wait_reaped(process)

    @staticmethod
    def _process_lost(error: BaseException, *, accepted: bool) -> PiProcessLostError:
        qualifier = "after" if accepted else "before"
        suffix = (
            " The execution outcome is unknown and the prompt was not replayed." if accepted else ""
        )
        return PiProcessLostError(
            f"Pi process was lost {qualifier} accepting the prompt: {error}.{suffix}",
            accepted=accepted,
        )


class PiAdapter(RpcPoolAdapter):
    """Expose Pi as an A2A agent, with one RPC process and session per conversation.

    The first request of a context starts Pi lazily. Later ones reuse the process
    and its durable session, also after a server restart; a request without a
    context gets a new session. ``RpcPoolAdapter`` limits how many turns run at once
    and closes idle processes. Within a conversation turns are serialized, because
    Pi's asynchronous agent events are session-scoped rather than prompt-correlated.

    A cancel or a turn timeout stops the conversation's process; the next request
    starts Pi again on the same session. Its message then starts with a fixed note
    that the previous request was stopped (also after a crash), unless it is a slash
    command: Pi would answer that request again. After a turn that failed while Pi went
    on running, the note says that the previous request failed.

    ``file_input=True`` accepts inline text files next to a text prompt, with any
    model. They are saved in a private folder in ``working_dir`` for the turn, and Pi
    gets their paths, so it needs a tool that reads files. ``file_mime_types`` limits
    the types. Enable only for trusted clients: a file can hold instructions.

    ``file_output=True`` returns files placed in the turn's private outbox
    after Pi settles. Enable only for trusted clients with workspace write access.

    ``session_id`` fixes one session, for one conversation: other contexts are
    refused. ``enforce_single_context=False`` lets all contexts share one session.
    """

    def __init__(
        self,
        working_dir: str,
        *,
        pi_command: Sequence[str] | None = None,
        cli_args: Sequence[str] | None = None,
        session_id: str | None = None,
        session_dir: str | None = None,
        timeout: float = 600,
        startup_timeout: float = 30,
        cancel_grace_timeout: float = 10,
        env_vars: dict[str, str] | None = None,
        model: str | None = None,
        model_provider: str | None = None,
        enforce_single_context: bool = True,
        name: str = "",
        description: str = "",
        skills: list[dict] | None = None,
        provider: dict | None = None,
        documentation_url: str | None = None,
        icon_url: str | None = None,
        image_input: bool = False,
        image_mime_types: Sequence[str] | None = None,
        file_input: bool = False,
        file_mime_types: Sequence[str] | None = None,
        file_output: bool = False,
        _rpc_factory: Callable[[], PiRpcProcess] | None = None,
    ) -> None:
        if isinstance(pi_command, str):
            raise TypeError("pi_command must be a sequence of arguments, not a string")
        if isinstance(cli_args, str):
            raise TypeError("cli_args must be a sequence of arguments, not a string")
        if "--" in (cli_args or []):
            raise ValueError("cli_args must not contain '--'")
        super().__init__(working_dir, file_input, file_mime_types, file_output)
        self._image_policy = ImageInputPolicy(image_input, image_mime_types)
        if image_input:
            _validate_pi_image_args(cli_args or ())
        if session_id is not None and not re.fullmatch(
            r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", session_id
        ):
            raise ValueError(
                "session_id must contain only alphanumeric characters, '-', '_', "
                "and '.', and must start and end with an alphanumeric character"
            )

        self.pi_command = list(pi_command or ["pi"])
        self.cli_args = list(cli_args or [])
        self.session_id = session_id
        self.session_dir = session_dir or os.path.join(
            default_state_dir("pi", working_dir), "sessions"
        )
        self.timeout = timeout
        self.startup_timeout = startup_timeout
        self.cancel_grace_timeout = cancel_grace_timeout
        self.env_vars = dict(env_vars) if env_vars else {}
        self.model = model
        self.model_provider = model_provider
        self.enforce_single_context = enforce_single_context

        self._name = name
        self._description = description
        self._skills = skills or []
        self._provider = provider
        self._documentation_url = documentation_url
        self._icon_url = icon_url

        self._rpc_factory = _rpc_factory

    def get_metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name=self._name or "Pi",
            description=self._description or "Pi coding agent",
            streaming=True,
            input_modes=["text", *self._image_policy.mime_types, *self._file_types],
            output_modes=["text", *OUTPUT_TYPES] if self.file_output else ["text"],
            skills=self._skills,
            provider=self._provider,
            documentation_url=self._documentation_url,
            icon_url=self._icon_url,
        )

    def _conversation_name(self, context_id: str | None) -> str:
        if self.session_id is not None:
            return self.session_id
        return digest_name(context_id) if self.enforce_single_context else "a2a-pi-agent"

    def _new_conversation(self, name: str) -> _PiConversation:
        return _PiConversation(self, name)

    def _create_rpc(self, name: str) -> PiRpcProcess:
        if self._rpc_factory is not None:
            return self._rpc_factory()
        return PiRpcProcess(
            command=self.pi_command,
            cli_args=self.cli_args,
            working_dir=self.working_dir,
            session_id=name,
            session_dir=self.session_dir,
            env_vars=self.env_vars,
            provider=self.model_provider,
            model=self.model,
            timeout=self.timeout,
            startup_timeout=self.startup_timeout,
            cancel_grace_timeout=self.cancel_grace_timeout,
            image_mode=self._image_policy.enabled,
            file_mode=self.file_output or bool(self._file_types),
        )


class _PiConversation:
    """One A2A conversation: its Pi process, its turns and its unanswered-request note.

    Turns are serialized: a process runs one at a time. ``PiAdapter`` says which
    session this is, when a turn may run and when an idle process is closed.
    """

    def __init__(self, adapter: PiAdapter, name: str) -> None:
        self._adapter = adapter
        self._name = name
        self.turns = 0  # messages that run or wait here; counted by the adapter
        self._rpc: PiRpcProcess | None = None
        self._startup_lock = asyncio.Lock()
        self._turn_gate = RpcTurnGate(lambda: adapter._place(self))
        self._active_task_id: str | None = None
        self._checking_task_id: str | None = None
        self._checking_request: asyncio.Task | None = None
        self._bound_context_id: str | None = None
        self._pending_note = ""  # tells the next message of an unanswered request

    async def stream(
        self,
        user_input: str,
        context_id: str | None,
        context: Any,
        output: RpcFileTurn | None = None,
    ) -> AsyncIterator[str]:
        task_id = (
            output.task_id if output else context.task_id if context else (context_id or "_direct")
        )

        self._raise_if_cancelled(task_id)
        async with self._adapter._turn_input(
            self._turn_gate, task_id, context, user_input, output
        ) as (user_input, image_blocks, deadline):
            self._raise_if_cancelled(task_id)
            self._bind_context(context_id)
            if image_blocks:
                self._checking_task_id = task_id

                async def check() -> PiRpcProcess:
                    rpc = await self._ensure_started_within(deadline)
                    self._raise_if_cancelled(task_id)
                    state = await self._image_state(rpc, deadline)
                    self._raise_if_cancelled(task_id)
                    if not model_supports_images(state):
                        raise UserFacingError("The active model does not support image input.")
                    self._raise_if_cancelled(task_id)
                    return rpc

                request = asyncio.create_task(check())
                self._checking_request = request
                try:
                    rpc = await request
                except asyncio.CancelledError:
                    if task_id in self._adapter._cancelled_tasks:
                        self._adapter._cancelled_tasks.discard(task_id)
                        raise CancelledByAdapterError(f"Task {task_id} was cancelled") from None
                    if self._adapter._closed:
                        raise RuntimeError("PiAdapter is closed") from None
                    raise
                finally:
                    self._checking_request = None
                    self._checking_task_id = None
            else:
                rpc = await self._ensure_started()
            self._raise_if_cancelled(task_id)
            if self._adapter._closed:
                raise RuntimeError("PiAdapter is closed")
            self._active_task_id = task_id
            lost = finished = False
            produced = False

            def can_send() -> None:
                if task_id in self._adapter._cancelled_tasks:
                    raise CancelledByAdapterError(f"Task {task_id} was cancelled")

            # A slash command must stay first in its message: the note waits.
            noted = not starts_with_slash_command(user_input)
            if noted:
                user_input = self._pending_note + user_input
            inner = (
                rpc.prompt(
                    user_input,
                    images=image_blocks,
                    deadline=deadline,
                    can_send=can_send,
                )
                if image_blocks or output is not None
                else rpc.prompt(user_input)
            )
            try:
                try:
                    async for chunk in inner:
                        produced = True
                        yield chunk
                    if output is not None:
                        produced = await output.collect()
                        if rpc.retried_error is not None and not output.files:
                            raise rpc.retried_error
                    finished = produced
                    if finished and noted:
                        self._pending_note = ""
                except (PiCommandTimeoutError, PiTurnTimeoutError):
                    if image_blocks:
                        raise AgentTimeoutError(
                            f"Command timed out after {self._adapter.timeout} seconds"
                        ) from None
                    raise
                except (CancelledByAdapterError, UserFacingError):
                    raise
                except PiTurnAbortedError as error:
                    if task_id in self._adapter._cancelled_tasks:
                        raise CancelledByAdapterError(f"Task {task_id} was cancelled") from error
                    raise
                except PiProcessLostError as error:
                    lost = True
                    if task_id in self._adapter._cancelled_tasks:
                        raise CancelledByAdapterError(f"Task {task_id} was cancelled") from error
                    if image_blocks:
                        raise RuntimeError("Pi image request failed") from None
                    raise
                except PiRpcError as error:
                    # E.g. cancelled before Pi accepted the prompt.
                    if task_id in self._adapter._cancelled_tasks:
                        raise CancelledByAdapterError(f"Task {task_id} was cancelled") from error
                    if image_blocks:
                        raise RuntimeError("Pi image request failed") from None
                    raise
                finally:
                    # Keep the lock until the inner turn has ended and its close
                    # (when one was needed) is done.
                    await inner.aclose()
            finally:
                self._active_task_id = None
                self._adapter._cancelled_tasks.discard(task_id)
                ended = lost or not rpc.is_running
                # Its request is unanswered in the session. A slash command leaves a
                # waiting note as it is.
                if not finished and (ended or rpc.run_started):
                    if noted or not self._pending_note:
                        self._pending_note = _STOPPED_NOTE if ended else _FAILED_NOTE
                if ended:
                    # Kills what Pi left in its process group.
                    await self._close_rpc(rpc)
            if not finished:
                # A turn can settle with no text and no error event; an empty
                # answer must not be reported as success.
                raise PiRpcError("Pi returned no output")

    async def cancel(self, task_id: str) -> None:
        if self._turn_gate.cancel(task_id):
            return
        self._adapter._cancelled_tasks.add(task_id)
        if task_id == self._checking_task_id and self._checking_request is not None:
            await _cancel_and_wait(self._checking_request)
            return

        if task_id == self._active_task_id and self._rpc is not None:
            await self._rpc.abort()

    def kill_now(self) -> None:
        """SIGKILL the Pi RPC process tree, synchronously (no SIGTERM grace)."""
        if self._rpc is not None:
            self._rpc.kill_now()

    async def close(self) -> None:
        if self._checking_request is not None:
            await _cancel_and_wait(self._checking_request)
        await self._turn_gate.close()
        async with self._startup_lock:
            if self._rpc is not None:
                await self._close_rpc(self._rpc)

    async def _ensure_started(self) -> PiRpcProcess:
        async with self._startup_lock:
            if self._adapter._closed:
                raise RuntimeError("PiAdapter is closed")
            if self._rpc is not None:
                if self._rpc.is_running:
                    return self._rpc
                await self._close_rpc(self._rpc)
                if self._adapter._closed:  # close() came meanwhile
                    raise RuntimeError("PiAdapter is closed")

            rpc = self._rpc = self._adapter._create_rpc(self._name)
            try:
                await rpc.start()
            except BaseException:  # a cancel during startup must not orphan Pi
                await self._close_rpc(rpc)
                raise
            if self._adapter._closed:  # close() came as the start finished
                await self._close_rpc(rpc)
                raise RuntimeError("PiAdapter is closed")
            return rpc

    async def _close_rpc(self, rpc: PiRpcProcess) -> None:
        """Close *rpc* and forget it. A cancelled caller leaves ``_rpc`` set.

        ``_rpc`` is set from before the start until the close has returned, so the
        next start joins a close that is still under way (two processes would write
        one session) and kill_now() reaches it.
        """
        try:
            # Shielded: cancelling this request must not abandon the close.
            await asyncio.shield(rpc.close())
        except Exception:
            self._forget_rpc(rpc)
            raise
        self._forget_rpc(rpc)

    def _forget_rpc(self, rpc: PiRpcProcess) -> None:
        if self._rpc is rpc:
            self._rpc = None

    async def _ensure_started_within(self, deadline: float | None) -> PiRpcProcess:
        if deadline is None:
            return await self._ensure_started()
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise AgentTimeoutError(f"Command timed out after {self._adapter.timeout} seconds")
        try:
            async with asyncio.timeout(remaining):
                return await self._ensure_started()
        except TimeoutError:
            raise AgentTimeoutError(
                f"Command timed out after {self._adapter.timeout} seconds"
            ) from None

    async def _image_state(self, rpc: PiRpcProcess, deadline: float | None) -> dict[str, Any]:
        if deadline is None:
            timeout = None
        else:
            timeout = deadline - asyncio.get_running_loop().time()
            if timeout <= 0:
                raise AgentTimeoutError(f"Command timed out after {self._adapter.timeout} seconds")
        try:
            return await rpc.request({"type": "get_state"}, timeout=timeout, deadline=deadline)
        except PiCommandTimeoutError:
            await self._close_rpc(rpc)
            raise AgentTimeoutError(
                f"Command timed out after {self._adapter.timeout} seconds"
            ) from None
        except (PiRpcError, OSError):
            if self._adapter._closed:
                raise RuntimeError("PiAdapter is closed") from None
            raise UserFacingError("Pi could not verify image input support.") from None

    def _bind_context(self, context_id: str | None) -> None:
        if not self._adapter.enforce_single_context or context_id is None:
            return
        if self._bound_context_id is None:
            self._bound_context_id = context_id
            return
        if self._bound_context_id != context_id:
            # The client must not learn the other context's id.
            logger.warning(
                "PiAdapter is bound to A2A context %r; refused %r",
                self._bound_context_id,
                context_id,
            )
            raise UserFacingError(_ONE_CONVERSATION)

    def _raise_if_cancelled(self, task_id: str) -> None:
        if task_id in self._adapter._cancelled_tasks:
            self._adapter._cancelled_tasks.discard(task_id)
            raise CancelledByAdapterError(f"Task {task_id} was cancelled before execution started")
