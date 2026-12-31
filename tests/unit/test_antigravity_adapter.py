"""Tests for AntigravityAdapter (Google Antigravity CLI, ``agy``).

Covers: _build_command, _parse_invoke_output, _handle_stream_line, the
error hooks, invoke and stream with a mocked subprocess, resuming a
conversation, session persistence, metadata, loader, flat import, and file
and image input (options, prompt, order, cleanup on every way a turn can end).

The event shapes follow what agy 1.5.13 printed in live runs, trimmed: the
helpers omit the "\n" delta each agent step ends with, except in the
live-shape test below.

The stream-json shapes follow the documented headless output: one ``init``
event, ``step_update`` events (agent text in ``text_delta`` of
``agent_response`` steps), and one final ``result`` envelope.
"""

import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import traceback
from contextlib import aclosing
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from a2a.types import Message, Part

from a2a_adapter._file_output import OUTPUT_TYPES
from a2a_adapter.base_adapter import default_state_dir
from a2a_adapter.exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError
from a2a_adapter.integrations import antigravity
from a2a_adapter.integrations.antigravity import AntigravityAdapter
from a2a_adapter.loader import load_adapter
from a2a_adapter.server import build_agent_card, to_a2a

# ──── Helpers ────

CONV = "c3b66b04-0000-4000-8000-000000000001"


def _make_context(task_id: str = "task-1"):
    ctx = MagicMock()
    ctx.task_id = task_id
    return ctx


def _init(conversation_id: str = CONV) -> dict:
    return {
        "event": "init",
        "conversation_id": conversation_id,
        "init": {
            "cwd": "/home/user/project",
            "tools": ["ask_permission", "run_command"],
            "permission_mode": "auto",
        },
    }


def _delta(text: str, step_index: int = 1, conversation_id: str = CONV) -> dict:
    return {
        "event": "step_update",
        "step_update": {
            "conversation_id": conversation_id,
            "step_index": step_index,
            "state": "ACTIVE",
            "step_type": "agent_response",
            "text_delta": text,
        },
    }


def _tool_step(output: str) -> dict:
    return {
        "event": "step_update",
        "step_update": {
            "conversation_id": CONV,
            "step_index": 2,
            "state": "DONE",
            "step_type": "tool",
            "tool_name": "run_command",
            "tool_info": {
                "name": "run_command",
                "parameters": {"CommandLine": "ls"},
                "output": output,
            },
        },
    }


def _result(
    response: str = "",
    status: str = "SUCCESS",
    error: str | None = None,
    conversation_id: str = CONV,
) -> dict:
    result = {
        "conversation_id": conversation_id,
        "status": status,
        "response": response,
        "duration_seconds": 1.5,
        "num_turns": 1,
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }
    if error is not None:
        result["error"] = error
    return {"event": "result", "result": result}


def _stdout(*events: object) -> str:
    return "\n".join(json.dumps(e) for e in events) + "\n"


def _json_line(obj: dict) -> bytes:
    return (json.dumps(obj) + "\n").encode()


class AsyncLineIterator:
    """Simulates proc.stdout; each readline() yields to the loop, so runs interleave."""

    def __init__(self, lines: list[bytes]):
        self._lines = list(lines)

    async def readline(self) -> bytes:
        await asyncio.sleep(0)
        return self._lines.pop(0) if self._lines else b""


class AsyncChunkReader:
    """Simulates proc.stderr: returns its data once, then EOF."""

    def __init__(self, data: bytes = b""):
        self._data = data

    async def read(self, n: int = -1) -> bytes:
        data, self._data = self._data, b""
        return data


def _invoke_proc(stdout: str, stderr: str = "", returncode: int = 0) -> AsyncMock:
    proc = AsyncMock()
    proc.communicate = AsyncMock(return_value=(stdout.encode(), stderr.encode()))
    proc.returncode = returncode
    proc.pid = 4242
    proc.kill = MagicMock()
    return proc


def _stream_proc(events: list[dict], stderr: bytes = b"", returncode: int = 0) -> AsyncMock:
    proc = AsyncMock()
    proc.returncode = returncode
    proc.pid = 4343
    proc.stdout = AsyncLineIterator([_json_line(e) for e in events])
    proc.stderr = AsyncChunkReader(stderr)
    proc.kill = MagicMock()
    proc.wait = AsyncMock()
    return proc


async def _collect(adapter, text="hi", context_id="ctx-1", task_id="task-1") -> str:
    chunks = []
    async for chunk in adapter.stream(text, context_id=context_id, context=_make_context(task_id)):
        chunks.append(chunk)
    return "".join(chunks)


@pytest.fixture
def adapter(tmp_path):
    return AntigravityAdapter(
        working_dir=str(tmp_path),
        session_store_path=str(tmp_path / "sessions.json"),
    )


# ──── _build_command ────


class TestBuildCommand:
    def test_base_command_without_session(self, adapter):
        cmd = adapter._build_command("hello world", "_default")
        assert cmd.args[0] == "agy"
        assert cmd.args[cmd.args.index("--output-format") + 1] == "stream-json"
        assert "--disable-slash-commands" in cmd.args
        # One argument, last, so cli_args can't swallow it
        assert cmd.args[-1] == "--print=hello world"
        assert "-p" not in cmd.args
        assert cmd.stdin is None
        assert cmd.used_resume is False
        assert "--conversation" not in cmd.args
        assert "--dangerously-skip-permissions" not in cmd.args

    def test_command_with_session_resumes_conversation(self, adapter):
        adapter._sessions["ctx"] = CONV
        cmd = adapter._build_command("next", "ctx")
        assert cmd.args[cmd.args.index("--conversation") + 1] == CONV
        assert cmd.used_resume is True
        assert cmd.args[-1] == "--print=next"

    @pytest.mark.parametrize("prompt", ["--help", "-x", "- list items", "a=b", ""])
    def test_prompt_is_attached_to_the_flag(self, adapter, prompt):
        # agy 1.5.13 rejects `-p --help` ("flags provided but not defined")
        # but takes `--print=--help` as the prompt.
        assert adapter._build_command(prompt, "_default").args[-1] == f"--print={prompt}"

    def test_cli_args_come_before_managed_flags(self, tmp_path):
        a = AntigravityAdapter(
            working_dir=str(tmp_path),
            cli_args=["--model", "gemini-3-pro"],
            agy_path="/opt/agy",
            session_store_path=str(tmp_path / "s.json"),
        )
        cmd = a._build_command("hi", "_default")
        assert cmd.args[:3] == ["/opt/agy", "--model", "gemini-3-pro"]

    def test_cli_args_must_not_be_a_string(self, tmp_path):
        with pytest.raises(TypeError):
            AntigravityAdapter(working_dir=str(tmp_path), cli_args="--model x")

    def test_skip_permissions_flag_when_enabled(self, tmp_path):
        a = AntigravityAdapter(
            working_dir=str(tmp_path),
            skip_permissions=True,
            session_store_path=str(tmp_path / "s.json"),
        )
        assert "--dangerously-skip-permissions" in a._build_command("hi", "k").args

    @pytest.mark.parametrize(("value", "expected"), [("1", True), ("true", True), ("no", False)])
    def test_skip_permissions_via_env_var(self, tmp_path, monkeypatch, value, expected):
        monkeypatch.setenv("A2A_ANTIGRAVITY_SKIP_PERMISSIONS", value)
        a = AntigravityAdapter(working_dir=str(tmp_path))
        assert a.skip_permissions is expected

    def test_explicit_skip_permissions_overrides_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("A2A_ANTIGRAVITY_SKIP_PERMISSIONS", "1")
        a = AntigravityAdapter(working_dir=str(tmp_path), skip_permissions=False)
        assert a.skip_permissions is False

    def test_skip_permissions_logs_warning(self, tmp_path, caplog):
        with caplog.at_level("WARNING"):
            AntigravityAdapter(working_dir=str(tmp_path), skip_permissions=True)
        assert "--dangerously-skip-permissions" in caplog.text

    def test_prompt_limit_counts_the_flag_prefix(self, adapter):
        # The argument is "--print=" + message; Linux caps one at 128 KiB incl. NUL.
        limit = 128 * 1024 - 1 - len("--print=")
        assert adapter._build_command("x" * limit, "_default").args[-1].startswith("--print=")
        with pytest.raises(UserFacingError, match="too long"):
            adapter._build_command("x" * (limit + 1), "_default")

    def test_prompt_over_the_argument_limit_is_rejected(self, adapter):
        # agy takes the prompt only as an argument; Linux caps one at 128 KiB.
        with pytest.raises(UserFacingError, match="too long"):
            adapter._build_command("x" * (128 * 1024), "_default")


# ──── _parse_invoke_output ────


class TestParseInvokeOutput:
    @pytest.mark.parametrize("char", ["\u2028", "\u2029", "\x85"])
    @pytest.mark.parametrize("end", ["\n", "\r\n"])
    def test_unicode_line_breaks_do_not_cut_a_record(self, adapter, char, end):
        def stdout(*events):
            return "".join(json.dumps(event, ensure_ascii=False) + end for event in events)

        answer = f"total is 42{char}done"
        out = stdout(_init(), _delta("Result: "), _delta(answer), _result(""))
        assert adapter._parse_invoke_output(out, "k").text == f"Result: {answer}"

        failed = stdout(_init(), _result(status="ERROR", error=answer))
        assert adapter._extract_error(failed) == answer

    def test_joins_agent_text_deltas_and_reads_conversation_id(self, adapter):
        out = _stdout(_init(), _delta("Hello "), _delta("world"), _result("Hello world"))
        result = adapter._parse_invoke_output(out, "k")
        assert result.text == "Hello world"
        assert result.session_id == CONV

    def test_tool_output_is_not_part_of_the_reply(self, adapter):
        out = _stdout(_init(), _tool_step("secret.txt"), _delta("Done."), _result("Done."))
        assert adapter._parse_invoke_output(out, "k").text == "Done."

    def test_falls_back_to_result_response_without_deltas(self, adapter):
        out = _stdout(_init(), _result("Only in the envelope"))
        assert adapter._parse_invoke_output(out, "k").text == "Only in the envelope"

    def test_empty_success_raises(self, adapter):
        # Known agy bug: SUCCESS with an empty response.
        out = _stdout(_init(), _result(""))
        with pytest.raises(RuntimeError, match="no output"):
            adapter._parse_invoke_output(out, "k")

    def test_error_status_raises_with_its_message(self, adapter):
        out = _stdout(_init(), _result(status="ERROR", error="quota exceeded"))
        with pytest.raises(RuntimeError, match="quota exceeded"):
            adapter._parse_invoke_output(out, "k")

    def test_waiting_status_raises(self, adapter):
        out = _stdout(_init(), _delta("Which file?"), _result("", status="WAITING"))
        with pytest.raises(RuntimeError, match="waiting on input"):
            adapter._parse_invoke_output(out, "k")

    def test_empty_success_still_stores_the_conversation(self, adapter):
        # The turn ran (and may have edited files); the next message resumes it.
        with pytest.raises(RuntimeError, match="no output"):
            adapter._parse_invoke_output(_stdout(_init(), _result("")), "k")
        assert adapter._sessions["k"] == CONV

    def test_failed_turn_does_not_store_the_conversation(self, adapter):
        out = _stdout(_init(), _result(status="ERROR", error="boom"))
        with pytest.raises(RuntimeError):
            adapter._parse_invoke_output(out, "k")
        assert "k" not in adapter._sessions

    @pytest.mark.parametrize("status", ["CANCELED", "INTERRUPTED", "INVALID", "RUNNING"])
    def test_other_non_success_statuses_raise(self, adapter, status):
        out = _stdout(_init(), _delta("partial"), _result("partial", status=status))
        with pytest.raises(RuntimeError, match=status):
            adapter._parse_invoke_output(out, "k")

    def test_missing_result_event_raises(self, adapter):
        # A run cut short never prints its envelope: don't pass partial text off as done.
        out = _stdout(_init(), _delta("half an ans"))
        with pytest.raises(RuntimeError, match="result"):
            adapter._parse_invoke_output(out, "k")

    def test_ignores_non_json_and_unknown_events(self, adapter):
        out = "warning: something\n" + _stdout(
            {"event": "telemetry", "x": 1}, ["not", "a", "dict"], _delta("ok"), _result("ok")
        )
        assert adapter._parse_invoke_output(out, "k").text == "ok"

    def test_empty_conversation_id_is_not_a_session(self, adapter):
        out = _stdout(_init(""), _delta("ok"), _result("ok", conversation_id=""))
        assert adapter._parse_invoke_output(out, "k").session_id is None

    def test_conversation_id_from_result_when_init_missing(self, adapter):
        out = _stdout(_delta("ok"), _result("ok"))
        assert adapter._parse_invoke_output(out, "k").session_id == CONV


# ──── _handle_stream_line ────


class TestHandleStreamLine:
    def test_init_does_not_store_the_conversation(self, adapter):
        # Stored only once a turn succeeds, as invoke() does.
        assert adapter._handle_stream_line(json.dumps(_init())) is None

    def test_agent_delta_yields_text(self, adapter):
        assert adapter._handle_stream_line(json.dumps(_delta("Hi"))).text == "Hi"

    def test_tool_step_is_skipped(self, adapter):
        assert adapter._handle_stream_line(json.dumps(_tool_step("x"))) is None

    def test_done_step_without_delta_is_skipped(self, adapter):
        line = _delta("")
        line["step_update"]["state"] = "DONE"
        del line["step_update"]["text_delta"]
        assert adapter._handle_stream_line(json.dumps(line)) is None

    def test_success_result_carries_session_id_only(self, adapter):
        event = adapter._handle_stream_line(json.dumps(_result("full text")))
        assert event.text is None and event.error is None
        assert event.session_id == CONV

    def test_error_result_is_an_error(self, adapter):
        event = adapter._handle_stream_line(json.dumps(_result(status="ERROR", error="boom")))
        assert "boom" in event.error

    def test_waiting_result_is_an_error(self, adapter):
        event = adapter._handle_stream_line(json.dumps(_result(status="WAITING")))
        assert "WAITING" in event.error

    def test_non_json_line_is_skipped(self, adapter):
        assert adapter._handle_stream_line("not json") is None
        assert adapter._handle_stream_line("[1, 2]") is None


# ──── Error hooks ────


class TestErrorHooks:
    def test_extract_error_reads_result_error(self, adapter):
        out = _stdout(_init(), _result(status="ERROR", error="unknown model 'x'"))
        assert adapter._extract_error(out) == "unknown model 'x'"

    def test_extract_error_none_without_result(self, adapter):
        assert adapter._extract_error(_stdout(_init())) is None

    def test_missing_conversation_warning_is_not_a_stale_error(self, adapter):
        # agy 1.5.13 doesn't fail on an unknown --conversation: it warns and
        # starts a new conversation. Matching the warning would re-run a turn
        # that already ran (the base retries an empty reply when this is True).
        adapter._sessions["k"] = CONV
        stderr = f'warning: conversation "{CONV}" not found'
        assert adapter._is_stale_session_error(_stdout(_init("new"), _result("")), stderr) is False

    def test_binary_not_found_message_names_the_path(self, adapter):
        assert "'agy'" in adapter._binary_not_found_message()


# ──── invoke() with a mocked subprocess ────


class TestInvoke:
    @pytest.mark.asyncio
    async def test_invoke_success_saves_conversation(self, adapter):
        proc = _invoke_proc(_stdout(_init(), _delta("42"), _result("42")))
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc) as spawn:
            text = await adapter.invoke("q", context_id="ctx-1", context=_make_context())
        assert text == "42"
        assert adapter._sessions["ctx-1"] == CONV
        args = spawn.call_args.args
        assert args[-1] == "--print=q"
        assert spawn.call_args.kwargs["cwd"] == adapter.working_dir

    @pytest.mark.asyncio
    async def test_second_message_resumes_the_conversation(self, adapter):
        first = _invoke_proc(_stdout(_init(), _delta("a"), _result("a")))
        second = _invoke_proc(_stdout(_init(), _delta("b"), _result("b")))
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec", side_effect=[first, second]
        ) as spawn:
            await adapter.invoke("one", context_id="ctx", context=_make_context("t1"))
            await adapter.invoke("two", context_id="ctx", context=_make_context("t2"))
        second_args = spawn.call_args_list[1].args
        assert second_args[second_args.index("--conversation") + 1] == CONV

    @pytest.mark.asyncio
    async def test_non_zero_exit_reports_envelope_error_over_stderr(self, adapter):
        proc = _invoke_proc(
            _stdout(_init(), _result(status="ERROR", error="unknown model 'nope'")),
            stderr="some progress noise",
            returncode=1,
        )
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError, match="unknown model 'nope'"):
                await adapter.invoke("q", context_id="c", context=_make_context())

    @pytest.mark.asyncio
    async def test_auth_failure_reports_stderr(self, adapter):
        proc = _invoke_proc("", stderr="authentication required", returncode=1)
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError, match="authentication required"):
                await adapter.invoke("q", context_id="c", context=_make_context())

    @pytest.mark.asyncio
    async def test_oversized_prompt_fails_before_spawning(self, adapter):
        with patch("a2a_adapter.base_adapter.create_subprocess_exec") as spawn:
            with pytest.raises(UserFacingError, match="too long"):
                await adapter.invoke("x" * (128 * 1024), context_id="c", context=_make_context())
            with pytest.raises(UserFacingError, match="too long"):
                await _collect(adapter, "x" * (128 * 1024))
        spawn.assert_not_called()

    @pytest.mark.asyncio
    async def test_binary_not_found(self, adapter):
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec", side_effect=FileNotFoundError()
        ):
            with pytest.raises(FileNotFoundError, match="Antigravity CLI"):
                await adapter.invoke("q", context_id="c", context=_make_context())


# ──── stream() with a mocked subprocess ────


class TestStream:
    @pytest.mark.asyncio
    async def test_stream_yields_deltas_and_saves_conversation(self, adapter):
        proc = _stream_proc(
            [_init(), _delta("Hel"), _tool_step("x"), _delta("lo"), _result("Hello")]
        )
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            assert await _collect(adapter) == "Hello"
        assert adapter._sessions["ctx-1"] == CONV

    @pytest.mark.asyncio
    async def test_stream_error_result_raises(self, adapter):
        proc = _stream_proc(
            [_init(), _result(status="ERROR", error="quota exceeded")], returncode=1
        )
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError, match="quota exceeded"):
                await _collect(adapter)

    @pytest.mark.asyncio
    async def test_stream_empty_success_raises(self, adapter):
        proc = _stream_proc([_init(), _result("")])
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError, match="no output"):
                await _collect(adapter)

    @pytest.mark.asyncio
    async def test_stream_falls_back_to_result_response_without_deltas(self, adapter):
        proc = _stream_proc([_init(), _tool_step("x"), _result("Only in the envelope")])
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            assert await _collect(adapter) == "Only in the envelope"
        assert adapter._sessions["ctx-1"] == CONV

    @pytest.mark.asyncio
    async def test_stream_does_not_repeat_response_after_deltas(self, adapter):
        proc = _stream_proc([_init(), _delta("Hi"), _result("Hi")])
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            assert await _collect(adapter) == "Hi"

    @pytest.mark.asyncio
    async def test_stream_without_result_event_raises(self, adapter):
        proc = _stream_proc([_init(), _delta("half an ans")])
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError, match="result"):
                await _collect(adapter)

    @pytest.mark.asyncio
    async def test_stream_failed_turn_does_not_store_the_conversation(self, adapter):
        proc = _stream_proc([_init(), _result(status="ERROR", error="boom")], returncode=1)
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError, match="boom"):
                await _collect(adapter)
        assert "ctx-1" not in adapter._sessions

    @pytest.mark.asyncio
    async def test_stream_empty_success_stores_the_conversation(self, adapter):
        proc = _stream_proc([_init(), _result("")])
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError, match="no output"):
                await _collect(adapter)
        assert adapter._sessions["ctx-1"] == CONV

    @pytest.mark.asyncio
    async def test_concurrent_streams_keep_their_own_state(self, tmp_path):
        a = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=str(tmp_path / "s"))
        procs = [
            _stream_proc(
                [
                    _init("c-1"),
                    _delta("one", conversation_id="c-1"),
                    _result("one", conversation_id="c-1"),
                ]
            ),
            _stream_proc([_init("c-2"), _result("two", conversation_id="c-2")]),
        ]
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", side_effect=procs):
            results = await asyncio.gather(
                _collect(a, context_id="x", task_id="t1"), _collect(a, context_id="y", task_id="t2")
            )
        assert results == ["one", "two"]

    @pytest.mark.asyncio
    async def test_live_shape_multi_step_reply_matches_in_both_modes(self, tmp_path):
        # Recorded shape: each agent step ends with a "\n" delta, a tool step in
        # between, and the envelope's response is all agent text joined.
        def done_newline(i):
            e = _delta("\n", step_index=i)
            e["step_update"]["state"] = "DONE"
            return e

        events = [
            _init(),
            _delta("Starting now.", step_index=1),
            done_newline(1),
            _tool_step("ls output"),
            _delta("Finished now.", step_index=3),
            done_newline(3),
            _result("Starting now.\nFinished now.\n"),
        ]
        a1 = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=str(tmp_path / "1"))
        a2 = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=str(tmp_path / "2"))
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=_invoke_proc(_stdout(*events)),
        ):
            invoked = await a1.invoke("q", context_id="c", context=_make_context())
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec", return_value=_stream_proc(events)
        ):
            streamed = await _collect(a2)
        assert invoked == streamed == "Starting now.\nFinished now.\n"

    @pytest.mark.asyncio
    async def test_invoke_and_stream_give_the_same_reply(self, tmp_path):
        events = [_init(), _delta("The answer "), _delta("is 42."), _result("The answer is 42.")]
        a1 = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=str(tmp_path / "1"))
        a2 = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=str(tmp_path / "2"))
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=_invoke_proc(_stdout(*events)),
        ):
            invoked = await a1.invoke("q", context_id="c", context=_make_context())
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec", return_value=_stream_proc(events)
        ):
            streamed = await _collect(a2)
        assert invoked == streamed == "The answer is 42."


# ──── Resume, retry and stream lifecycle ────

GONE = "0b5e1e7e-dead-4000-8000-000000000000"
MISSING_WARNING = f'warning: conversation "{GONE}" not found'


class TestResumeAndLifecycle:
    @pytest.mark.asyncio
    async def test_missing_conversation_starts_a_new_one_and_warns(self, adapter, caplog):
        # What agy 1.5.13 does for an unknown --conversation: a warning on
        # stderr, a new conversation, exit 0.
        adapter._sessions["ctx"] = GONE
        proc = _invoke_proc(_stdout(_init(), _delta("hi"), _result("hi")), stderr=MISSING_WARNING)
        with caplog.at_level("WARNING"):
            with patch(
                "a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc
            ) as spawn:
                text = await adapter.invoke("q", context_id="ctx", context=_make_context())
        assert text == "hi"
        assert spawn.call_count == 1
        assert adapter._sessions["ctx"] == CONV
        assert GONE in caplog.text and "new conversation" in caplog.text

    @pytest.mark.asyncio
    async def test_stream_missing_conversation_starts_a_new_one_and_warns(self, adapter, caplog):
        adapter._sessions["ctx-1"] = GONE
        proc = _stream_proc([_init(), _delta("hi"), _result("hi")], stderr=MISSING_WARNING.encode())
        with caplog.at_level("WARNING"):
            with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
                assert await _collect(adapter) == "hi"
        assert adapter._sessions["ctx-1"] == CONV
        assert GONE in caplog.text and "new conversation" in caplog.text

    @pytest.mark.asyncio
    async def test_resumed_conversation_does_not_warn(self, adapter, caplog):
        adapter._sessions["ctx"] = CONV
        proc = _invoke_proc(_stdout(_init(), _delta("hi"), _result("hi")))
        with caplog.at_level("WARNING"):
            with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
                await adapter.invoke("q", context_id="ctx", context=_make_context())
        assert "new conversation" not in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["invoke", "stream"])
    async def test_empty_reply_in_a_new_conversation_is_not_retried(self, adapter, mode):
        # The turn ran (and may have changed files): running it again would repeat it.
        key = "ctx-1"
        adapter._sessions[key] = GONE
        if mode == "invoke":
            proc = _invoke_proc(_stdout(_init(), _result("")), stderr=MISSING_WARNING)
        else:
            proc = _stream_proc([_init(), _result("")], stderr=MISSING_WARNING.encode())
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc) as spawn:
            with pytest.raises(RuntimeError, match="no output"):
                if mode == "invoke":
                    await adapter.invoke("q", context_id=key, context=_make_context())
                else:
                    await _collect(adapter, context_id=key)
        assert spawn.call_count == 1
        assert adapter._sessions[key] == CONV

    @pytest.mark.asyncio
    async def test_resumed_run_that_dies_silently_retries_once_fresh(self, adapter):
        # The base adapter's rule: a resumed run with a non-zero exit and no
        # output at all retries once without --conversation.
        adapter._sessions["ctx-1"] = GONE
        dead = _stream_proc([], returncode=1)
        fresh = _stream_proc([_init(), _delta("fresh"), _result("fresh")])
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec", side_effect=[dead, fresh]
        ) as spawn:
            assert await _collect(adapter) == "fresh"
        assert "--conversation" not in spawn.call_args_list[1].args
        assert adapter._sessions["ctx-1"] == CONV

    @pytest.mark.asyncio
    async def test_resumed_stream_that_died_after_running_tools_is_not_retried(self, adapter):
        # No agent text yet, but a tool ran: running the turn again would repeat it.
        adapter._sessions["ctx-1"] = CONV
        proc = _stream_proc([_init(), _tool_step("rm -rf build")], returncode=1)
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc) as spawn:
            with pytest.raises(RuntimeError, match="not retried"):
                await _collect(adapter)
        assert spawn.call_count == 1
        assert adapter._sessions["ctx-1"] == CONV

    @pytest.mark.asyncio
    async def test_retried_stream_gets_fresh_run_state(self, adapter):
        # The first attempt's state must not carry over into the retry.
        adapter._sessions["ctx-1"] = GONE
        dead = _stream_proc([], returncode=1)
        fresh = _stream_proc([_init(), _delta("cut short")])
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", side_effect=[dead, fresh]):
            with pytest.raises(RuntimeError, match="without a result"):
                await _collect(adapter)

    @pytest.mark.asyncio
    async def test_each_step_in_its_own_task(self, adapter):
        # Consumers like create_task(gen.__anext__()) run every step in a copied context.
        events = [_init(), _delta("Hel"), _delta("lo"), _result("Hello")]
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec", return_value=_stream_proc(events)
        ):
            gen = adapter.stream("q", context_id="ctx-1", context=_make_context())
            chunks = []
            while True:
                try:
                    chunks.append(await asyncio.create_task(gen.__anext__()))
                except StopAsyncIteration:
                    break
        assert chunks == ["Hel", "lo"]

    @pytest.mark.asyncio
    async def test_closing_the_stream_early_kills_agy(self, adapter):
        events = [_init(), _delta("Hel"), _delta("lo"), _result("Hello")]
        with (
            patch(
                "a2a_adapter.base_adapter.create_subprocess_exec",
                return_value=_stream_proc(events),
            ),
            patch("a2a_adapter.base_adapter._kill_process_tree") as kill,
        ):
            gen = adapter.stream("q", context_id="ctx-1", context=_make_context())
            assert await gen.__anext__() == "Hel"
            await gen.aclose()
            kill.assert_called_once()
            assert adapter._active_processes == {}

    @pytest.mark.asyncio
    async def test_cancelling_a_step_kills_agy(self, adapter):
        class _Blocking(AsyncLineIterator):
            async def readline(self) -> bytes:
                if not self._lines:
                    await asyncio.Event().wait()  # agy still working
                return await super().readline()

        proc = _stream_proc([])
        proc.stdout = _Blocking([_json_line(_init()), _json_line(_delta("Hel"))])
        with (
            patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc),
            patch("a2a_adapter.base_adapter._kill_process_tree") as kill,
        ):
            gen = adapter.stream("q", context_id="ctx-1", context=_make_context())
            assert await gen.__anext__() == "Hel"
            step = asyncio.create_task(gen.__anext__())
            await asyncio.sleep(0.01)
            step.cancel()
            with pytest.raises(asyncio.CancelledError):
                await step
            kill.assert_called_once()
            assert adapter._active_processes == {}

    @pytest.mark.asyncio
    async def test_invoke_between_chunks_does_not_touch_the_stream(self, tmp_path):
        streamer = AntigravityAdapter(
            working_dir=str(tmp_path), session_store_path=str(tmp_path / "a")
        )
        other = AntigravityAdapter(
            working_dir=str(tmp_path), session_store_path=str(tmp_path / "b")
        )
        stream_proc = _stream_proc([_init(), _delta("Hel"), _delta("lo"), _result("Hello")])
        invoke_proc = _invoke_proc(
            _stdout(_init("c-9"), _delta("x"), _result("x", conversation_id="c-9"))
        )
        chunks = []
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=[stream_proc, invoke_proc],
        ):
            async for chunk in streamer.stream("q", context_id="s", context=_make_context("t1")):
                chunks.append(chunk)
                if len(chunks) == 2:  # after the last delta, before the result line
                    await other.invoke("q", context_id="o", context=_make_context("t2"))
        assert chunks == ["Hel", "lo"]

    @pytest.mark.asyncio
    async def test_two_streams_interleaved_in_one_task(self, tmp_path):
        a = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=str(tmp_path / "s"))
        procs = [
            _stream_proc(
                [
                    _init("c-1"),
                    _delta("a1", conversation_id="c-1"),
                    _delta("a2", conversation_id="c-1"),
                    _result("a", conversation_id="c-1"),
                ]
            ),
            _stream_proc(
                [
                    _init("c-2"),
                    _delta("b1", conversation_id="c-2"),
                    _result("b", conversation_id="c-2"),
                ]
            ),
        ]
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", side_effect=procs):
            g1 = a.stream("q", context_id="x", context=_make_context("t1"))
            g2 = a.stream("q", context_id="y", context=_make_context("t2"))
            first = [await g1.__anext__(), await g2.__anext__()]
            rest1 = [c async for c in g1]
            rest2 = [c async for c in g2]
        assert first == ["a1", "b1"] and rest1 == ["a2"] and rest2 == []

    @pytest.mark.asyncio
    async def test_unrelated_error_does_not_drop_the_conversation(self, adapter):
        adapter._sessions["ctx"] = CONV
        proc = _invoke_proc(_stdout(_result(status="ERROR", error="quota exceeded")), returncode=1)
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError, match="quota exceeded"):
                await adapter.invoke("q", context_id="ctx", context=_make_context())
        assert adapter._sessions["ctx"] == CONV


# ──── Persistence, metadata, wiring ────


class TestSessionsAndMetadata:
    @staticmethod
    def _seed_store(tmp_path):
        seeded = {"ctx-1": CONV, "_default": "legacy-conv"}
        store = tmp_path / "sessions.json"
        store.write_text(json.dumps(seeded))
        return store, seeded

    @staticmethod
    def _invoke_events(conversation_id):
        return _stdout(
            _init(conversation_id),
            _delta("ok", conversation_id=conversation_id),
            _result("ok", conversation_id=conversation_id),
        )

    @pytest.mark.asyncio
    async def test_context_free_invoke_neither_resumes_nor_persists(self, tmp_path, monkeypatch):
        """Two context-free invokes (and one after a restart) never pass
        --conversation, write nothing to the store, and cannot evict the
        named conversations even at a cap of 2. Explicit named and
        "_default" contexts still resume."""
        monkeypatch.setattr(AntigravityAdapter, "_MAX_SESSIONS", 2)
        store, seeded = self._seed_store(tmp_path)
        procs = [
            _invoke_proc(self._invoke_events("transient-1")),
            _invoke_proc(self._invoke_events("transient-2")),
            _invoke_proc(self._invoke_events("transient-3")),
            _invoke_proc(self._invoke_events(CONV)),
            _invoke_proc(self._invoke_events("legacy-conv")),
        ]
        adapter = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=str(store))
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", side_effect=procs) as spawn:
            await adapter.invoke("a", context=_make_context("t1"))
            await adapter.invoke("b", context=_make_context("t2"))
            assert all("--conversation" not in call.args for call in spawn.call_args_list)
            assert adapter._sessions == seeded
            assert json.loads(store.read_text()) == seeded

            restarted = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=str(store))
            assert restarted._sessions == seeded
            await restarted.invoke("c", context=_make_context("t3"))
            assert "--conversation" not in spawn.call_args_list[2].args
            assert restarted._sessions == seeded
            assert json.loads(store.read_text()) == seeded

            await restarted.invoke("again", context_id="ctx-1", context=_make_context("t4"))
            await restarted.invoke("again", context_id="_default", context=_make_context("t5"))
        named_args = spawn.call_args_list[3].args
        assert named_args[named_args.index("--conversation") + 1] == CONV
        default_args = spawn.call_args_list[4].args
        assert default_args[default_args.index("--conversation") + 1] == "legacy-conv"
        assert restarted._sessions == seeded
        assert json.loads(store.read_text()) == seeded

    @pytest.mark.asyncio
    async def test_context_free_stream_neither_resumes_nor_persists(self, tmp_path, monkeypatch):
        """Streaming follows the same rule: context-free streams never
        pass --conversation and never persist, across a restart; named
        and explicit "_default" streams still resume."""
        monkeypatch.setattr(AntigravityAdapter, "_MAX_SESSIONS", 2)
        store, seeded = self._seed_store(tmp_path)

        def stream_events(conversation_id):
            return [
                _init(conversation_id),
                _delta("ok", conversation_id=conversation_id),
                _result("ok", conversation_id=conversation_id),
            ]

        procs = [
            _stream_proc(stream_events("transient-1")),
            _stream_proc(stream_events("transient-2")),
            _stream_proc(stream_events("transient-3")),
            _stream_proc(stream_events(CONV)),
            _stream_proc(stream_events("legacy-conv")),
        ]
        adapter = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=str(store))

        async def collect(target, **kwargs):
            chunks = []
            async for chunk in target.stream("x", **kwargs):
                chunks.append(chunk)
            return "".join(chunks)

        with patch("a2a_adapter.base_adapter.create_subprocess_exec", side_effect=procs) as spawn:
            assert await collect(adapter, context=_make_context("t1")) == "ok"
            assert await collect(adapter, context=_make_context("t2")) == "ok"
            assert all("--conversation" not in call.args for call in spawn.call_args_list)
            assert adapter._sessions == seeded
            assert json.loads(store.read_text()) == seeded

            restarted = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=str(store))
            assert restarted._sessions == seeded
            assert await collect(restarted, context=_make_context("t3")) == "ok"
            assert "--conversation" not in spawn.call_args_list[2].args
            assert restarted._sessions == seeded
            assert json.loads(store.read_text()) == seeded

            await collect(restarted, context_id="ctx-1", context=_make_context("t4"))
            await collect(restarted, context_id="_default", context=_make_context("t5"))
        named_args = spawn.call_args_list[3].args
        assert named_args[named_args.index("--conversation") + 1] == CONV
        default_args = spawn.call_args_list[4].args
        assert default_args[default_args.index("--conversation") + 1] == "legacy-conv"
        assert restarted._sessions == seeded
        assert json.loads(store.read_text()) == seeded

    @pytest.mark.asyncio
    async def test_context_free_empty_output_does_not_save(self, tmp_path):
        """Antigravity's adapter-specific empty-output save (a turn that ran
        but returned no text) also stores nothing for a context-free call,
        while the named mapping on disk is untouched."""
        store, seeded = self._seed_store(tmp_path)
        adapter = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=str(store))
        proc = _invoke_proc(
            _stdout(_init("transient-empty"), _result("", conversation_id="transient-empty"))
        )
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError, match="no output"):
                await adapter.invoke("q", context=_make_context("t1"))
        assert adapter._sessions == seeded
        assert json.loads(store.read_text()) == seeded

    @pytest.mark.asyncio
    async def test_conversation_survives_restart(self, tmp_path):
        store = str(tmp_path / "sessions.json")
        a1 = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=store)
        proc = _invoke_proc(_stdout(_init(), _delta("a"), _result("a")))
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            await a1.invoke("q", context_id="ctx", context=_make_context())
        a2 = AntigravityAdapter(working_dir=str(tmp_path), session_store_path=store)
        assert a2._build_command("next", "ctx").used_resume is True

    def test_default_session_store_path(self, tmp_path):
        a = AntigravityAdapter(working_dir=str(tmp_path))
        expected = os.path.join(default_state_dir("antigravity", str(tmp_path)), "sessions.json")
        assert a._session_store_path == expected

    def test_kills_tool_processes_that_left_its_group(self, adapter):
        # agy starts each terminal-tool command in a session of its own, so a
        # group kill alone leaves it running after cancel or timeout.
        assert adapter._kill_detached_descendants is True

    def test_metadata_defaults(self, adapter):
        meta = adapter.get_metadata()
        assert meta.name == "Antigravity"
        assert meta.streaming is True
        assert adapter.supports_streaming() is True

    def test_metadata_custom(self, tmp_path):
        skills = [{"id": "s", "name": "S", "description": "d", "tags": ["t"]}]
        a = AntigravityAdapter(
            working_dir=str(tmp_path), name="Reviewer", description="Reviews", skills=skills
        )
        meta = a.get_metadata()
        assert (meta.name, meta.description, meta.skills) == ("Reviewer", "Reviews", skills)

    def test_build_agent_card(self, adapter):
        card = build_agent_card(adapter)
        assert card.name == "Antigravity"
        assert card.capabilities.streaming is True

    def test_load_adapter(self, tmp_path):
        a = load_adapter(
            {"adapter": "antigravity", "working_dir": str(tmp_path), "skip_permissions": True}
        )
        assert isinstance(a, AntigravityAdapter)
        assert a.skip_permissions is True

    def test_flat_imports(self):
        from a2a_adapter import AntigravityAdapter as Flat
        from a2a_adapter.integrations import AntigravityAdapter as Pkg

        assert Flat is Pkg is AntigravityAdapter


# ──── File and image input ────

FILE_TYPES = [
    "text/plain",
    "text/markdown",
    "text/csv",
    "application/json",
    "text/x-log",
    "text/x-diff",
    "text/x-patch",
]
IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp", "image/gif"]
SECRET = "private-content-7c1e"
FOLDER = re.compile(r"\.a2a-files-[^/\s]+")
OK = [_init(), _delta("done"), _result("done")]
ENCRYPTED = "Encrypted PDFs are not supported. Send a copy without a password or restrictions."


def _file(data=SECRET.encode(), media_type="text/plain"):
    return Part(raw=data, media_type=media_type, filename="../private-name.txt")


def _pdf(body=SECRET.encode()):
    data = b"%PDF-1.7\n" + body + b"\n%%EOF\n"
    return Part(raw=data, media_type="application/pdf")


def _image(fmt="PNG", *, frames=1):
    pytest.importorskip("PIL")
    from PIL import Image, PngImagePlugin

    options = {}
    if fmt == "PNG":
        options["pnginfo"] = PngImagePlugin.PngInfo()
        options["pnginfo"].add_text("Comment", SECRET)
    if frames > 1:
        rest = [Image.new("RGB", (3, 2), "blue") for _ in range(frames - 1)]
        options |= {"save_all": True, "append_images": rest}
    buffer = BytesIO()
    Image.new("RGB", (3, 2), "gold").save(buffer, fmt, **options)
    return Part(raw=buffer.getvalue(), media_type=f"image/{fmt.lower()}")


def _file_context(*parts, task_id="task-1"):
    parts = parts or (Part(text="Read it"), _file())
    return SimpleNamespace(task_id=task_id, message=Message(parts=parts))


class FakeAgy:
    """Stands in for create_subprocess_exec and records when the files exist.

    ``log`` holds ``(event, files still exist)`` for every spawn, kill() and
    finished wait(), so an interrupted wait is missing from it. Tests check it in their own body: an assert raised in here would be
    swallowed by the cleanup code under test.
    """

    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.before: list[dict] = []  # printed at once
        self.after: list[dict] = OK  # printed when the gate opens
        self.gate = asyncio.Event()
        self.gate.set()
        self.burst = 0.0  # seconds of tool steps already in the pipe, read without a pause
        self.lingers = False  # close stdout, then keep running until killed
        self.lingering = asyncio.Event()
        self.code = 0
        self.stderr = ""
        self.prepare = None  # called with "<path>: <content>" before the process is built
        self.spawning = None  # coroutine function awaited before the process is returned
        self.running = asyncio.Event()  # agy printed ``before`` and is now working
        self.argvs: list[tuple[str, ...]] = []
        self.contents: list[list[bytes]] = []
        self.outputs: dict[str, bytes] = {}
        self.log: list[tuple[str, bool]] = []

    @property
    def prompts(self) -> list[str]:
        return [argv[-1] for argv in self.argvs]

    async def __call__(self, *argv, **kwargs):
        self.argvs.append(argv)
        paths = [self.workdir / line[2:] for line in argv[-1].splitlines() if FOLDER.search(line)]
        self.contents.append([path.read_bytes() for path in paths])
        if self.prepare is not None:
            self.prepare(f"{paths[0]}: {SECRET}")
        if match := re.search(r"`(\.a2a-out-[^/`]+/files)`", argv[-1]):
            folder = self.workdir / match[1]
            for name, data in self.outputs.items():
                (folder / name).write_bytes(data)
            paths.append(folder)
        process = _FakeProcess(self, paths)
        process.note("spawn")
        if self.spawning is not None:
            await self.spawning()
        return process


class _FakeProcess:
    pid = 4444

    def __init__(self, fake: FakeAgy, paths: list[Path]) -> None:
        self._fake, self._paths = fake, paths
        self._before, self._after = list(fake.before), list(fake.after)
        self._killed = asyncio.Event()
        self._burst_end = asyncio.get_running_loop().time() + fake.burst
        self.returncode: int | None = None
        self.stdout = self
        self.stderr = AsyncChunkReader(fake.stderr.encode())

    def note(self, event: str) -> None:
        self._fake.log.append((event, bool(self._paths) and all(p.exists() for p in self._paths)))

    async def readline(self) -> bytes:
        if asyncio.get_running_loop().time() < self._burst_end:
            return _json_line(_tool_step("busy"))
        await asyncio.sleep(0)
        if self._before:
            return _json_line(self._before.pop(0))
        self._fake.running.set()
        await self._fake.gate.wait()
        return _json_line(self._after.pop(0)) if self._after else b""

    def kill(self) -> None:
        self.note("kill")
        self._killed.set()
        self.returncode = -9

    async def wait(self) -> int:
        if self._fake.lingers:
            self._fake.lingering.set()
            await self._killed.wait()
        await asyncio.sleep(0.01)
        self.note("wait")
        if self.returncode is None:
            self.returncode = self._fake.code
        return self.returncode


@pytest.fixture
def workdir(tmp_path):
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def make_adapter(tmp_path, workdir):
    def make(**options):
        store = str(tmp_path / "sessions.json")
        options = {"file_input": True, **options}
        return AntigravityAdapter(working_dir=str(workdir), session_store_path=store, **options)

    return make


@pytest.fixture
async def agy(workdir, monkeypatch):
    fake = FakeAgy(workdir)
    monkeypatch.setattr("a2a_adapter.base_adapter.create_subprocess_exec", fake)
    return fake


async def _run(adapter, mode, context=None, context_id="ctx", text="ignored"):
    context = context or _file_context()
    if mode == "invoke":
        return await adapter.invoke(text, context_id, context=context)
    return "".join([c async for c in adapter.stream(text, context_id, context=context)])


def _shown(error: BaseException, caplog) -> str:
    return "".join(traceback.format_exception(error)) + caplog.text


def _expect_private(shown: str, workdir: Path) -> None:
    """No path, file content or command line in an error or the log."""
    for private in (SECRET, ".a2a-files-", str(workdir), "--print=", "Read it"):
        assert private not in shown


class TestFileOptions:
    def test_off_by_default(self, make_adapter):
        off = make_adapter(file_input=False)
        assert off.get_metadata().input_modes == ["text"]
        assert off._rejects_attachments is True

    def test_on_lists_the_types_on_the_card(self, make_adapter):
        on = make_adapter()
        modes = ["text", "application/pdf", *FILE_TYPES]
        assert list(build_agent_card(on).default_input_modes) == modes
        assert on._rejects_attachments is False
        some = make_adapter(file_mime_types=["text/csv", "TEXT/Plain", "text/csv"])
        assert some.get_metadata().input_modes == ["text", "text/plain", "text/csv"]

    @pytest.mark.parametrize(
        ("options", "error"),
        [
            ({"file_input": "yes"}, "file_input must be a boolean."),
            ({"file_input": False, "file_mime_types": ["text/csv"]}, "requires file_input=True."),
            ({"file_mime_types": []}, "file_mime_types must be a non-empty sequence"),
            ({"file_mime_types": "text/csv"}, "file_mime_types must be a non-empty sequence"),
            ({"file_mime_types": ["application/zip"]}, "only supported file types."),
            ({"image_input": 1}, "image_input must be a boolean."),
            ({"image_mime_types": ["image/png"]}, "requires image_input=True."),
            (
                {"image_input": True, "image_mime_types": ["image/heic"]},
                "only supported image types.",
            ),
        ],
    )
    def test_bad_options_fail_at_startup(self, make_adapter, options, error):
        with pytest.raises(ValueError, match=re.escape(error)):
            make_adapter(**options)

    def test_images_on_the_card(self, make_adapter):
        pytest.importorskip("PIL")
        only = make_adapter(file_input=False, image_input=True)
        assert list(build_agent_card(only).default_input_modes) == ["text", *IMAGE_TYPES]
        assert only._rejects_attachments is False
        some = make_adapter(
            image_input=True,
            image_mime_types=["image/webp", "IMAGE/PNG"],
            file_mime_types=["text/csv", "application/pdf"],
        )
        modes = ["text", "image/png", "image/webp", "application/pdf", "text/csv"]
        assert some.get_metadata().input_modes == modes

    def test_only_images_need_pillow(self, make_adapter, monkeypatch):
        monkeypatch.setitem(sys.modules, "PIL", None)
        assert "application/pdf" in make_adapter().get_metadata().input_modes
        with pytest.raises(ValueError, match=re.escape("a2a-adapter[images]")):
            make_adapter(image_input=True)

    def test_a_card_lists_only_accepted_image_types(self, make_adapter, workdir):
        pytest.importorskip("PIL")
        on = make_adapter(image_input=True, image_mime_types=["image/png"])
        card = build_agent_card(on)
        to_a2a(on, agent_card=card)
        with pytest.raises(ValueError, match="exceeds the image input policy"):
            to_a2a(make_adapter(), agent_card=card)

        class Lists(AntigravityAdapter):
            def get_metadata(self):
                meta = super().get_metadata()
                meta.input_modes = ["text", "image/png"]
                return meta

        to_a2a(Lists(str(workdir), image_input=True))
        with pytest.raises(ValueError, match="exceeds the image input policy"):
            to_a2a(Lists(str(workdir)))

    def test_options_are_keyword_only(self, workdir):
        with pytest.raises(TypeError):
            AntigravityAdapter(str(workdir), 600, "agy", *[None] * 10, True)

    def test_loader(self, workdir):
        config = {"adapter": "antigravity", "working_dir": str(workdir), "file_input": True}
        loaded = load_adapter({**config, "file_mime_types": ["text/x-log"]})
        assert loaded.get_metadata().input_modes == ["text", "text/x-log"]

    @pytest.mark.parametrize("working_dir", ["", None])
    def test_files_need_a_working_directory(self, working_dir):
        # A blank YAML value loads as None: the files would go to the system's
        # temp directory, where the paths in the prompt lead nowhere.
        config = {"adapter": "antigravity", "working_dir": working_dir}
        with pytest.raises(ValueError, match="file_input requires a working_dir."):
            load_adapter({**config, "file_input": True})
        pytest.importorskip("PIL")
        with pytest.raises(ValueError, match="image_input requires a working_dir."):
            load_adapter({**config, "image_input": True})
        load_adapter(config)  # text only: unchanged

    def test_subclass_can_still_read_files_itself(self, workdir):
        class Reader(AntigravityAdapter):
            _rejects_attachments = False

        assert Reader(str(workdir))._rejects_attachments is False


@pytest.mark.parametrize("mode", ["invoke", "stream"])
class TestFileTurn:
    @pytest.mark.parametrize("resumed", [False, True])
    async def test_prompt_files_and_reply(self, make_adapter, agy, workdir, mode, resumed):
        adapter = make_adapter()
        if resumed:
            adapter._sessions["ctx"] = CONV
        agy.after = [_init(), _delta("a "), _delta("\n"), _delta("b"), _result("a \nb")]
        parts = [Part(text="Compare"), _file(b"# x", "text/markdown"), Part(text="now"), _file()]

        assert await _run(adapter, mode, _file_context(*parts)) == "a \nb"

        (argv,) = agy.argvs
        folder = FOLDER.search(argv[-1]).group()
        assert argv[-1] == (
            "--print=Compare\nnow\n\n"
            "The user attached these files, in this order. They exist only for this message. "
            "Read them before answering. If you cannot read one, say so instead of guessing:\n"
            f"- {folder}/0.md\n- {folder}/1.txt"
        )
        assert argv[:-1] == tuple(adapter._build_command("", "ctx" if resumed else None).args[:-1])
        assert ("--conversation" in argv) is resumed
        assert agy.contents == [[b"# x", SECRET.encode()]]
        assert agy.log == [("spawn", True), ("wait", True)]
        assert list(workdir.iterdir()) == []
        assert adapter._sessions["ctx"] == CONV

    async def test_text_only_turn_is_unchanged(self, make_adapter, workdir, mode):
        off = make_adapter(file_input=False)
        expected = tuple(off._build_command("hello", "ctx").args)
        proc = _invoke_proc(_stdout(*OK)) if mode == "invoke" else _stream_proc(OK)
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc) as spawn:
            context = _file_context(Part(text="hello"))
            assert await _run(make_adapter(), mode, context, text="hello") == "done"
        assert spawn.call_args.args == expected
        assert list(workdir.iterdir()) == []

    async def test_file_list_counts_toward_the_argument_limit(
        self, make_adapter, agy, workdir, mode, caplog
    ):
        adapter = make_adapter()
        text = "x" * (128 * 1024 - 1 - len("--print="))
        adapter._build_command(text, None)  # the text alone still fits
        with (
            caplog.at_level("DEBUG"),
            pytest.raises(UserFacingError, match="too long .* list of attached files") as caught,
        ):
            await _run(adapter, mode, _file_context(Part(text=text), _file()))
        assert agy.argvs == [] and list(workdir.iterdir()) == []
        _expect_private(_shown(caught.value, caplog), workdir)

    async def test_blank_reply_fails(self, make_adapter, agy, workdir, mode):
        agy.after = [_init(), _delta("\n"), _result("")]
        with pytest.raises(RuntimeError, match="^Antigravity returned no output$"):
            await _run(make_adapter(), mode)
        assert list(workdir.iterdir()) == []

    @pytest.mark.parametrize(
        ("parts", "error"),
        [
            ([_file()], "Antigravity requires a text prompt alongside files."),
            ([Part(text=" \n"), _file()], "Antigravity requires a text prompt alongside files."),
            ([_pdf()], "Antigravity requires a text prompt alongside files."),
        ],
    )
    async def test_missing_text_fails_without_waiting_for_its_turn(
        self, make_adapter, agy, workdir, mode, parts, error
    ):
        adapter = make_adapter()
        async with adapter._get_context_lock("ctx"), asyncio.timeout(5):
            with pytest.raises(UserFacingError, match=re.escape(error)):
                await _run(adapter, mode, _file_context(*parts), text="not a substitute")
        assert agy.argvs == [] and list(workdir.iterdir()) == []

    @pytest.mark.parametrize(
        ("part", "error"),
        [
            (lambda: _file(b"\0"), "Files must be valid UTF-8 text without NUL bytes."),
            (lambda: Part(url=""), "URL attachments are not supported. Send inline files instead."),
            (
                lambda: Part(raw=b"%PDF-1.7 cut", media_type="application/pdf"),
                "Invalid, truncated, or incorrectly labeled PDF.",
            ),
            (lambda: _image("GIF", frames=2), "Only static images are supported."),
            (
                lambda: Part(raw=_image("GIF").raw, media_type="image/png"),
                "Invalid, truncated, or incorrectly labeled image.",
            ),
            (lambda: _pdf(b"trailer\n<< /Size 9 /Encrypt 5 0 R >>"), ENCRYPTED),
            (lambda: _pdf(b"<</Type/XRef/Encrypt 5 0 R/Length 1>>stream\nx\nendstream"), ENCRYPTED),
        ],
        ids=["text", "url", "pdf", "animated", "label", "encrypted", "encrypted-xref-stream"],
    )
    async def test_bad_file_fails_when_its_turn_comes(
        self, make_adapter, agy, workdir, mode, part, error
    ):
        context = _file_context(Part(text="hi"), _file(), part())
        images = "image" in error
        adapter = make_adapter(image_input=images)
        adapter._sessions["ctx"] = CONV
        async with asyncio.timeout(5):
            async with adapter._get_context_lock("ctx"):
                job = asyncio.create_task(_run(adapter, mode, context))
                await asyncio.sleep(0.05)
                assert not job.done()
            with pytest.raises(UserFacingError) as caught:
                await job
        assert str(caught.value) == error
        assert agy.argvs == [] and list(workdir.iterdir()) == []
        assert adapter._sessions == {"ctx": CONV}

    @pytest.mark.parametrize("resumed", [False, True])
    async def test_images_pdfs_and_text_files_in_one_message(
        self, make_adapter, agy, workdir, mode, resumed
    ):
        adapter = make_adapter(image_input=True)
        if resumed:
            adapter._sessions["ctx"] = CONV
        # Only PDFs are searched for /Encrypt.
        files = [_image("JPEG"), _pdf(), _file(b"a,/Encrypt", "text/csv"), _image("PNG")]
        parts = [files[0], Part(text="Compare"), files[1], files[2], Part(text="now"), files[3]]
        assert await _run(adapter, mode, _file_context(*parts)) == "done"

        (argv,) = agy.argvs
        folder = FOLDER.search(argv[-1]).group()
        listed = [f"{folder}/{name}" for name in ("0.jpg", "1.pdf", "2.csv", "3.png")]
        assert argv[-1] == "--print=" + antigravity.prompt_with_files("Compare\nnow", listed)
        assert ("--conversation" in argv) is resumed
        assert agy.contents == [[part.raw for part in files]]
        assert agy.log == [("spawn", True), ("wait", True)]
        assert list(workdir.iterdir()) == []

    async def test_only_the_enabled_kind_is_accepted(self, make_adapter, agy, workdir, mode):
        text, image = Part(text="Look"), _image()
        images = make_adapter(file_input=False, image_input=True)
        assert await _run(images, mode, _file_context(text, image)) == "done"
        with pytest.raises(UserFacingError, match="^Missing or unsupported image MIME type.$"):
            await _run(images, mode, _file_context(text, _pdf()))
        with pytest.raises(UserFacingError, match="requires a text prompt alongside images.$"):
            await _run(images, mode, _file_context(image))
        files = make_adapter()
        assert await _run(files, mode, _file_context(text, _pdf())) == "done"
        with pytest.raises(UserFacingError, match="^Missing or unsupported file MIME type.$"):
            await _run(files, mode, _file_context(text, image))
        assert len(agy.argvs) == 2 and list(workdir.iterdir()) == []

    async def test_failed_media_turn_stays_private(self, make_adapter, agy, workdir, mode, caplog):
        def prepare(private):
            agy.stderr = private
            agy.after = [_init(), _result(status="ERROR", error=private)]

        agy.prepare = prepare
        context = _file_context(Part(text="Read it"), _image(), _pdf())
        with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as caught:
            await _run(make_adapter(image_input=True), mode, context)
        assert str(caught.value) == "Antigravity file request failed (RuntimeError)"
        assert len(agy.argvs) == 1 and list(workdir.iterdir()) == []
        _expect_private(_shown(caught.value, caplog), workdir)

    async def test_refused_pdf_drops_the_conversation_and_its_files(
        self, make_adapter, agy, workdir, mode
    ):
        adapter = make_adapter()
        adapter._sessions["ctx"] = CONV
        agy.after = [_init(), _result(status="ERROR", error=API_REFUSAL)]
        agy.code, agy.stderr = 3, f"error: {API_REFUSAL}"
        with pytest.raises(UserFacingError) as caught:
            await _run(adapter, mode, _file_context(Part(text="Read it"), _pdf()))
        assert str(caught.value) == BLOCKED
        assert agy.log == [("spawn", True), ("kill", True), ("wait", True)]
        assert adapter._sessions == {} and list(workdir.iterdir()) == []

    async def test_type_outside_the_subset_fails(self, make_adapter, agy, mode):
        with pytest.raises(UserFacingError, match="MIME"):
            await _run(make_adapter(file_mime_types=["text/csv"]), mode)
        assert agy.argvs == []

    @pytest.mark.parametrize("failure", ["spawn", "exit", "error", "no-result", "timeout"])
    async def test_failures_clean_up_and_stay_private(
        self, make_adapter, agy, workdir, mode, failure, caplog
    ):
        adapter = make_adapter(timeout=0.2 if failure == "timeout" else 30)
        expected = "Antigravity file request failed (RuntimeError)"
        log = [("spawn", True), ("wait", True)]
        killed = [("spawn", True), ("kill", True), ("wait", True)]

        def prepare(private):
            agy.stderr = private
            if failure == "spawn":
                raise OSError(private)
            if failure == "error":
                agy.after = [_init(), _delta("part"), _result(status="ERROR", error=private)]

        agy.prepare = prepare
        agy.after = [_init(), _delta("part")]
        if failure == "spawn":
            log, expected = [], "Antigravity file request failed (OSError)"
        elif failure == "exit":
            agy.code = 3
        elif failure == "error":
            log = killed
        elif failure == "no-result":
            expected = "Antigravity run ended without a result event"
        else:
            log, expected = killed, "Command timed out after 0.2 seconds"
            agy.before = agy.after
            agy.gate.clear()

        error = AgentTimeoutError if failure == "timeout" else RuntimeError
        with caplog.at_level("DEBUG"), pytest.raises(error) as caught:
            await _run(adapter, mode)
        assert str(caught.value) == expected
        assert len(agy.argvs) == 1 and agy.log == log
        assert list(workdir.iterdir()) == []
        assert "ctx" not in adapter._sessions and not adapter._active_processes
        _expect_private(_shown(caught.value, caplog), workdir)

    async def test_silent_failure_of_a_resumed_run_is_not_retried(
        self, make_adapter, agy, workdir, mode
    ):
        # A text-only turn retries here. A file turn passes its own command
        # builder, so the base runtime must not guess that the session is stale.
        adapter = make_adapter()
        adapter._sessions["ctx"] = CONV
        agy.after, agy.code = [], 1
        with pytest.raises(RuntimeError, match="file request failed"):
            await _run(adapter, mode)
        assert len(agy.argvs) == 1
        assert adapter._sessions["ctx"] == CONV
        assert list(workdir.iterdir()) == []

    @pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file modes")
    async def test_unwritable_working_directory(self, make_adapter, agy, workdir, mode, caplog):
        workdir.chmod(0o500)
        try:
            with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as caught:
                await _run(make_adapter(), mode)
        finally:
            workdir.chmod(0o700)
        assert str(caught.value) == "Could not save the files (PermissionError)"
        assert agy.argvs == []
        _expect_private(_shown(caught.value, caplog), workdir)


# What agy 1.6.6 prints when the model API refuses a file that is in the conversation
# (a PDF with a password): in that turn and, since agy keeps the file, in each later one.
API_REFUSAL = (
    "INVALID_ARGUMENT (code 400): Unable to process input: the file or media data is "
    "empty, corrupted, or malformed."
)
BLOCKED = (
    "Antigravity could not process a file in this conversation. Send your message again "
    "without that file. It starts without the earlier history."
)


@pytest.mark.parametrize("mode", ["invoke", "stream"])
@pytest.mark.parametrize("attached", [False, True], ids=["text", "file"])
class TestBlockedConversation:
    @staticmethod
    def _spawn(events, *, code=0, stderr=""):
        """A process for either path: invoke() of a text turn reads it as a whole."""
        proc = _stream_proc(events, stderr=stderr.encode(), returncode=code)
        proc.communicate = AsyncMock(return_value=(_stdout(*events).encode(), stderr.encode()))
        return proc

    def _refused(self, error=API_REFUSAL):
        events = [_init(), _result(status="ERROR", error=error)]
        return self._spawn(events, code=3, stderr=f"error: {error}")

    @staticmethod
    def _context(attached):
        return _file_context(*[Part(text="Read it"), _file()][: 1 + attached])

    async def test_it_is_dropped_and_the_next_message_starts_fresh(
        self, make_adapter, workdir, tmp_path, mode, attached, caplog
    ):
        adapter = make_adapter()
        adapter._remember_session("ctx", CONV)
        adapter._remember_session("other", "kept")
        fresh = self._spawn([_init("new"), _delta("done"), _result("done", conversation_id="new")])
        with (
            caplog.at_level("INFO"),
            patch(
                "a2a_adapter.base_adapter.create_subprocess_exec",
                side_effect=[self._refused(), fresh],
            ) as spawn,
        ):
            with pytest.raises(UserFacingError) as caught:
                await _run(adapter, mode, self._context(attached))
            assert str(caught.value) == BLOCKED
            assert spawn.call_count == 1  # no retry
            assert adapter._sessions == {"other": "kept"}
            assert json.loads((tmp_path / "sessions.json").read_text()) == {"other": "kept"}
            assert await _run(adapter, mode, self._context(attached)) == "done"
        assert ["--conversation" in call.args for call in spawn.call_args_list] == [True, False]
        assert adapter._sessions["ctx"] == "new"
        shown = _shown(caught.value, caplog)
        _expect_private(shown, workdir)
        assert "INVALID_ARGUMENT" not in shown
        assert [r.levelname for r in caplog.records if "file" in r.getMessage()] == ["WARNING"]

    @pytest.mark.parametrize("context_id", ["ctx", None])
    async def test_nothing_stored(self, make_adapter, tmp_path, mode, attached, context_id):
        adapter = make_adapter()
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=self._refused()):
            with pytest.raises(UserFacingError, match=re.escape(BLOCKED)):
                await _run(adapter, mode, self._context(attached), context_id)
        assert adapter._sessions == {} and not (tmp_path / "sessions.json").exists()

    async def test_another_invalid_argument_keeps_it(self, make_adapter, mode, attached):
        adapter = make_adapter()
        adapter._remember_session("ctx", CONV)
        proc = self._refused("INVALID_ARGUMENT (code 400): Request contains an invalid argument.")
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError) as caught:
                await _run(adapter, mode, self._context(attached))
        assert not isinstance(caught.value, UserFacingError)
        assert adapter._sessions == {"ctx": CONV}

    async def test_the_same_words_in_a_reply_or_tool_output_keep_it(
        self, make_adapter, mode, attached
    ):
        adapter = make_adapter()
        adapter._remember_session("ctx", CONV)
        proc = self._spawn(
            [_init(), _tool_step(API_REFUSAL), _delta(API_REFUSAL), _result(API_REFUSAL)]
        )
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            assert await _run(adapter, mode, self._context(attached)) == API_REFUSAL
        assert adapter._sessions == {"ctx": CONV}


def _block(monkeypatch, owner, name, applies, *, fail=False):
    """Hold ``owner.name`` in its worker thread until released, then maybe fail."""
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()
    real = getattr(owner, name)

    def blocking(*args, **kwargs):
        if not applies(*args):
            return real(*args, **kwargs)
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        if fail:
            raise PermissionError(13, "Permission denied", str(args[0]))
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, blocking)
    return entered, release


class TestFileOutput:
    def test_config_and_card(self, workdir):
        config = {"adapter": "antigravity", "working_dir": str(workdir)}
        assert load_adapter(config).get_metadata().output_modes == ["text"]
        adapter = load_adapter(config | {"file_output": True})
        card = build_agent_card(adapter)
        assert list(card.default_output_modes) == ["text", *OUTPUT_TYPES]
        assert card.capabilities.streaming and adapter._rejects_attachments
        for bad in ({"file_output": "true"}, {"file_output": 1}, {"working_dir": ""}):
            with pytest.raises(ValueError, match="file_output"):
                load_adapter(config | {"file_output": True} | bad)

    async def test_input_and_output_survive_resume_without_reusing_the_outbox(
        self, make_adapter, agy, workdir, caplog
    ):
        adapter = make_adapter(file_output=True)
        agy.outputs = {"report.csv": SECRET.encode()}
        agy.after = [_init(), _delta("a"), _delta(" "), _delta("b"), _result("a b")]
        with caplog.at_level("DEBUG"):
            first = await adapter.invoke("ignored", "ctx", context=_file_context())
            agy.outputs = {}
            agy.after = [_init(), _result("fallback")]
            second = await adapter.invoke("--help", "ctx")
        assert first == "a b"
        assert first.files == (
            Part(raw=SECRET.encode(), filename="report.csv", media_type="text/csv"),
        )
        assert second == "fallback" and not second.files
        assert agy.contents == [[SECRET.encode()], []]
        assert agy.prompts[0].index(".a2a-files-") < agy.prompts[0].index(".a2a-out-")
        assert agy.prompts[1].startswith("--print=--help\n\n")
        assert [argv.count("--conversation") for argv in agy.argvs] == [0, 1]
        assert len({p.split(".a2a-out-")[-1] for p in agy.prompts}) == 2
        assert not list(workdir.iterdir())
        _expect_private(caplog.text, workdir)
        assert ".a2a-out-" not in caplog.text

    async def test_pdf_in_and_file_out(self, make_adapter, agy, workdir):
        agy.outputs = {"table.csv": b"a,b"}
        context = _file_context(Part(text="Export the table"), _pdf())
        reply = await make_adapter(file_output=True).invoke("ignored", "ctx", context=context)
        assert reply == "done" and [part.raw for part in reply.files] == [b"a,b"]
        assert agy.contents == [[_pdf().raw]]
        assert not list(workdir.iterdir())

    async def test_stream_keeps_deltas_live_but_sends_files_after_cleanup(
        self, make_adapter, agy, workdir, monkeypatch
    ):
        monkeypatch.setattr("a2a_adapter._file_output.MAX_FILE_BYTES", 2)
        agy.outputs = {"big": b"big", "small": b"ok"}
        agy.before = [_init(), _delta("first")]
        agy.after = [_delta("\n"), _delta("last"), _result()]
        agy.gate.clear()
        stream = make_adapter(file_output=True).stream("export")
        async with asyncio.timeout(5), aclosing(stream):
            assert await anext(stream) == "first"
            assert list(workdir.glob(".a2a-out-*/files/small"))
            agy.gate.set()
            chunks = [chunk async for chunk in stream]
        assert "".join(chunks[:-1]) == "\nlast\n\n[Not sent: `big` (over 10 MiB)]"
        assert chunks[-1].filename == "small" and chunks[-1].raw == b"ok"
        assert agy.log == [("spawn", True), ("wait", True)]
        assert not list(workdir.iterdir())

    @pytest.mark.parametrize("blank", [[], [_delta("\n")]])
    async def test_file_only_and_empty(self, make_adapter, agy, workdir, blank):
        adapter = make_adapter(file_input=False, file_output=True)
        agy.after = [_init(), *blank, _result()]
        agy.outputs = {"out": b"hello"}
        reply = await adapter.invoke("export")
        assert not reply and reply.files[0].raw == b"hello"
        (part,) = [chunk async for chunk in adapter.stream("export")]
        assert part.filename == "out" and part.raw == b"hello"
        agy.outputs = {}
        with pytest.raises(RuntimeError, match="no output"):
            await adapter.invoke("export")
        assert not list(workdir.iterdir())

    async def test_leading_whitespace_and_fallback(self, make_adapter, agy):
        adapter = make_adapter(file_output=True)
        agy.after = [_init(), _delta("  "), _delta("indented"), _result("duplicate")]
        assert await adapter.invoke("export") == "  indented"
        agy.after = [_init(), _delta("\n"), _result("fallback")]
        assert await adapter.invoke("export") == "fallback"

    async def test_output_alone_does_not_accept_inputs(self, make_adapter, agy, workdir):
        adapter = make_adapter(file_input=False, file_output=True)
        with pytest.raises(UserFacingError):
            await adapter.invoke("export", context=_file_context())
        assert not agy.argvs and not list(workdir.iterdir())

    async def test_missing_binary_preserves_startup_error(self, make_adapter, workdir):
        adapter = make_adapter(file_output=True, agy_path="unavailable-agy")
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec", side_effect=FileNotFoundError
        ):
            with pytest.raises(FileNotFoundError, match="Antigravity CLI binary not found"):
                await adapter.invoke("export")
        assert not list(workdir.iterdir())

    async def test_only_skipped_files_and_no_text(self, make_adapter, agy, monkeypatch):
        monkeypatch.setattr("a2a_adapter._file_output.MAX_FILE_BYTES", 2)
        agy.after = [_init(), _delta("\n"), _result()]
        agy.outputs = {"big": b"big"}
        reply = await make_adapter(file_output=True).invoke("export")
        assert reply == "[Not sent: `big` (over 10 MiB)]" and not reply.files

    async def test_outbox_instruction_counts_against_argv_limit(self, make_adapter, agy, workdir):
        adapter = make_adapter(file_output=True)
        text = "界" * ((128 * 1024 - 1 - len("--print=")) // 3)
        with pytest.raises(UserFacingError, match="too long"):
            await adapter.invoke(text)
        assert not agy.argvs and not list(workdir.iterdir())

    @pytest.mark.parametrize("failure", ["ERROR", "WAITING", "exit", "truncated", "silent"])
    async def test_failed_turn_does_not_send_files_or_retry(
        self, make_adapter, agy, workdir, failure, caplog
    ):
        adapter = make_adapter(file_output=True)
        adapter._sessions["ctx"] = CONV
        agy.outputs = {"partial": SECRET.encode()}
        agy.after = [_init(), _delta("working")]
        if failure in ("ERROR", "WAITING"):
            agy.after.append(_result(status=failure, error=SECRET))
        elif failure == "exit":
            agy.after.append(_result())
            agy.code, agy.stderr = 1, SECRET
        elif failure == "silent":
            agy.after, agy.code = [], 1
        seen = []
        with caplog.at_level("DEBUG"), pytest.raises(RuntimeError) as error:
            async for chunk in adapter.stream("export", "ctx"):
                seen.append(chunk)
        assert seen == ([] if failure == "silent" else ["working"])
        assert len(agy.argvs) == 1 and not list(workdir.iterdir())
        shown = _shown(error.value, caplog)
        _expect_private(shown, workdir)
        assert ".a2a-out-" not in shown

    @pytest.mark.parametrize("action", ["cancel", "close", "disconnect", "timeout"])
    async def test_paused_consumer_never_gets_partial_output(
        self, make_adapter, agy, workdir, action
    ):
        adapter = make_adapter(file_output=True, timeout=0.4 if action == "timeout" else 30)
        ctx = _file_context(Part(text="Export"))
        agy.outputs = {"partial": b"unfinished"}
        agy.before = [_init(), _delta("working")]
        agy.gate.clear()
        stream = adapter.stream("Export", "ctx", context=ctx)
        async with asyncio.timeout(5), aclosing(stream):
            assert await anext(stream) == "working"
            if action == "cancel":
                await adapter.cancel(context=ctx)
            elif action == "close":
                await adapter.close()
            elif action == "disconnect":
                await stream.aclose()
            else:
                await asyncio.sleep(0.5)
                with pytest.raises(AgentTimeoutError):
                    await anext(stream)
            assert not list(workdir.iterdir())
        assert agy.log == [("spawn", True), ("kill", True), ("wait", True)]

    async def test_direct_calls_share_lock_not_turn_owner(self, make_adapter, agy, workdir):
        adapter = make_adapter(file_output=True)
        agy.before = [_init(), _delta("working")]
        async with asyncio.timeout(5), aclosing(adapter.stream("first", "same")) as first:
            assert await anext(first) == "working"
            second = asyncio.create_task(adapter.invoke("second", "same"))
            await asyncio.sleep(0)
            await adapter.close()
            with pytest.raises(RuntimeError, match="closed"):
                await second
            assert len(agy.argvs) == 1 and not list(workdir.iterdir())
            assert agy.log[-2:] == [("kill", True), ("wait", True)]


class TestStoppingFileTurns:
    @pytest.mark.parametrize("action", ["cancel", "close"])
    @pytest.mark.parametrize(
        "when",
        [
            "decode",
            "mkdtemp",
            "write",
            "failed-write",
            "spawn",
            "run",
            "linger",
            "removal",
            "failed-removal",
        ],
    )
    async def test_stop_waits_for_the_cleanup(
        self, make_adapter, agy, workdir, monkeypatch, caplog, when, action
    ):
        adapter = make_adapter()
        context = _file_context()
        entered, release = agy.running, threading.Event()
        expected = [("spawn", True), ("kill", True), ("wait", True)]
        if when == "decode":
            entered, release = _block(monkeypatch, antigravity, "read_files", lambda *_: True)
            expected = []
        elif when == "mkdtemp":
            entered, release = _block(monkeypatch, tempfile, "mkdtemp", lambda *_: True)
            expected = []
        elif when in ("write", "failed-write"):
            entered, release = _block(
                monkeypatch,
                os,
                "open",
                lambda path, *_: str(path).endswith("0.txt"),
                fail=when == "failed-write",
            )
            expected = []
        elif when == "spawn":
            entered, late = asyncio.Event(), asyncio.Event()

            async def spawning():
                entered.set()
                await late.wait()

            agy.spawning = spawning
            release = late
        elif when == "run":
            agy.gate.clear()
        elif when == "linger":
            agy.lingers, entered = True, agy.lingering
        else:
            # Not TemporaryDirectory.cleanup: failing before it disarms its own
            # finalizer would let the garbage collector remove the directory.
            entered, release = _block(
                monkeypatch,
                shutil,
                "rmtree",
                lambda path, *_: ".a2a-files-" in str(path),
                fail=when == "failed-removal",
            )
            expected = [("spawn", True), ("wait", True)]

        async with asyncio.timeout(10):
            with caplog.at_level("DEBUG"):
                job = asyncio.create_task(_run(adapter, "stream", context))
                await entered.wait()
                assert when in ("decode", "mkdtemp") or list(workdir.iterdir())
                # Late, so a stop that does not wait returns before it.
                asyncio.get_running_loop().call_later(0.05, release.set)
                if action == "cancel":
                    await adapter.cancel(context=context)
                else:
                    await adapter.close()
                assert when in ("run", "linger") or release.is_set()
                left = list(workdir.iterdir())
                with pytest.raises(
                    CancelledByAdapterError if action == "cancel" else RuntimeError
                ) as caught:
                    await job
        assert agy.log == expected
        assert not adapter._owned_turns and not adapter._active_processes
        if when == "failed-removal":
            assert len(left) == 1
            (warning,) = [r for r in caplog.records if r.levelname == "WARNING"]
            assert "PermissionError" in warning.getMessage()
        else:
            assert left == []
        _expect_private(_shown(caught.value, caplog), workdir)

    @pytest.mark.parametrize("action", ["cancel", "close", "aclose", "timeout"])
    async def test_stop_while_the_consumer_is_paused(self, make_adapter, agy, workdir, action):
        adapter = make_adapter(timeout=0.3 if action == "timeout" else 30)
        context = _file_context()
        agy.before = [_init(), _delta("first"), _delta("second")]
        agy.gate.clear()
        async with (
            asyncio.timeout(10),
            aclosing(adapter.stream("", "ctx", context=context)) as stream,
        ):
            assert await anext(stream) == "first"
            assert len(list(workdir.iterdir())) == 1
            if action == "cancel":
                await adapter.cancel(context=context)
            elif action == "close":
                await adapter.close()
            elif action == "aclose":
                await stream.aclose()
            else:
                while adapter._owned_turns:
                    await asyncio.sleep(0.01)
            assert list(workdir.iterdir()) == []
        assert agy.log == [("spawn", True), ("kill", True), ("wait", True)]

    async def test_timeout_while_a_file_is_checked(self, make_adapter, agy, workdir, monkeypatch):
        entered, release = _block(monkeypatch, antigravity, "read_files", lambda *_: True)
        asyncio.get_running_loop().call_later(0.4, release.set)
        async with asyncio.timeout(10):
            with pytest.raises(AgentTimeoutError, match="timed out after 0.2 seconds"):
                await _run(make_adapter(timeout=0.2), "stream")
        assert entered.is_set() and release.is_set()  # the worker was waited for
        assert agy.argvs == [] and list(workdir.iterdir()) == []

    async def test_messages_keep_their_order_while_an_image_is_decoded(
        self, make_adapter, agy, workdir, monkeypatch
    ):
        adapter = make_adapter(image_input=True)
        decoded = []
        entered, release = _block(
            monkeypatch,
            antigravity,
            "read_files",
            lambda context, *_: decoded.append(context.task_id) or True,
        )

        def send(name, context_id, *parts):
            context = _file_context(Part(text=name), *parts, task_id=name)
            job = asyncio.create_task(_run(adapter, "stream", context, context_id, name))
            return context, job

        async with asyncio.timeout(10):
            _, first = send("image", "same", _image())
            await entered.wait()
            _, second = send("text", "same")
            waiting, third = send("other-image", "third", _image())
            assert await send("other", "second")[1] == "done"  # not held up by the decoder
            assert decoded == ["image"]
            await adapter.cancel(context=waiting)
            with pytest.raises(CancelledByAdapterError):
                await third
            release.set()
            assert await first == await second == "done"
        order = [prompt.splitlines()[0] for prompt in agy.prompts]
        assert order == ["--print=other", "--print=image", "--print=text"]
        assert decoded == ["image"] and list(workdir.iterdir()) == []

    async def test_timeout_during_a_burst_of_output_reaps_agy_before_the_removal(
        self, make_adapter, agy, workdir
    ):
        # Lines already in the pipe are read without returning to the event loop, so
        # the deadline can pass before its timer runs. If the base runtime had a
        # deadline too, it would start the kill, and the timer would then interrupt it.
        agy.burst = 0.3
        agy.gate.clear()
        async with asyncio.timeout(10):
            with pytest.raises(AgentTimeoutError, match="timed out after 0.2 seconds"):
                await _run(make_adapter(timeout=0.2), "stream")
        assert agy.log == [("spawn", True), ("kill", True), ("wait", True)]
        assert list(workdir.iterdir()) == []

    async def test_timeout_after_agy_closed_its_output(self, make_adapter, agy, workdir):
        agy.lingers = True
        async with asyncio.timeout(10):
            with pytest.raises(AgentTimeoutError, match="timed out after 0.2 seconds"):
                await _run(make_adapter(timeout=0.2), "stream")
        assert agy.lingering.is_set()
        assert agy.log == [("spawn", True), ("kill", True), ("wait", True)]
        assert list(workdir.iterdir()) == []

    async def test_cancelling_one_context_leaves_the_other_alone(self, make_adapter, agy, workdir):
        adapter = make_adapter()
        agy.gate.clear()
        contexts = [
            _file_context(Part(text=name), _file(name.encode()), task_id=name) for name in "ab"
        ]
        async with asyncio.timeout(10):
            jobs = [
                asyncio.create_task(_run(adapter, "stream", context, context.task_id))
                for context in contexts
            ]
            while len(agy.argvs) < 2:
                await asyncio.sleep(0.01)
            kept = [prompt for prompt in agy.prompts if prompt.startswith("--print=b")]
            assert len(list(workdir.iterdir())) == 2
            await adapter.cancel(context=contexts[0])
            with pytest.raises(CancelledByAdapterError):
                await jobs[0]
            (folder,) = workdir.iterdir()
            assert folder.name == FOLDER.search(kept[0]).group()
            assert (folder / "0.txt").read_bytes() == b"b"
            agy.gate.set()
            assert await jobs[1] == "done"
        assert list(workdir.iterdir()) == []

    async def test_queued_turn_writes_nothing_until_the_first_is_done(
        self, make_adapter, agy, workdir
    ):
        adapter = make_adapter()
        agy.gate.clear()
        async with asyncio.timeout(10):
            first = asyncio.create_task(_run(adapter, "stream", _file_context(task_id="one")))
            await agy.running.wait()
            before = list(workdir.iterdir())
            second = asyncio.create_task(_run(adapter, "stream", _file_context(task_id="two")))
            while len(adapter._owned_turns) < 2:
                await asyncio.sleep(0)
            await asyncio.sleep(0.05)
            assert len(before) == 1 and list(workdir.iterdir()) == before
            assert len(agy.argvs) == 1
            agy.gate.set()
            assert await first == await second == "done"
        assert agy.log == [("spawn", True), ("wait", True)] * 2
        assert list(workdir.iterdir()) == []
