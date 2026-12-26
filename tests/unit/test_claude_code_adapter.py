"""Tests for the v0.2 ClaudeCodeAdapter.

Covers: _build_command, _parse_invoke_output, invoke (subprocess mock), stream
(subprocess mock), per-context serial execution (D1), cancel running task
(D2 _killed_tasks), cancel queued task (D2 _cancelled_tasks), stale session
retry, session persistence (D4), loader integration, and flat import.
"""

import asyncio
import json
import os
import sys

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from a2a_adapter.integrations.claude_code import ClaudeCodeAdapter
from a2a_adapter.base_adapter import default_state_dir
from a2a_adapter.exceptions import CancelledByAdapterError
from a2a_adapter.loader import load_adapter
from a2a_adapter.server import build_agent_card, to_a2a

# ──── Helpers ────


def _make_context(task_id: str = "task-1"):
    """Create a mock RequestContext with a task_id attribute."""
    ctx = MagicMock()
    ctx.task_id = task_id
    return ctx


def _json_line(obj: dict) -> bytes:
    """Encode a dict as a JSON line (bytes, newline-terminated)."""
    return (json.dumps(obj) + "\n").encode()


def _assistant_event(text: str) -> dict:
    return {
        "type": "assistant",
        "message": {
            "content": [{"type": "text", "text": text}],
        },
    }


def _subagent_event(text: str) -> dict:
    """Text of a background subagent, as claude 2.1.358 prints it."""
    return {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
        },
        "parent_tool_use_id": "toolu_1",
        "agent_id": "a1",
        "session_id": "sess-abc",
        "subagent_type": "general-purpose",
        "task_description": "Compute 8*8",
    }


def _result_event(result_text: str, session_id: str = "sess-abc") -> dict:
    return {
        "type": "result",
        "result": result_text,
        "session_id": session_id,
    }


def _tool_use_event() -> dict:
    return {
        "type": "assistant",
        "message": {
            "content": [
                {
                    "type": "tool_use",
                    "name": "Bash",
                    "input": {"command": "rm x"},
                }
            ]
        },
    }


def _tool_result_event() -> dict:
    return {
        "type": "user",
        "message": {
            "content": [{"type": "tool_result", "content": "removed x"}],
        },
    }


def _tool_progress_event() -> dict:
    return {
        "type": "tool_progress",
        "tool_use_id": "toolu_1-heartbeat-0",
        "tool_name": "Bash",
        "parent_tool_use_id": "toolu_1",
        "elapsed_time_seconds": 30,
        "heartbeat": True,
        "session_id": "sess-abc",
    }


def _tool_use_summary_event() -> dict:
    return {
        "type": "tool_use_summary",
        "summary": "ran Bash",
        "preceding_tool_use_ids": ["toolu_1"],
        "session_id": "sess-abc",
    }


def _system_init_event() -> dict:
    return {
        "type": "system",
        "subtype": "init",
        "session_id": "sess-abc",
    }


def _error_event(message: str = "something broke") -> dict:
    return {
        "type": "error",
        "error": {"message": message},
    }


class AsyncLineIterator:
    """Simulates proc.stdout as an async readline()-capable stream."""

    def __init__(self, lines: list[bytes]):
        self._lines = list(lines)
        self._index = 0

    async def readline(self) -> bytes:
        if self._index < len(self._lines):
            line = self._lines[self._index]
            self._index += 1
            return line
        return b""  # EOF


def _stdin_stub() -> MagicMock:
    """Simulates proc.stdin (asyncio StreamWriter): write()/close() are sync, drain() is async."""
    stdin = MagicMock()
    stdin.drain = AsyncMock()
    return stdin


class AsyncChunkReader:
    """Simulates proc.stderr as a read()-capable stream that returns data once then EOF.

    The base adapter's _drain_stderr() calls proc.stderr.read(8192) in a loop
    until empty bytes are returned. A plain AsyncMock(return_value=b"data")
    would return data forever, causing an infinite loop. This class returns
    the data once, then b"" on subsequent calls.
    """

    def __init__(self, data: bytes = b""):
        self._data = data
        self._read = False

    async def read(self, n: int = -1) -> bytes:
        if not self._read:
            self._read = True
            return self._data
        return b""


# ──── Fixtures ────


@pytest.fixture
def adapter(tmp_path):
    """Create a ClaudeCodeAdapter with a tmp_path working directory."""
    return ClaudeCodeAdapter(
        working_dir=str(tmp_path),
        session_store_path=str(tmp_path / "sessions.json"),
    )


@pytest.fixture
def mock_proc():
    """Create a mock subprocess with sane defaults."""
    proc = AsyncMock()
    proc.returncode = 0
    proc.pid = 12345
    proc.kill = MagicMock()
    proc.wait = AsyncMock()
    return proc


# ──── Test: _build_command ────


class TestBuildCommand:
    def test_base_command_without_session(self, adapter):
        cmd = adapter._build_command("hello world", "_default")
        assert cmd.args[0] == "claude"
        assert "-p" in cmd.args
        # The prompt is sent on stdin, never as an argv element
        assert "hello world" not in cmd.args
        assert cmd.stdin == "hello world"
        assert "--output-format" in cmd.args
        idx_of = cmd.args.index("--output-format")
        assert cmd.args[idx_of + 1] == "stream-json"
        assert "--verbose" in cmd.args
        assert "--dangerously-skip-permissions" not in cmd.args
        assert "--disallowedTools" in cmd.args
        idx_dt = cmd.args.index("--disallowedTools")
        assert cmd.args[idx_dt + 1] == "AskUserQuestion"
        # No --resume when no session
        assert "--resume" not in cmd.args
        assert cmd.used_resume is False

    def test_command_with_session(self, adapter):
        adapter._sessions["ctx-1"] = "sess-xyz"
        cmd = adapter._build_command("test", "ctx-1")
        assert "--resume" in cmd.args
        idx = cmd.args.index("--resume")
        assert cmd.args[idx + 1] == "sess-xyz"
        assert cmd.used_resume is True

    def test_custom_claude_path(self, tmp_path):
        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            claude_path="/usr/local/bin/claude",
            session_store_path=str(tmp_path / "s.json"),
        )
        cmd = a._build_command("msg", "_default")
        assert cmd.args[0] == "/usr/local/bin/claude"

    def test_skip_permissions_flag_omitted_by_default(self, adapter):
        cmd = adapter._build_command("hello", "_default")
        assert "--dangerously-skip-permissions" not in cmd.args
        assert "--disallowedTools" in cmd.args

    def test_skip_permissions_flag_when_enabled(self, tmp_path):
        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            skip_permissions=True,
            session_store_path=str(tmp_path / "s.json"),
        )
        cmd = a._build_command("hello", "_default")
        assert "--dangerously-skip-permissions" in cmd.args

    def test_skip_permissions_via_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("A2A_CLAUDE_SKIP_PERMISSIONS", "1")
        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            session_store_path=str(tmp_path / "s.json"),
        )
        assert a.skip_permissions is True
        cmd = a._build_command("hello", "_default")
        assert "--dangerously-skip-permissions" in cmd.args

    def test_skip_permissions_env_var_true(self, tmp_path, monkeypatch):
        monkeypatch.setenv("A2A_CLAUDE_SKIP_PERMISSIONS", "True")
        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            session_store_path=str(tmp_path / "s.json"),
        )
        assert a.skip_permissions is True

    def test_skip_permissions_env_var_false_like(self, tmp_path, monkeypatch):
        for val in ("0", "false", "False", "no", ""):
            monkeypatch.setenv("A2A_CLAUDE_SKIP_PERMISSIONS", val)
            a = ClaudeCodeAdapter(
                working_dir=str(tmp_path),
                session_store_path=str(tmp_path / "s.json"),
            )
            assert a.skip_permissions is False, f"Expected False for env var={val!r}"

    def test_skip_permissions_env_var_unset(self, tmp_path, monkeypatch):
        monkeypatch.delenv("A2A_CLAUDE_SKIP_PERMISSIONS", raising=False)
        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            session_store_path=str(tmp_path / "s.json"),
        )
        assert a.skip_permissions is False

    def test_skip_permissions_explicit_overrides_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("A2A_CLAUDE_SKIP_PERMISSIONS", "1")
        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            skip_permissions=False,
            session_store_path=str(tmp_path / "s.json"),
        )
        assert a.skip_permissions is False
        cmd = a._build_command("hello", "_default")
        assert "--dangerously-skip-permissions" not in cmd.args

    def test_skip_permissions_logs_warning(self, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            ClaudeCodeAdapter(
                working_dir=str(tmp_path),
                skip_permissions=True,
                session_store_path=str(tmp_path / "s.json"),
            )
        assert "ENABLED" in caplog.text

    def test_env_vars_param_does_not_enable_skip_permissions(self, tmp_path, monkeypatch):
        """env_vars is for the subprocess environment, not adapter config."""
        monkeypatch.delenv("A2A_CLAUDE_SKIP_PERMISSIONS", raising=False)
        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            env_vars={"A2A_CLAUDE_SKIP_PERMISSIONS": "1"},
            session_store_path=str(tmp_path / "s.json"),
        )
        assert a.skip_permissions is False
        cmd = a._build_command("hello", "_default")
        assert "--dangerously-skip-permissions" not in cmd.args


# ──── Test: _parse_invoke_output ────


class TestPromptViaStdin:
    """The prompt goes to stdin so it is not bound by the per-argument limit."""

    @pytest.mark.asyncio
    async def test_invoke_writes_prompt_to_stdin(self, adapter, mock_proc):
        stdout = "\n".join(json.dumps(e) for e in [_assistant_event("ok"), _result_event("ok")])
        mock_proc.communicate = AsyncMock(return_value=(stdout.encode(), b""))

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ) as spawn:
            await adapter.invoke("héllo 프롬프트", context=_make_context("task-in"))

        assert spawn.call_args.kwargs["stdin"] == asyncio.subprocess.PIPE
        assert "héllo 프롬프트" not in spawn.call_args.args
        mock_proc.communicate.assert_awaited_once_with(input="héllo 프롬프트".encode())

    @pytest.mark.asyncio
    async def test_stream_writes_prompt_to_stdin_and_closes_it(self, adapter):
        mock_proc = AsyncMock()
        mock_proc.returncode = 0
        mock_proc.pid = 7
        mock_proc.stdout = AsyncLineIterator(
            [_json_line(_assistant_event("ok")), _json_line(_result_event("ok"))]
        )
        mock_proc.stderr = AsyncChunkReader(b"")
        mock_proc.stdin = _stdin_stub()
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock()

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ) as spawn:
            chunks = [
                c async for c in adapter.stream("stream 프롬프트", context=_make_context("t"))
            ]

        assert chunks == ["ok"]
        assert spawn.call_args.kwargs["stdin"] == asyncio.subprocess.PIPE
        mock_proc.stdin.write.assert_called_once_with("stream 프롬프트".encode())
        mock_proc.stdin.close.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.skipif(os.name != "posix", reason="uses a POSIX shebang script")
    @pytest.mark.parametrize("method", ["invoke", "stream"])
    async def test_prompt_larger_than_argv_limit(self, tmp_path, method):
        """A 300 KB prompt reaches a real subprocess intact (argv would fail at 128 KiB)."""
        fake_claude = tmp_path / "claude"
        fake_claude.write_text(
            f"#!{sys.executable}\n"
            "import json, sys\n"
            "data = sys.stdin.buffer.read()\n"
            "text = f'{len(data)} {sys.argv.count(\"-p\")}'\n"
            "print(json.dumps({'type': 'assistant', 'message': {'content': "
            "[{'type': 'text', 'text': text}]}}))\n"
            "print(json.dumps({'type': 'result', 'result': text, 'session_id': 's'}))\n"
        )
        fake_claude.chmod(0o755)
        adapter = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            claude_path=str(fake_claude),
            session_store_path=str(tmp_path / "s.json"),
        )
        prompt = "가" * 100_000  # 300,000 bytes in UTF-8

        if method == "invoke":
            out = await adapter.invoke(prompt, context=_make_context("big"))
        else:
            out = "".join([c async for c in adapter.stream(prompt, context=_make_context("big"))])

        assert out == f"{len(prompt.encode('utf-8'))} 1"


class TestParseInvokeOutput:
    @pytest.mark.parametrize("char", ["\u2028", "\u2029", "\x85"])
    @pytest.mark.parametrize("end", ["\n", "\r\n"])
    def test_unicode_line_breaks_do_not_cut_a_record(self, adapter, char, end):
        def stdout(*events):
            return "".join(json.dumps(event, ensure_ascii=False) + end for event in events)

        answer = f"total is 42{char}done"
        result = adapter._parse_invoke_output(
            stdout(_assistant_event("I will run it."), _assistant_event(answer)), "ctx-1"
        )
        assert result.text == f"I will run it.\n\n{answer}"

        failed = {"type": "result", "is_error": True, "result": answer}
        assert adapter._extract_error(stdout(failed)) == answer

        missing = f"No conversation found with session ID: old{char}"
        assert adapter._is_stale_session_error(stdout(_error_event(missing)), "")

    def test_assistant_events(self, adapter):
        stdout = "\n".join(
            [
                json.dumps(_assistant_event("Let me check the file.")),
                json.dumps(_assistant_event("Now fixing it.")),
            ]
        )
        result = adapter._parse_invoke_output(stdout, "ctx-1")
        # Separate assistant messages are separate paragraphs.
        assert result.text == "Let me check the file.\n\nNow fixing it."

    def test_text_blocks_of_one_message_are_joined_as_is(self, adapter):
        event = {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Hello "},
                    {"type": "tool_use", "name": "Read", "input": {}},
                    {"type": "text", "text": "world"},
                ]
            },
        }
        result = adapter._parse_invoke_output(json.dumps(event), "ctx-1")
        assert result.text == "Hello world"

    def test_result_event_is_metadata_only(self, adapter):
        """Result event is metadata (session_id); assistant text is the response."""
        stdout = "\n".join(
            [
                json.dumps(_assistant_event("visible response")),
                json.dumps(_result_event("result metadata", "sess-new")),
            ]
        )
        result = adapter._parse_invoke_output(stdout, "ctx-1")
        # Assistant text is the user-visible response, not result.result
        assert result.text == "visible response"
        # Session ID is returned in ParseResult (template method persists it)
        assert result.session_id == "sess-new"

    def test_result_event_returns_session_id(self, adapter):
        """Result event extracts session_id in the ParseResult."""
        stdout = "\n".join(
            [
                json.dumps(_assistant_event("the answer")),
                json.dumps(_result_event("metadata", "sess-42")),
            ]
        )
        result = adapter._parse_invoke_output(stdout, "ctx-2")
        assert result.session_id == "sess-42"

    def test_error_event_raises(self, adapter):
        stdout = json.dumps(_error_event("bad thing"))
        with pytest.raises(RuntimeError, match="Claude Code error: bad thing"):
            adapter._parse_invoke_output(stdout, "ctx-1")

    def test_error_event_string_payload(self, adapter):
        """Error event with a string error field (not dict)."""
        stdout = json.dumps({"type": "error", "error": "string error"})
        with pytest.raises(RuntimeError, match="string error"):
            adapter._parse_invoke_output(stdout, "ctx-1")

    def test_empty_output_raises(self, adapter):
        with pytest.raises(RuntimeError, match="no output"):
            adapter._parse_invoke_output("", "ctx-1")

    def test_only_non_json_lines(self, adapter):
        stdout = "not json\nalso not json\n"
        with pytest.raises(RuntimeError, match="no output"):
            adapter._parse_invoke_output(stdout, "ctx-1")

    def test_mixed_events_assistant_text_used(self, adapter):
        """When both assistant and result events present, assistant text is the response."""
        stdout = "\n".join(
            [
                json.dumps(_assistant_event("chunk A")),
                json.dumps(_assistant_event("chunk B")),
                json.dumps(_result_event("result metadata", "sess-99")),
            ]
        )
        result = adapter._parse_invoke_output(stdout, "ctx-1")
        assert result.text == "chunk A\n\nchunk B"
        assert result.session_id == "sess-99"

    def test_result_only_no_assistant_raises(self, adapter):
        """Result event with no assistant events raises (no visible response)."""
        stdout = json.dumps({"type": "result", "result": "metadata", "session_id": "s1"})
        with pytest.raises(RuntimeError, match="no output"):
            adapter._parse_invoke_output(stdout, "ctx-1")


# ──── Test: failed result events ────


class TestResultErrors:
    """A result event with is_error must fail both paths, message or not."""

    @staticmethod
    def _events(error_result: dict) -> list[dict]:
        return [_assistant_event("Working on it"), error_result]

    @pytest.mark.parametrize(
        "error_result",
        [
            {"type": "result", "is_error": True, "result": "Max turns reached"},
            {"type": "result", "is_error": True, "result": ""},
            {"type": "result", "is_error": True},
        ],
        ids=["message", "empty-message", "no-message"],
    )
    def test_invoke_parse_raises_after_assistant_text(self, adapter, error_result):
        stdout = "\n".join(json.dumps(e) for e in self._events(error_result))
        with pytest.raises(RuntimeError, match="Claude Code error"):
            adapter._parse_invoke_output(stdout, "ctx-1")

    @pytest.mark.parametrize(
        "error_result",
        [
            {"type": "result", "is_error": True, "result": "Max turns reached"},
            {"type": "result", "is_error": True, "result": ""},
            {"type": "result", "is_error": True},
        ],
        ids=["message", "empty-message", "no-message"],
    )
    @pytest.mark.asyncio
    async def test_stream_raises_after_assistant_text(self, adapter, error_result):
        mock_proc = AsyncMock()
        mock_proc.returncode = 0
        mock_proc.pid = 321
        mock_proc.stdout = AsyncLineIterator([_json_line(e) for e in self._events(error_result)])
        mock_proc.stderr = AsyncChunkReader(b"")
        mock_proc.stdin = _stdin_stub()
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock()

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError, match="Claude Code error"):
                async for _ in adapter.stream(
                    "fail",
                    context_id="ctx-r",
                    context=_make_context("task-r"),
                ):
                    pass

    @pytest.mark.asyncio
    async def test_invoke_fails_on_zero_exit_error_result(self, adapter, mock_proc):
        stdout = "\n".join(
            json.dumps(e) for e in self._events({"type": "result", "is_error": True, "result": ""})
        )
        mock_proc.communicate = AsyncMock(return_value=(stdout.encode(), b""))
        mock_proc.returncode = 0

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError, match="Claude Code error"):
                await adapter.invoke(
                    "fail",
                    context_id="ctx-z",
                    context=_make_context("task-z"),
                )

    def test_successful_result_is_a_control(self, adapter):
        stdout = "\n".join(
            json.dumps(e)
            for e in [
                _assistant_event("Working on it"),
                {"type": "result", "is_error": False, "result": "done", "session_id": "s1"},
            ]
        )
        result = adapter._parse_invoke_output(stdout, "ctx-1")
        assert result.text == "Working on it"
        assert result.session_id == "s1"
        event = adapter._handle_stream_line(
            json.dumps({"type": "result", "is_error": False, "session_id": "s1"})
        )
        assert event.error is None
        assert event.session_id == "s1"

    def test_extract_error_uses_fallback_without_message(self, adapter):
        line = json.dumps({"type": "result", "is_error": True})
        assert adapter._extract_error(line)


# ──── Test: invoke/stream response consistency ────


class TestInvokeStreamConsistency:
    """Verify invoke() and stream() produce the same visible response
    for the same Claude Code output (assistant text only, not result.result)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "events,assistant_text",
        [
            ([_assistant_event("The answer is 42.")], "The answer is 42."),
            (
                [_assistant_event("Let me check the file."), _assistant_event("Now fixing it.")],
                "Let me check the file.\n\nNow fixing it.",
            ),
            ([_subagent_event("64"), _assistant_event("Done.")], "Done."),
            (
                [_assistant_event("Started."), _subagent_event("64"), _assistant_event("Done.")],
                "Started.\n\nDone.",
            ),
            ([_assistant_event('{"started": true}'), _subagent_event("64")], '{"started": true}'),
            # Claude's own records carry the field too, as null.
            ([{**_assistant_event("Done."), "parent_tool_use_id": None}], "Done."),
        ],
        ids=[
            "one_message",
            "two_messages",
            "subagent_before",
            "subagent_between",
            "subagent_after",
            "null_parent",
        ],
    )
    async def test_same_output_gives_same_response(self, adapter, events, assistant_text):
        """Given identical Claude output, invoke and stream produce the same text."""
        events = [*events, _result_event("result metadata ignored", "sess-cons")]

        # invoke path
        stdout = "\n".join(json.dumps(e) for e in events)
        mock_proc_invoke = AsyncMock()
        mock_proc_invoke.communicate = AsyncMock(return_value=(stdout.encode(), b""))
        mock_proc_invoke.returncode = 0
        mock_proc_invoke.pid = 1

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc_invoke,
        ):
            invoke_result = await adapter.invoke(
                "test",
                context_id="ctx-inv",
                context=_make_context("task-inv"),
            )

        # stream path (fresh adapter to avoid session interference)
        adapter2 = adapter.__class__(
            working_dir=adapter.working_dir,
            session_store_path=adapter._session_store_path,
        )
        lines = [_json_line(e) for e in events]
        mock_proc_stream = AsyncMock()
        mock_proc_stream.returncode = 0
        mock_proc_stream.pid = 2
        mock_proc_stream.stdout = AsyncLineIterator(lines)
        mock_proc_stream.stderr = AsyncChunkReader(b"")
        mock_proc_stream.stdin = _stdin_stub()
        mock_proc_stream.kill = MagicMock()
        mock_proc_stream.wait = AsyncMock()

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc_stream,
        ):
            stream_chunks = []
            async for chunk in adapter2.stream(
                "test",
                context_id="ctx-str",
                context=_make_context("task-str"),
            ):
                stream_chunks.append(chunk)

        stream_result = "".join(stream_chunks)

        # Both paths should produce the same visible text
        assert invoke_result == stream_result == assistant_text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_only_a_subagent_spoke_is_no_output(self, adapter, path):
        """A subagent's text is not Claude's answer: the run fails like any silent one."""
        lines = [_json_line(_subagent_event("64")), _json_line(_result_event(""))]
        proc = AsyncMock()
        proc.communicate = AsyncMock(return_value=(b"".join(lines), b""))
        proc.returncode = 0
        proc.pid = 1
        proc.stdout = AsyncLineIterator(lines)
        proc.stderr = AsyncChunkReader(b"")
        proc.stdin = _stdin_stub()
        proc.kill = MagicMock()

        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError, match="returned no output"):
                if path == "invoke":
                    await adapter.invoke("hi", context_id="c", context=_make_context("t"))
                else:
                    async for _ in adapter.stream("hi", context_id="c", context=_make_context("t")):
                        pass


# ──── Test: invoke() with mock subprocess ────


class TestInvoke:
    @pytest.mark.asyncio
    async def test_invoke_success(self, adapter, mock_proc):
        stdout = "\n".join(
            [
                json.dumps(_assistant_event("Hello World")),
                json.dumps(_result_event("metadata", "sess-1")),
            ]
        )
        mock_proc.communicate = AsyncMock(return_value=(stdout.encode(), b""))
        mock_proc.returncode = 0

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            result = await adapter.invoke(
                "say hello",
                context_id="ctx-1",
                context=_make_context("task-1"),
            )

        # Assistant text is the response, not result.result
        assert result == "Hello World"
        assert adapter._sessions["ctx-1"] == "sess-1"

    @pytest.mark.asyncio
    async def test_invoke_error_exit_reports_result_error_over_stderr(self, adapter, mock_proc):
        result = {"type": "result", "is_error": True, "result": "Model not available"}
        mock_proc.communicate = AsyncMock(
            return_value=(_json_line(result), b"[mcp-sdk] unrelated warning")
        )
        mock_proc.returncode = 1

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError) as exc_info:
                await adapter.invoke(
                    "fail",
                    context_id="ctx-1",
                    context=_make_context("task-1"),
                )

        assert str(exc_info.value) == "Command failed with exit code 1: Model not available"

    def test_stream_line_reports_error_result(self, adapter):
        line = json.dumps({"type": "result", "is_error": True, "result": "Model not available"})
        event = adapter._handle_stream_line(line)
        assert event.error == "Claude Code error: Model not available"

    @pytest.mark.asyncio
    async def test_invoke_error_exit(self, adapter, mock_proc):
        mock_proc.communicate = AsyncMock(return_value=(b"", b"fatal error"))
        mock_proc.returncode = 1

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError, match="exit code 1"):
                await adapter.invoke(
                    "fail",
                    context_id="ctx-1",
                    context=_make_context("task-1"),
                )

    @pytest.mark.asyncio
    async def test_invoke_binary_not_found(self, adapter):
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=FileNotFoundError("not found"),
        ):
            with pytest.raises(FileNotFoundError, match="Claude Code binary not found"):
                await adapter.invoke(
                    "test",
                    context_id="ctx-1",
                    context=_make_context("task-1"),
                )

    @pytest.mark.asyncio
    async def test_invoke_bad_working_dir(self, tmp_path):
        """FileNotFoundError from nonexistent cwd is reported as bad working_dir."""
        bad_dir = str(tmp_path / "nonexistent")
        a = ClaudeCodeAdapter(
            working_dir=bad_dir,
            session_store_path=str(tmp_path / "s.json"),
        )
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=FileNotFoundError("no such file"),
        ):
            with pytest.raises(FileNotFoundError, match="Working directory does not exist"):
                await a.invoke(
                    "test",
                    context_id="ctx-1",
                    context=_make_context("task-1"),
                )


# ──── Test: stream() with mock subprocess ────


class TestStream:
    @pytest.mark.asyncio
    async def test_stream_success(self, adapter):
        lines = [
            _json_line(_assistant_event("chunk1")),
            _json_line(_assistant_event("chunk2")),
            _json_line(_result_event("metadata", "sess-stream")),
        ]
        mock_proc = AsyncMock()
        mock_proc.returncode = 0
        mock_proc.pid = 999
        mock_proc.stdout = AsyncLineIterator(lines)
        mock_proc.stderr = AsyncChunkReader(b"")
        mock_proc.stdin = _stdin_stub()
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock()

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            chunks = []
            async for chunk in adapter.stream(
                "stream me",
                context_id="ctx-s",
                context=_make_context("task-s"),
            ):
                chunks.append(chunk)

        # Only assistant text is yielded; result.result is metadata-only.
        # The second message starts a new paragraph.
        assert chunks == ["chunk1", "\n\nchunk2"]
        assert chunks[1].messages == ("", "chunk2")
        assert adapter._sessions["ctx-s"] == "sess-stream"

    @pytest.mark.asyncio
    async def test_stream_error_exit_raises(self, adapter):
        """Non-zero exit after stdout exhausts must raise RuntimeError."""
        lines = [
            _json_line(_assistant_event("partial")),
        ]
        mock_proc = AsyncMock()
        mock_proc.returncode = 1
        mock_proc.pid = 888
        mock_proc.stdout = AsyncLineIterator(lines)
        mock_proc.stderr = AsyncChunkReader(b"stream error")
        mock_proc.stdin = _stdin_stub()
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock()

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError, match="exit code 1"):
                chunks = []
                async for chunk in adapter.stream(
                    "fail stream",
                    context_id="ctx-f",
                    context=_make_context("task-f"),
                ):
                    chunks.append(chunk)

    @pytest.mark.asyncio
    async def test_stream_error_event_raises(self, adapter):
        """Error event in stream must raise RuntimeError immediately."""
        lines = [
            _json_line(_assistant_event("before error")),
            _json_line(_error_event("stream boom")),
        ]
        mock_proc = AsyncMock()
        mock_proc.returncode = 0
        mock_proc.pid = 777
        mock_proc.stdout = AsyncLineIterator(lines)
        mock_proc.stderr = AsyncChunkReader(b"")
        mock_proc.stdin = _stdin_stub()
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock()

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError, match="stream boom"):
                async for _ in adapter.stream(
                    "error stream",
                    context_id="ctx-e",
                    context=_make_context("task-e"),
                ):
                    pass

    @pytest.mark.asyncio
    async def test_stream_binary_not_found(self, adapter):
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=FileNotFoundError("not found"),
        ):
            with pytest.raises(FileNotFoundError, match="Claude Code binary not found"):
                async for _ in adapter.stream(
                    "test",
                    context_id="ctx-1",
                    context=_make_context("task-1"),
                ):
                    pass

    @pytest.mark.asyncio
    async def test_stream_bad_working_dir(self, tmp_path):
        """FileNotFoundError from nonexistent cwd is reported as bad working_dir."""
        bad_dir = str(tmp_path / "nonexistent")
        a = ClaudeCodeAdapter(
            working_dir=bad_dir,
            session_store_path=str(tmp_path / "s.json"),
        )
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=FileNotFoundError("no such file"),
        ):
            with pytest.raises(FileNotFoundError, match="Working directory does not exist"):
                async for _ in a.stream(
                    "test",
                    context_id="ctx-1",
                    context=_make_context("task-1"),
                ):
                    pass

    @pytest.mark.asyncio
    async def test_stream_no_assistant_text_raises(self, adapter):
        """stream() with result event but no assistant text raises, matching invoke()."""
        lines = [
            _json_line(_result_event("metadata only", "sess-meta")),
        ]
        mock_proc = AsyncMock()
        mock_proc.returncode = 0
        mock_proc.pid = 666
        mock_proc.stdout = AsyncLineIterator(lines)
        mock_proc.stderr = AsyncChunkReader(b"")
        mock_proc.stdin = _stdin_stub()
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock()

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError, match="no output"):
                async for _ in adapter.stream(
                    "test",
                    context_id="ctx-no-text",
                    context=_make_context("task-no-text"),
                ):
                    pass

        # Session should still be saved from result event
        assert adapter._sessions["ctx-no-text"] == "sess-meta"

    @pytest.mark.asyncio
    async def test_stream_empty_output_raises(self, adapter):
        """stream() with completely empty output raises, matching invoke()."""
        mock_proc = AsyncMock()
        mock_proc.returncode = 0
        mock_proc.pid = 555
        mock_proc.stdout = AsyncLineIterator([])
        mock_proc.stderr = AsyncChunkReader(b"")
        mock_proc.stdin = _stdin_stub()
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock()

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError, match="no output"):
                async for _ in adapter.stream(
                    "test",
                    context_id="ctx-empty",
                    context=_make_context("task-empty"),
                ):
                    pass


# ──── Test: Per-context serial (D1) ────


class TestPerContextSerial:
    @pytest.mark.asyncio
    async def test_same_context_serial(self, adapter):
        """Two invoke() calls with the SAME context_id execute serially."""
        execution_order = []
        event_first_started = asyncio.Event()
        event_release_first = asyncio.Event()

        async def slow_communicate(input=None):
            execution_order.append("first_start")
            event_first_started.set()
            await event_release_first.wait()
            execution_order.append("first_end")
            stdout = "\n".join(
                [
                    json.dumps(_assistant_event("r1")),
                    json.dumps(_result_event("meta", "s1")),
                ]
            )
            return (stdout.encode(), b"")

        async def fast_communicate(input=None):
            execution_order.append("second_start")
            stdout = "\n".join(
                [
                    json.dumps(_assistant_event("r2")),
                    json.dumps(_result_event("meta", "s2")),
                ]
            )
            return (stdout.encode(), b"")

        mock_proc_1 = AsyncMock()
        mock_proc_1.returncode = 0
        mock_proc_1.pid = 1
        mock_proc_1.communicate = slow_communicate

        mock_proc_2 = AsyncMock()
        mock_proc_2.returncode = 0
        mock_proc_2.pid = 2
        mock_proc_2.communicate = fast_communicate

        call_count = 0

        async def mock_create_subprocess(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return mock_proc_1
            return mock_proc_2

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=mock_create_subprocess,
        ):
            task1 = asyncio.create_task(
                adapter.invoke(
                    "first",
                    context_id="shared-ctx",
                    context=_make_context("task-A"),
                )
            )
            # Wait until first has started (holds the lock)
            await event_first_started.wait()

            task2 = asyncio.create_task(
                adapter.invoke(
                    "second",
                    context_id="shared-ctx",
                    context=_make_context("task-B"),
                )
            )

            # Give task2 a chance to attempt lock acquisition
            await asyncio.sleep(0.05)

            # Second should NOT have started yet (lock held by first)
            assert "second_start" not in execution_order

            # Release the first task
            event_release_first.set()

            r1 = await task1
            r2 = await task2

        assert r1 == "r1"
        assert r2 == "r2"
        # Verify serial execution: first_start, first_end, then second_start
        assert execution_order.index("first_end") < execution_order.index("second_start")

    @pytest.mark.asyncio
    async def test_different_contexts_parallel(self, adapter):
        """Two invoke() calls with DIFFERENT context_ids run in parallel."""
        both_started = asyncio.Event()
        started_count = 0
        release = asyncio.Event()

        async def tracked_communicate(input=None):
            nonlocal started_count
            started_count += 1
            if started_count >= 2:
                both_started.set()
            await release.wait()
            stdout = "\n".join(
                [
                    json.dumps(_assistant_event("ok")),
                    json.dumps(_result_event("meta", "s")),
                ]
            )
            return (stdout.encode(), b"")

        mock_proc = AsyncMock()
        mock_proc.returncode = 0
        mock_proc.pid = 100
        mock_proc.communicate = tracked_communicate

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            task1 = asyncio.create_task(
                adapter.invoke(
                    "a",
                    context_id="ctx-A",
                    context=_make_context("task-A"),
                )
            )
            task2 = asyncio.create_task(
                adapter.invoke(
                    "b",
                    context_id="ctx-B",
                    context=_make_context("task-B"),
                )
            )

            # Both should start concurrently
            await asyncio.wait_for(both_started.wait(), timeout=2.0)
            assert started_count == 2

            release.set()
            await task1
            await task2


# ──── Test: Cancel running task (D2 - _killed_tasks) ────


class TestCancelRunning:
    @pytest.mark.asyncio
    async def test_cancel_kills_running_process(self, adapter):
        """Start a long-running invoke(), call cancel(), verify the process is killed."""
        started = asyncio.Event()

        async def blocking_communicate(input=None):
            started.set()
            await asyncio.sleep(60)  # Will be killed
            return (b"", b"")

        mock_proc = MagicMock()
        mock_proc.returncode = None  # Still running initially
        mock_proc.pid = 42
        mock_proc.communicate = blocking_communicate
        mock_proc.kill = MagicMock()

        def set_killed():
            mock_proc.returncode = -9  # SIGKILL

        mock_proc.kill.side_effect = set_killed

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            ctx = _make_context("task-kill")
            invoke_task = asyncio.create_task(
                adapter.invoke(
                    "long running",
                    context_id="ctx-k",
                    context=ctx,
                )
            )

            await started.wait()

            # Cancel the running task
            await adapter.cancel(context_id="ctx-k", context=ctx)

            assert "task-kill" in adapter._killed_tasks
            mock_proc.kill.assert_called_once()

            # The mock communicate ignores the kill, so stop the turn here;
            # test_cancel_running_via_killed_tasks covers the error it raises.
            invoke_task.cancel()
            await asyncio.gather(invoke_task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_cancel_running_via_killed_tasks(self, adapter, mock_proc):
        """Verify that when returncode < 0 and task_id in _killed_tasks,
        CancelledByAdapterError is raised."""
        mock_proc.communicate = AsyncMock(return_value=(b"", b""))
        mock_proc.returncode = -9  # Killed

        adapter._killed_tasks.add("task-kill")

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(CancelledByAdapterError, match="killed by cancel"):
                await adapter.invoke(
                    "test",
                    context_id="ctx-k",
                    context=_make_context("task-kill"),
                )

        # Verify cleanup
        assert "task-kill" not in adapter._killed_tasks


# ──── Test: Cancel queued task (D2 - _cancelled_tasks) ────


class TestCancelQueued:
    @pytest.mark.asyncio
    async def test_cancelled_before_start(self, adapter):
        """Task marked in _cancelled_tasks raises CancelledByAdapterError
        immediately without spawning a subprocess."""
        adapter._cancelled_tasks.add("task-q")

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
        ) as mock_exec:
            with pytest.raises(CancelledByAdapterError, match="cancelled before execution"):
                await adapter.invoke(
                    "test",
                    context_id="ctx-q",
                    context=_make_context("task-q"),
                )

            # Subprocess should NOT have been created
            mock_exec.assert_not_called()

        # Cleanup
        assert "task-q" not in adapter._cancelled_tasks

    @pytest.mark.asyncio
    async def test_cancel_queued_via_api(self, adapter):
        """cancel() with no running process adds to _cancelled_tasks."""
        ctx = _make_context("task-queued")
        await adapter.cancel(context_id="ctx-1", context=ctx)
        assert "task-queued" in adapter._cancelled_tasks

    @pytest.mark.asyncio
    async def test_cancel_no_context_is_noop(self, adapter):
        """cancel() without a context object is a no-op."""
        await adapter.cancel(context_id="ctx-1")
        assert len(adapter._cancelled_tasks) == 0

    @pytest.mark.asyncio
    async def test_stream_cancelled_before_start(self, adapter):
        """stream() also respects _cancelled_tasks."""
        adapter._cancelled_tasks.add("task-sq")

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
        ) as mock_exec:
            with pytest.raises(CancelledByAdapterError, match="cancelled before execution"):
                async for _ in adapter.stream(
                    "test",
                    context_id="ctx-sq",
                    context=_make_context("task-sq"),
                ):
                    pass
            mock_exec.assert_not_called()


# ──── Test: Stale session retry ────


class TestStaleSessionRetry:
    @pytest.mark.asyncio
    async def test_invoke_stale_session_retries(self, adapter):
        """Non-zero exit + empty stdout + empty stderr + had --resume -> retry."""
        # Pre-set a session so --resume is used
        adapter._sessions["ctx-stale"] = "old-session"

        call_count = 0

        async def mock_create_subprocess(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            proc = AsyncMock()
            proc.pid = call_count

            if call_count == 1:
                # First call: stale session failure (both stdout AND stderr empty)
                proc.communicate = AsyncMock(return_value=(b"", b""))
                proc.returncode = 1
            else:
                # Second call: success (no --resume)
                stdout = "\n".join(
                    [
                        json.dumps(_assistant_event("retry success")),
                        json.dumps(_result_event("metadata", "new-sess")),
                    ]
                ).encode()
                proc.communicate = AsyncMock(return_value=(stdout, b""))
                proc.returncode = 0
            return proc

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=mock_create_subprocess,
        ):
            result = await adapter.invoke(
                "retry me",
                context_id="ctx-stale",
                context=_make_context("task-retry"),
            )

        assert result == "retry success"
        assert call_count == 2
        # Session should be updated to the new one
        assert adapter._sessions.get("ctx-stale") == "new-sess"

    @pytest.mark.asyncio
    async def test_no_retry_on_signal_kill(self, adapter):
        """Signal kill (returncode < 0) + empty stdout + had --resume -> NO retry.
        Only positive exit codes trigger stale session retry."""
        adapter._sessions["ctx-sig"] = "old-session"

        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"", b""))
        mock_proc.returncode = -15  # SIGTERM
        mock_proc.pid = 1

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            # Should NOT retry — signal kill is a real failure, not a stale session
            with pytest.raises(RuntimeError, match="exit code -15"):
                await adapter.invoke(
                    "signal test",
                    context_id="ctx-sig",
                    context=_make_context("task-sig"),
                )

        # Session should NOT have been cleared (no stale retry path taken)
        assert adapter._sessions.get("ctx-sig") == "old-session"

    @pytest.mark.asyncio
    async def test_invoke_no_retry_without_resume(self, adapter):
        """Non-zero exit + empty stdout but NO --resume -> no retry, just raise."""
        # No session set, so --resume won't be in command
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"", b"error"))
        mock_proc.returncode = 1
        mock_proc.pid = 1

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError, match="exit code 1"):
                await adapter.invoke(
                    "no retry",
                    context_id="ctx-nr",
                    context=_make_context("task-nr"),
                )

    @pytest.mark.asyncio
    async def test_invoke_no_retry_with_stderr(self, adapter):
        """Non-zero exit + empty stdout + had --resume BUT stderr has content
        -> NO retry. Stderr indicates a real error (auth, env, etc.)."""
        adapter._sessions["ctx-stderr"] = "valid-session"

        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(
            return_value=(b"", b"Authentication failed: invalid token")
        )
        mock_proc.returncode = 1
        mock_proc.pid = 1

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError, match="Authentication failed"):
                await adapter.invoke(
                    "test",
                    context_id="ctx-stderr",
                    context=_make_context("task-stderr"),
                )

        # Session should NOT have been cleared — it's still valid
        assert adapter._sessions.get("ctx-stderr") == "valid-session"

    @pytest.mark.asyncio
    async def test_stream_no_retry_with_stderr(self, adapter):
        """stream() with stderr content should NOT trigger stale retry."""
        adapter._sessions["ctx-stderr-s"] = "valid-session"

        mock_proc = AsyncMock()
        mock_proc.pid = 1
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock()
        mock_proc.stdout = AsyncLineIterator([])
        mock_proc.stderr = AsyncChunkReader(b"Environment error: missing API key")
        mock_proc.stdin = _stdin_stub()
        mock_proc.returncode = 1

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError, match="Environment error"):
                async for _ in adapter.stream(
                    "test",
                    context_id="ctx-stderr-s",
                    context=_make_context("task-stderr-s"),
                ):
                    pass

        # Session should NOT have been cleared
        assert adapter._sessions.get("ctx-stderr-s") == "valid-session"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "events",
        [
            [_tool_use_event()],
            [_tool_result_event()],
            [_tool_use_event(), _tool_result_event()],
            [_tool_progress_event()],
            [_tool_use_summary_event()],
            [_subagent_event("64")],
        ],
        ids=[
            "tool_use_alone",
            "tool_result_alone",
            "tool_use_and_result",
            "tool_progress_alone",
            "tool_use_summary_alone",
            "subagent_text_alone",
        ],
    )
    async def test_stream_no_retry_after_tool_activity(self, adapter, events):
        """Each form of tool activity alone blocks a fresh replay of the turn.

        Parameterized so each evidence kind is exercised on its own: the
        tool_result case fails if _has_tool_result stops working, the
        tool_progress/tool_use_summary cases fail if those types are not
        treated as started even with no earlier assistant event.
        """
        adapter._sessions["ctx-tool"] = "valid-session"
        calls = []

        async def mock_create_subprocess(*args, **kwargs):
            calls.append(args)
            proc = AsyncMock()
            proc.pid = len(calls)
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            proc.stdin = _stdin_stub()
            proc.stdout = AsyncLineIterator([_json_line(event) for event in events])
            proc.stderr = AsyncChunkReader(b"")
            proc.returncode = 1
            return proc

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=mock_create_subprocess,
        ):
            with pytest.raises(RuntimeError, match="not retried"):
                async for _ in adapter.stream(
                    "do it",
                    context_id="ctx-tool",
                    context=_make_context("task-tool"),
                ):
                    pass

        # The CLI ran once: no fresh --resume-less replay of a turn that did work.
        assert len(calls) == 1
        # The valid session is kept.
        assert adapter._sessions.get("ctx-tool") == "valid-session"

    @pytest.mark.asyncio
    async def test_stream_system_init_alone_still_retries_stale_session(self, adapter):
        """A startup-only system/init line does not block genuine stale recovery."""
        adapter._sessions["ctx-init"] = "old-session"
        calls = []

        async def mock_create_subprocess(*args, **kwargs):
            calls.append(args)
            proc = AsyncMock()
            proc.pid = len(calls)
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            proc.stdin = _stdin_stub()
            if len(calls) == 1:
                # Resumed run got no further than the startup-only init line.
                proc.stdout = AsyncLineIterator([_json_line(_system_init_event())])
                proc.returncode = 1
            else:
                proc.stdout = AsyncLineIterator(
                    [
                        _json_line(_assistant_event("init retry ok")),
                        _json_line(_result_event("metadata", "new-sess-init")),
                    ]
                )
                proc.returncode = 0
            proc.stderr = AsyncChunkReader(b"")
            return proc

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=mock_create_subprocess,
        ):
            chunks = []
            async for chunk in adapter.stream(
                "retry stream",
                context_id="ctx-init",
                context=_make_context("task-init"),
            ):
                chunks.append(chunk)

        assert "init retry ok" in chunks
        assert len(calls) == 2
        assert adapter._sessions.get("ctx-init") == "new-sess-init"

    @pytest.mark.asyncio
    async def test_stream_tool_activity_isolated_between_concurrent_contexts(self, adapter):
        """Concurrent streams keep per-run started state separate.

        The tool-activity context must fail without a replay while the
        genuinely stale context (empty stdout/stderr) retries and succeeds.
        Shared instance state would flip at least one of these outcomes.
        """
        adapter._sessions["ctx-tool-conc"] = "valid-session-tool"
        adapter._sessions["ctx-stale-conc"] = "old-session-stale"
        calls = []

        class YieldingLineIterator(AsyncLineIterator):
            async def readline(self) -> bytes:
                await asyncio.sleep(0)
                return await super().readline()

        def resumed_id(args):
            return args[args.index("--resume") + 1] if "--resume" in args else None

        async def mock_create_subprocess(*args, **kwargs):
            calls.append(args)
            proc = AsyncMock()
            proc.pid = len(calls)
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            proc.stdin = _stdin_stub()
            proc.stderr = AsyncChunkReader(b"")
            resumed = resumed_id(args)
            if resumed == "valid-session-tool":
                proc.stdout = YieldingLineIterator(
                    [_json_line(_tool_use_event()), _json_line(_tool_result_event())]
                )
                proc.returncode = 1
            elif resumed == "old-session-stale":
                proc.stdout = YieldingLineIterator([])
                proc.returncode = 1
            elif resumed is None:
                proc.stdout = YieldingLineIterator(
                    [
                        _json_line(_assistant_event("stale retry ok")),
                        _json_line(_result_event("metadata", "new-sess-conc")),
                    ]
                )
                proc.returncode = 0
            else:  # pragma: no cover - unexpected resume id in test dispatch
                raise AssertionError(f"unexpected --resume spawn: {args}")
            return proc

        async def collect(prompt, context_id, task_id):
            chunks = []
            try:
                async for chunk in adapter.stream(
                    prompt,
                    context_id=context_id,
                    context=_make_context(task_id),
                ):
                    chunks.append(chunk)
            except RuntimeError as exc:
                return ("error", str(exc), chunks)
            return ("ok", None, chunks)

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=mock_create_subprocess,
        ):
            tool_result, stale_result = await asyncio.gather(
                collect("tool prompt", "ctx-tool-conc", "task-tool-conc"),
                collect("stale prompt", "ctx-stale-conc", "task-stale-conc"),
            )

        # Tool context: failed turn, kept session, exactly one spawn.
        assert tool_result[0] == "error"
        assert "not retried" in tool_result[1]
        assert adapter._sessions.get("ctx-tool-conc") == "valid-session-tool"
        assert [resumed_id(args) for args in calls].count("valid-session-tool") == 1
        # Stale context: retried fresh and succeeded with the new session.
        assert stale_result[0] == "ok"
        assert "stale retry ok" in stale_result[2]
        assert adapter._sessions.get("ctx-stale-conc") == "new-sess-conc"
        assert [resumed_id(args) for args in calls].count("old-session-stale") == 1
        assert [resumed_id(args) for args in calls].count(None) == 1

    @pytest.mark.asyncio
    async def test_stream_stale_session_retries(self, adapter):
        """stream() also retries on stale session (both stdout and stderr empty)."""
        adapter._sessions["ctx-ss"] = "old-session"

        call_count = 0

        async def mock_create_subprocess(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            proc = AsyncMock()
            proc.pid = call_count
            proc.kill = MagicMock()
            proc.wait = AsyncMock()

            if call_count == 1:
                # First call: stale failure (no output, stderr empty too)
                proc.stdout = AsyncLineIterator([])
                proc.stderr = AsyncChunkReader(b"")
                proc.stdin = _stdin_stub()
                proc.returncode = 1
            else:
                # Second call: success (assistant text is the response)
                proc.stdout = AsyncLineIterator(
                    [
                        _json_line(_assistant_event("stream retry ok")),
                        _json_line(_result_event("metadata", "new-sess-s")),
                    ]
                )
                proc.stderr = AsyncChunkReader(b"")
                proc.stdin = _stdin_stub()
                proc.returncode = 0
            return proc

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=mock_create_subprocess,
        ):
            chunks = []
            async for chunk in adapter.stream(
                "retry stream",
                context_id="ctx-ss",
                context=_make_context("task-ss"),
            ):
                chunks.append(chunk)

        assert "stream retry ok" in chunks
        assert call_count == 2
        assert adapter._sessions.get("ctx-ss") == "new-sess-s"

    @pytest.mark.asyncio
    async def test_stream_no_retry_on_signal_kill(self, adapter):
        """Signal kill (returncode < 0) + no output + had --resume -> NO retry in stream."""
        adapter._sessions["ctx-sig-s"] = "old-session"

        mock_proc = AsyncMock()
        mock_proc.pid = 1
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock()
        mock_proc.stdout = AsyncLineIterator([])
        mock_proc.stderr = AsyncChunkReader(b"")
        mock_proc.stdin = _stdin_stub()
        mock_proc.returncode = -9  # SIGKILL

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            with pytest.raises(RuntimeError, match="exit code -9"):
                async for _ in adapter.stream(
                    "signal stream",
                    context_id="ctx-sig-s",
                    context=_make_context("task-sig-s"),
                ):
                    pass

        # Session should NOT have been cleared
        assert adapter._sessions.get("ctx-sig-s") == "old-session"

    @pytest.mark.asyncio
    async def test_invoke_retries_on_no_conversation_found_stderr(self, adapter):
        adapter._sessions["ctx-gone"] = "old-session"
        calls = []

        async def mock_create_subprocess(*args, **kwargs):
            calls.append(args)
            proc = AsyncMock()
            proc.pid = len(calls)
            if len(calls) == 1:
                proc.communicate = AsyncMock(
                    return_value=(b"", b"No conversation found with session ID: old-session")
                )
                proc.returncode = 1
            else:
                stdout = "\n".join(
                    [
                        json.dumps(_assistant_event("fresh start")),
                        json.dumps(_result_event("metadata", "new-sess")),
                    ]
                ).encode()
                proc.communicate = AsyncMock(return_value=(stdout, b""))
                proc.returncode = 0
            return proc

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=mock_create_subprocess,
        ):
            result = await adapter.invoke(
                "hi", context_id="ctx-gone", context=_make_context("task-gone")
            )

        assert result == "fresh start"
        assert len(calls) == 2
        assert "--resume" in calls[0] and "--resume" not in calls[1]
        assert adapter._sessions.get("ctx-gone") == "new-sess"

    @pytest.mark.asyncio
    async def test_stream_retries_on_no_conversation_found_stderr(self, adapter):
        adapter._sessions["ctx-gone-s"] = "old-session"
        calls = []

        async def mock_create_subprocess(*args, **kwargs):
            calls.append(args)
            proc = AsyncMock()
            proc.pid = len(calls)
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            proc.stdin = _stdin_stub()
            if len(calls) == 1:
                proc.stdout = AsyncLineIterator([])
                proc.stderr = AsyncChunkReader(
                    b"No conversation found with session ID: old-session"
                )
                proc.returncode = 1
            else:
                proc.stdout = AsyncLineIterator(
                    [
                        _json_line(_assistant_event("fresh stream")),
                        _json_line(_result_event("metadata", "new-sess-s")),
                    ]
                )
                proc.stderr = AsyncChunkReader(b"")
                proc.returncode = 0
            return proc

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=mock_create_subprocess,
        ):
            chunks = [
                c
                async for c in adapter.stream(
                    "hi", context_id="ctx-gone-s", context=_make_context("task-gone-s")
                )
            ]

        assert "fresh stream" in chunks
        assert len(calls) == 2
        assert "--resume" not in calls[1]
        assert adapter._sessions.get("ctx-gone-s") == "new-sess-s"

    def test_stale_hook_ignores_transcript_text(self, adapter):
        """Model text or tool output that quotes the message is not a stale session."""
        transcript = "\n".join(
            [
                json.dumps(_assistant_event("grep found: No conversation found with session ID:")),
                json.dumps(
                    {
                        "type": "user",
                        "message": {
                            "content": [
                                {
                                    "type": "tool_result",
                                    "content": "No conversation found with session ID: x",
                                }
                            ]
                        },
                    }
                ),
                json.dumps({"type": "result", "is_error": True, "result": "Max turns reached"}),
            ]
        )
        assert adapter._is_stale_session_error(transcript, "") is False
        assert adapter._is_stale_session_error(transcript, "rate limited") is False

    def test_stale_hook_matches_error_event(self, adapter):
        line = json.dumps(_error_event("No conversation found with session ID: abc"))
        assert adapter._is_stale_session_error(line, "") is True

    def test_stale_hook_matches_stdout_result_error(self, adapter):
        line = json.dumps(
            {
                "type": "result",
                "is_error": True,
                "result": "No conversation found with session ID: abc",
            }
        )
        assert adapter._is_stale_session_error(line, "") is True
        assert adapter._is_stale_session_error("", "no conversation found with session id: x")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "work_event",
        [
            _assistant_event("Working on it"),
            _tool_use_event(),
            _tool_result_event(),
            _tool_progress_event(),
            _tool_use_summary_event(),
            _subagent_event("64"),
            _assistant_event("Working\u2028on it"),
        ],
        ids=[
            "assistant_text",
            "tool_use",
            "tool_result",
            "tool_progress",
            "tool_use_summary",
            "subagent_text",
            "text_with_a_unicode_line_break",
        ],
    )
    async def test_invoke_no_retry_after_work_on_zero_exit_stale_result(self, adapter, work_event):
        """A zero-exit is_error stale result after work started is not retried.

        The transcript already shows the turn ran (assistant text or tool
        activity), so a fresh run could repeat side effects. Invoke has no
        yielded-output guard like streaming, so the stale hook itself must
        rule the retry out: one spawn, the failure surfaces, session kept.
        """
        adapter._sessions["ctx-work"] = "old-session"
        calls = []

        async def mock_create_subprocess(*args, **kwargs):
            calls.append(args)
            proc = AsyncMock()
            proc.pid = len(calls)
            if len(calls) == 1:
                stdout = "\n".join(
                    [
                        json.dumps(work_event, ensure_ascii=False),
                        json.dumps(
                            {
                                "type": "result",
                                "is_error": True,
                                "result": "No conversation found with session ID: old-session",
                            }
                        ),
                    ]
                ).encode()
                proc.communicate = AsyncMock(return_value=(stdout, b""))
                proc.returncode = 0
            else:
                # Only reachable if the retry wrongly fires; it would succeed.
                stdout = "\n".join(
                    [
                        json.dumps(_assistant_event("fresh start")),
                        json.dumps(_result_event("metadata", "new-sess")),
                    ]
                ).encode()
                proc.communicate = AsyncMock(return_value=(stdout, b""))
                proc.returncode = 0
            return proc

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=mock_create_subprocess,
        ):
            with pytest.raises(RuntimeError, match="No conversation found with session ID"):
                await adapter.invoke(
                    "hi", context_id="ctx-work", context=_make_context("task-work")
                )

        assert len(calls) == 1
        assert "--resume" in calls[0]
        assert adapter._sessions.get("ctx-work") == "old-session"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "prefix_events",
        [[], [_system_init_event()]],
        ids=["no_prefix", "system_init_only"],
    )
    async def test_invoke_retries_on_zero_exit_stale_result_before_any_work(
        self, adapter, prefix_events
    ):
        """Control: a missing session before any work still retries once.

        A startup-only system/init line is not work, so it must not block
        the fresh retry either.
        """
        adapter._sessions["ctx-gone0"] = "old-session"
        calls = []

        async def mock_create_subprocess(*args, **kwargs):
            calls.append(args)
            proc = AsyncMock()
            proc.pid = len(calls)
            if len(calls) == 1:
                stdout = "\n".join(
                    [
                        *[json.dumps(event) for event in prefix_events],
                        json.dumps(
                            {
                                "type": "result",
                                "is_error": True,
                                "result": "No conversation found with session ID: old-session",
                            }
                        ),
                    ]
                ).encode()
                proc.communicate = AsyncMock(return_value=(stdout, b""))
                proc.returncode = 0
            else:
                stdout = "\n".join(
                    [
                        json.dumps(_assistant_event("fresh start")),
                        json.dumps(_result_event("metadata", "new-sess")),
                    ]
                ).encode()
                proc.communicate = AsyncMock(return_value=(stdout, b""))
                proc.returncode = 0
            return proc

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            side_effect=mock_create_subprocess,
        ):
            result = await adapter.invoke(
                "hi", context_id="ctx-gone0", context=_make_context("task-gone0")
            )

        assert result == "fresh start"
        assert len(calls) == 2
        assert "--resume" in calls[0]
        assert "--resume" not in calls[1]
        assert adapter._sessions.get("ctx-gone0") == "new-sess"

    @pytest.mark.asyncio
    async def test_unrelated_stderr_still_fails(self, adapter):
        adapter._sessions["ctx-key"] = "valid-session"
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"", b"Invalid API key"))
        mock_proc.returncode = 1
        mock_proc.pid = 1
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ) as spawn:
            with pytest.raises(RuntimeError, match="Invalid API key"):
                await adapter.invoke("hi", context_id="ctx-key", context=_make_context("task-key"))
        assert spawn.call_count == 1
        assert adapter._sessions.get("ctx-key") == "valid-session"


# ──── Test: Session persistence (D4) ────


class TestSessionPersistence:
    @pytest.mark.asyncio
    async def test_session_resumes_after_restart(self, tmp_path, mock_proc):
        """A session recorded by one process is resumed by the next one on
        the same store for the same context_id."""
        store = str(tmp_path / "sessions.json")
        first = ClaudeCodeAdapter(working_dir=str(tmp_path), session_store_path=store)
        stdout = "\n".join(
            [
                json.dumps(_assistant_event("hi")),
                json.dumps(_result_event("metadata", "sess-persisted")),
            ]
        )
        mock_proc.communicate = AsyncMock(return_value=(stdout.encode(), b""))
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            await first.invoke("hello", context_id="ctx-1", context=_make_context("t1"))

        second = ClaudeCodeAdapter(working_dir=str(tmp_path), session_store_path=store)
        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ) as spawn:
            await second.invoke("again", context_id="ctx-1", context=_make_context("t2"))

        args = spawn.call_args[0]
        assert args[args.index("--resume") + 1] == "sess-persisted"
        cmd = second._build_command("again", "ctx-1")
        assert cmd.args[cmd.args.index("--resume") + 1] == "sess-persisted"

    @staticmethod
    def _seed_store(tmp_path):
        seeded = {"ctx-1": "sess-named", "_default": "sess-legacy"}
        store = tmp_path / "sessions.json"
        store.write_text(json.dumps(seeded))
        return store, seeded

    @pytest.mark.asyncio
    async def test_context_free_invoke_neither_resumes_nor_persists(
        self, tmp_path, mock_proc, monkeypatch
    ):
        """Two context-free invokes (and one after a restart) pass no
        --resume, write nothing to the store, and cannot evict the named
        sessions even at a cap of 2. Explicit named and "_default"
        contexts still resume their stored sessions."""
        monkeypatch.setattr(ClaudeCodeAdapter, "_MAX_SESSIONS", 2)
        store, seeded = self._seed_store(tmp_path)

        def stdout_for(session_id):
            return (
                json.dumps(_assistant_event("ok"))
                + "\n"
                + json.dumps(_result_event("metadata", session_id))
            ).encode()

        mock_proc.communicate = AsyncMock(
            side_effect=[
                (stdout_for("sess-transient-1"), b""),
                (stdout_for("sess-transient-2"), b""),
                (stdout_for("sess-transient-3"), b""),
                (stdout_for("sess-named"), b""),
                (stdout_for("sess-legacy"), b""),
            ]
        )
        spawn_target = "a2a_adapter.base_adapter.create_subprocess_exec"
        adapter = ClaudeCodeAdapter(working_dir=str(tmp_path), session_store_path=str(store))
        with patch(spawn_target, return_value=mock_proc) as spawn:
            await adapter.invoke("a", context=_make_context("t1"))
            await adapter.invoke("b", context=_make_context("t2"))
            first_args = [call.args for call in spawn.call_args_list]
            assert all("--resume" not in args for args in first_args)
            assert adapter._sessions == seeded
            assert json.loads(store.read_text()) == seeded

            restarted = ClaudeCodeAdapter(working_dir=str(tmp_path), session_store_path=str(store))
            assert restarted._sessions == seeded
            await restarted.invoke("c", context=_make_context("t3"))
            assert "--resume" not in spawn.call_args_list[2].args
            assert restarted._sessions == seeded
            assert json.loads(store.read_text()) == seeded

            await restarted.invoke("again", context_id="ctx-1", context=_make_context("t4"))
            await restarted.invoke("again", context_id="_default", context=_make_context("t5"))
        named_args = spawn.call_args_list[3].args
        assert named_args[named_args.index("--resume") + 1] == "sess-named"
        default_args = spawn.call_args_list[4].args
        assert default_args[default_args.index("--resume") + 1] == "sess-legacy"
        assert restarted._sessions == seeded
        assert json.loads(store.read_text()) == seeded

    @pytest.mark.asyncio
    async def test_context_free_stream_neither_resumes_nor_persists(self, tmp_path, monkeypatch):
        """Streaming follows the same rule: context-free streams never
        pass --resume and never persist, across a restart; named and
        explicit "_default" streams still resume."""
        monkeypatch.setattr(ClaudeCodeAdapter, "_MAX_SESSIONS", 2)
        store, seeded = self._seed_store(tmp_path)

        def stream_proc(session_id):
            proc = AsyncMock()
            proc.returncode = 0
            proc.pid = 777
            proc.stdout = AsyncLineIterator(
                [
                    _json_line(_assistant_event("ok")),
                    _json_line(_result_event("metadata", session_id)),
                ]
            )
            proc.stderr = AsyncChunkReader(b"")
            proc.stdin = _stdin_stub()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        procs = [
            stream_proc("sess-transient-1"),
            stream_proc("sess-transient-2"),
            stream_proc("sess-transient-3"),
            stream_proc("sess-named"),
            stream_proc("sess-legacy"),
        ]
        spawn_target = "a2a_adapter.base_adapter.create_subprocess_exec"
        adapter = ClaudeCodeAdapter(working_dir=str(tmp_path), session_store_path=str(store))

        async def collect(target, **kwargs):
            return "".join([chunk async for chunk in target.stream("x", **kwargs)])

        with patch(spawn_target, side_effect=procs) as spawn:
            assert await collect(adapter, context=_make_context("t1")) == "ok"
            assert await collect(adapter, context=_make_context("t2")) == "ok"
            assert all("--resume" not in call.args for call in spawn.call_args_list)
            assert adapter._sessions == seeded
            assert json.loads(store.read_text()) == seeded

            restarted = ClaudeCodeAdapter(working_dir=str(tmp_path), session_store_path=str(store))
            assert restarted._sessions == seeded
            assert await collect(restarted, context=_make_context("t3")) == "ok"
            assert "--resume" not in spawn.call_args_list[2].args
            assert restarted._sessions == seeded
            assert json.loads(store.read_text()) == seeded

            assert await collect(restarted, context_id="ctx-1", context=_make_context("t4")) == "ok"
            assert (
                await collect(restarted, context_id="_default", context=_make_context("t5")) == "ok"
            )
        named_args = spawn.call_args_list[3].args
        assert named_args[named_args.index("--resume") + 1] == "sess-named"
        default_args = spawn.call_args_list[4].args
        assert default_args[default_args.index("--resume") + 1] == "sess-legacy"
        assert restarted._sessions == seeded
        assert json.loads(store.read_text()) == seeded

    def test_save_and_load_roundtrip(self, tmp_path):
        store = str(tmp_path / "sessions.json")
        a1 = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            session_store_path=store,
        )
        a1._sessions = {"ctx-1": "sess-A", "ctx-2": "sess-B"}
        a1._save_sessions()

        a2 = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            session_store_path=store,
        )
        assert a2._sessions == {"ctx-1": "sess-A", "ctx-2": "sess-B"}

    def test_file_not_found_empty_dict(self, tmp_path):
        store = str(tmp_path / "nonexistent" / "sessions.json")
        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            session_store_path=store,
        )
        assert a._sessions == {}

    def test_corrupt_json_empty_dict(self, tmp_path):
        store = str(tmp_path / "sessions.json")
        with open(store, "w") as f:
            f.write("this is not json{{{")

        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            session_store_path=store,
        )
        assert a._sessions == {}

    def test_non_dict_json_empty_dict(self, tmp_path):
        store = str(tmp_path / "sessions.json")
        with open(store, "w") as f:
            json.dump([1, 2, 3], f)

        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            session_store_path=store,
        )
        assert a._sessions == {}

    def test_default_session_store_path(self, tmp_path):
        """The default store lives in the per-user state dir, not in the
        project the agent works on, and differs per working dir."""
        proj_a = tmp_path / "proj-a"
        proj_b = tmp_path / "proj-b"
        a = ClaudeCodeAdapter(working_dir=str(proj_a))
        b = ClaudeCodeAdapter(working_dir=str(proj_b))
        assert a._session_store_path == os.path.join(
            default_state_dir("claude-code", str(proj_a)), "sessions.json"
        )
        assert not a._session_store_path.startswith(str(proj_a) + os.sep)
        assert a._session_store_path != b._session_store_path

    def test_default_store_survives_restart(self, tmp_path):
        a1 = ClaudeCodeAdapter(working_dir=str(tmp_path))
        a1._sessions = {"ctx-1": "sess-A"}
        a1._save_sessions()
        a2 = ClaudeCodeAdapter(working_dir=str(tmp_path))
        assert a2._sessions == {"ctx-1": "sess-A"}
        assert not (tmp_path / ".a2a-adapter").exists()

    def test_save_sessions_basename_path(self, tmp_path, monkeypatch):
        """session_store_path with no directory (bare basename) should not
        crash on os.makedirs('') — it should write to current dir."""
        monkeypatch.chdir(tmp_path)
        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            session_store_path="sessions.json",
        )
        a._sessions = {"ctx-1": "sess-X"}
        a._save_sessions()
        assert (tmp_path / "sessions.json").exists()


# ──── Test: Metadata ────


class TestMetadata:
    def test_metadata_defaults(self, adapter):
        meta = adapter.get_metadata()
        assert meta.name == "Claude Code"
        assert meta.description == "Claude Code coding agent"
        assert meta.streaming is True

    def test_metadata_custom(self, tmp_path):
        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            name="My Claude Agent",
            description="Does everything",
            skills=[{"id": "code", "name": "Code"}],
            session_store_path=str(tmp_path / "s.json"),
        )
        meta = a.get_metadata()
        assert meta.name == "My Claude Agent"
        assert meta.description == "Does everything"
        assert len(meta.skills) == 1

    def test_supports_streaming(self, adapter):
        assert adapter.supports_streaming() is True


# ──── Test: Loader integration ────


class TestLoaderIntegration:
    def test_load_adapter_claude_code(self, tmp_path):
        a = load_adapter(
            {
                "adapter": "claude-code",
                "working_dir": str(tmp_path),
                "session_store_path": str(tmp_path / "s.json"),
            }
        )
        assert isinstance(a, ClaudeCodeAdapter)
        assert a.working_dir == str(tmp_path)

    def test_load_adapter_with_options(self, tmp_path):
        a = load_adapter(
            {
                "adapter": "claude-code",
                "working_dir": str(tmp_path),
                "timeout": 120,
                "claude_path": "/opt/claude",
                "session_store_path": str(tmp_path / "s.json"),
            }
        )
        assert isinstance(a, ClaudeCodeAdapter)
        assert a.timeout == 120
        assert a.claude_path == "/opt/claude"

    def test_load_adapter_with_skip_permissions(self, tmp_path):
        a = load_adapter(
            {
                "adapter": "claude-code",
                "working_dir": str(tmp_path),
                "skip_permissions": True,
                "session_store_path": str(tmp_path / "s.json"),
            }
        )
        assert isinstance(a, ClaudeCodeAdapter)
        assert a.skip_permissions is True


# ──── Test: Server integration ────


class TestServerIntegration:
    def test_build_agent_card(self, adapter):
        card = build_agent_card(adapter, url="http://localhost:9010")
        assert card.name == "Claude Code"
        assert card.capabilities.streaming is True

    def test_to_a2a_builds_app(self, adapter):
        app = to_a2a(adapter)
        assert app is not None


# ──── Test: Flat import ────


def test_flat_import():
    from a2a_adapter import ClaudeCodeAdapter as CC

    assert CC is ClaudeCodeAdapter


# ──── Test: Async context manager ────


@pytest.mark.asyncio
async def test_context_manager(tmp_path):
    async with ClaudeCodeAdapter(
        working_dir=str(tmp_path),
        session_store_path=str(tmp_path / "s.json"),
    ) as adapter:
        assert isinstance(adapter, ClaudeCodeAdapter)


# ──── Test: close() ────


@pytest.mark.asyncio
async def test_close_kills_active_processes(adapter):
    mock_proc = MagicMock()
    mock_proc.returncode = None
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock()

    adapter._active_processes["task-1"] = mock_proc
    await adapter.close()

    mock_proc.kill.assert_called_once()
    assert len(adapter._active_processes) == 0
    assert len(adapter._cancelled_tasks) == 0
    assert len(adapter._killed_tasks) == 0


# ──── Test: stdout EOF before returncode set ────


class TestStreamingStdoutEOF:
    """Regression: stdout EOF before proc.returncode is set must NOT trigger abort path."""

    @pytest.mark.asyncio
    async def test_stdout_eof_before_returncode_no_abort(self, adapter):
        """When stdout reaches EOF but proc.returncode is still None at that instant,
        the streaming method should follow the normal (non-aborted) cleanup path:
        await proc.wait() then await stderr_task — NOT the abort path that
        cancels stderr_task and force-kills the process.

        This simulates the real-world race condition where the subprocess has
        closed its stdout pipe but hasn't fully exited yet.
        """
        lines = [
            _json_line(_assistant_event("response text")),
            _json_line(_result_event("metadata", "sess-eof")),
        ]

        # Simulate: returncode is None when stdout EOF happens,
        # then becomes 0 after proc.wait() is called
        mock_proc = MagicMock()
        mock_proc.pid = 42
        mock_proc.stdout = AsyncLineIterator(lines)
        mock_proc.stderr = AsyncChunkReader(b"some warnings")
        mock_proc.stdin = _stdin_stub()
        mock_proc.kill = MagicMock()

        # returncode starts as None (process still "running" from OS perspective)
        mock_proc.returncode = None

        async def fake_wait():
            # Simulates: after wait(), returncode becomes 0
            mock_proc.returncode = 0

        mock_proc.wait = AsyncMock(side_effect=fake_wait)

        with patch(
            "a2a_adapter.base_adapter.create_subprocess_exec",
            return_value=mock_proc,
        ):
            chunks = []
            async for chunk in adapter.stream(
                "test eof",
                context_id="ctx-eof",
                context=_make_context("task-eof"),
            ):
                chunks.append(chunk)

        # Verify: response was collected correctly
        assert "response text" in chunks
        assert adapter._sessions["ctx-eof"] == "sess-eof"

        # KEY ASSERTION: proc.kill() was NOT called (no abort path triggered)
        mock_proc.kill.assert_not_called()

        # Verify: proc.wait() WAS called (normal cleanup)
        mock_proc.wait.assert_called()


# ──── Test: Environment variables ────


class TestEnvVars:
    def test_build_env_includes_custom_vars(self, tmp_path):
        a = ClaudeCodeAdapter(
            working_dir=str(tmp_path),
            env_vars={"CUSTOM_VAR": "custom_value"},
            session_store_path=str(tmp_path / "s.json"),
        )
        env = a._build_env()
        assert env["CUSTOM_VAR"] == "custom_value"
        # Should also include system PATH
        assert "PATH" in env

    def test_build_env_without_custom_vars(self, adapter):
        env = adapter._build_env()
        assert "PATH" in env
