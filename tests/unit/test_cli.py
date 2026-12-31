"""Tests for the thin a2a-adapter command-line entry point."""

import json
import logging
from unittest.mock import ANY, patch

import pytest

from a2a_adapter._file_input import FILE_SUFFIXES
from a2a_adapter._file_output import OUTPUT_TYPES
from a2a_adapter.cli import main
from a2a_adapter.integrations.antigravity import AntigravityAdapter
from a2a_adapter.integrations.claude_code import ClaudeCodeAdapter
from a2a_adapter.integrations.codex import CodexAdapter
from a2a_adapter.integrations.deepseek_harness import DeepSeekHarnessAdapter
from a2a_adapter.integrations.omp import OmpAdapter, OmpRpcProcess
from a2a_adapter.integrations.openclaw import OpenClawAdapter
from a2a_adapter.integrations.pi import PiAdapter, PiRpcProcess
from a2a_adapter.server import _agent_card_json, build_agent_card
from a2a_adapter.terminal import TerminalDisplay, Verbosity


@pytest.fixture(autouse=True)
def no_auth_token_env(monkeypatch):
    """main() pops $A2A_AUTH_TOKEN; never let it touch the real environment."""
    monkeypatch.delenv("A2A_AUTH_TOKEN", raising=False)


@pytest.fixture(autouse=True)
def dsh_sdk_installed(monkeypatch):
    """CI has no deepseek-harness-sdk; dsh tests below opt out where it matters."""
    monkeypatch.setattr("a2a_adapter.cli._dsh_sdk_installed", lambda: True)


def test_pi_cli_uses_current_contract_and_forwards_native_args(tmp_path, monkeypatch):
    monkeypatch.setenv("A2A_PI_COMMAND", "npx tsx /opt/pi/src/cli.ts")

    with patch("a2a_adapter.cli.serve_agent") as serve:
        result = main(
            [
                "pi",
                "--cwd",
                str(tmp_path),
                "--port",
                "9012",
                "--",
                "--model",
                "anthropic/example",
                "--thinking",
                "high",
            ]
        )

    assert result == 0
    adapter = serve.call_args.args[0]
    assert isinstance(adapter, PiAdapter)
    assert adapter.working_dir == str(tmp_path.resolve())
    assert adapter.pi_command == ["npx", "tsx", "/opt/pi/src/cli.ts"]
    assert adapter.cli_args == ["--model", "anthropic/example", "--thinking", "high"]
    assert adapter.session_id is None  # one session per conversation
    serve.assert_called_once_with(
        adapter, host="127.0.0.1", port=9012, log_level="warning", display=ANY, auth_token=None
    )


def test_pi_cli_session_id_fixes_the_session(tmp_path):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["pi", "--cwd", str(tmp_path), "--session-id", "mine"])

    assert serve.call_args.args[0].session_id == "mine"


def test_codex_cli_forwards_native_args_before_adapter_protocol_args(tmp_path):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(
            [
                "codex",
                "--cwd",
                str(tmp_path),
                "--executable",
                "/opt/codex",
                "--",
                "--model",
                "example-model",
                "--sandbox",
                "workspace-write",
            ]
        )

    adapter = serve.call_args.args[0]
    assert isinstance(adapter, CodexAdapter)
    assert adapter.codex_path == "/opt/codex"
    assert adapter.cli_args == ["--model", "example-model", "--sandbox", "workspace-write"]
    first = adapter._build_command("hello", "ctx")
    assert first.stdin == "hello"
    assert first.args == [
        "/opt/codex",
        "exec",
        "--model",
        "example-model",
        "--sandbox",
        "workspace-write",
        "--json",
        "-",
    ]

    adapter._sessions["ctx"] = "thread-1"
    resumed = adapter._build_command("continue", "ctx")
    assert resumed.stdin == "continue"
    assert resumed.args == [
        "/opt/codex",
        "exec",
        "--model",
        "example-model",
        "--sandbox",
        "workspace-write",
        "resume",
        "thread-1",
        "--json",
        "-",
    ]


def test_claude_cli_forwards_native_args(tmp_path):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(
            [
                "claude",
                "--cwd",
                str(tmp_path),
                "--",
                "--model",
                "example-model",
            ]
        )

    adapter = serve.call_args.args[0]
    assert isinstance(adapter, ClaudeCodeAdapter)
    command = adapter._build_command("hello", "ctx").args
    assert command[:4] == ["claude", "--model", "example-model", "-p"]


@pytest.mark.parametrize("agent", ["antigravity", "claude", "codex"])
@pytest.mark.parametrize(
    ("flags", "modes"),
    [
        ([], ["text"]),
        (["--image-input"], ["text", "image/png", "image/jpeg", "image/webp", "image/gif"]),
        (
            [
                "--image-input",
                "--image-mime-type=image/jpeg",
                "--image-mime-type",
                "IMAGE/PNG",
                "--image-mime-type=image/png",
            ],
            ["text", "image/png", "image/jpeg"],
        ),
    ],
)
def test_cli_image_modes(tmp_path, agent, flags, modes):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main([agent, "--cwd", str(tmp_path), *flags, "--", "--model", "example"])
    adapter = serve.call_args.args[0]
    assert adapter.get_metadata().input_modes == modes
    assert adapter.cli_args == ["--model", "example"]


@pytest.mark.parametrize(
    "flags",
    [
        ["--image-mime-type=image/png"],
        ["--image-input", "--image-mime-type=image/*"],
        ["--image-input", "--image-mime-type=application/pdf"],
        ["--image-input", "--image-mime-type="],
        ["--image-input", "--", "--input-format", "text"],
        ["--image-input", "--", "--input-format=stream-json"],
        ["--image-input", "--", "--replay-user-messages"],
    ],
)
def test_claude_cli_reports_image_config_errors_before_serving(tmp_path, flags, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve, pytest.raises(SystemExit, match="2"):
        main(["claude", "--cwd", str(tmp_path), *flags])
    serve.assert_not_called()
    error = capsys.readouterr().err
    assert "error:" in error and "Traceback" not in error


def test_claude_cli_keeps_native_input_flags_when_images_disabled(tmp_path):
    native = ["--input-format", "text", "--replay-user-messages"]
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["claude", "--cwd", str(tmp_path), "--", *native])
    assert serve.call_args.args[0].cli_args == native


@pytest.mark.parametrize(
    "flags",
    [
        ["--image-mime-type", "image/png"],
        ["--image-input", "--image-mime-type=image/*"],
        ["--image-input", "--", "--image", "private.png"],
        ["--image-input", "--", "--image=private.png"],
        ["--image-input", "--", "-i", "private.png"],
        ["--image-input", "--", "-iprivate.png"],
        ["--image-input", "--", "--remote", "ws://private.example"],
        ["--image-input", "--", "--remote=ws://private.example"],
        ["--image-input", "--", "--remote-auth-token-env", "PRIVATE_TOKEN"],
        ["--image-input", "--", "review"],
        ["--image-input", "--", "resume", "private-thread"],
    ],
)
def test_codex_cli_reports_image_config_errors_before_serving(tmp_path, flags, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve, pytest.raises(SystemExit, match="2"):
        main(["codex", "--cwd", str(tmp_path), *flags])
    serve.assert_not_called()
    error = capsys.readouterr().err
    assert "error:" in error and "Traceback" not in error
    for value in ("private.png", "private.example", "PRIVATE_TOKEN", "private-thread"):
        assert value not in error


def test_codex_cli_keeps_native_image_and_remote_flags_when_images_disabled(tmp_path):
    native = ["--image", "local.png", "--remote=ws://example.invalid"]
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["codex", "--cwd", str(tmp_path), "--", *native])
    assert serve.call_args.args[0].cli_args == native


def test_codex_cli_does_not_treat_native_values_as_image_flags(tmp_path):
    native = ["--model=--image", "--config", 'profile="--remote"', "-pimage-profile"]
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["codex", "--cwd", str(tmp_path), "--image-input", "--", *native])
    assert serve.call_args.args[0].cli_args == native


@pytest.mark.parametrize("flag", ["--image-input", "--image-mime-type=image/png"])
def test_openclaw_rejects_image_flags(tmp_path, flag, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve, pytest.raises(SystemExit, match="2"):
        main(["openclaw", "--cwd", str(tmp_path), flag])
    serve.assert_not_called()
    assert "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize("agent", ["pi", "omp"])
def test_pi_omp_cli_image_modes_require_disabled_extensions(tmp_path, agent, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve, pytest.raises(SystemExit, match="2"):
        main([agent, "--cwd", str(tmp_path), "--image-input"])
    serve.assert_not_called()
    assert "no-extensions" in capsys.readouterr().err

    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(
            [
                agent,
                "--cwd",
                str(tmp_path),
                "--image-input",
                "--image-mime-type",
                "image/png",
                "--",
                "--no-extensions",
            ]
        )
    adapter = serve.call_args.args[0]
    assert adapter.get_metadata().input_modes == ["text", "image/png"]
    assert adapter.cli_args == ["--no-extensions"]


@pytest.mark.parametrize(
    ("flags", "modes"),
    [
        ([], ["text"]),
        (
            ["--file-input"],
            [
                "text",
                "text/plain",
                "text/markdown",
                "text/csv",
                "application/json",
                "text/x-log",
                "text/x-diff",
                "text/x-patch",
            ],
        ),
        (
            ["--file-input", "--file-mime-type=TEXT/csv", "--file-mime-type", "text/plain"],
            ["text", "text/plain", "text/csv"],
        ),
    ],
)
def test_codex_cli_file_modes(tmp_path, flags, modes):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["codex", "--cwd", str(tmp_path), *flags, "--", "--model", "example"])
    adapter = serve.call_args.args[0]
    assert adapter.get_metadata().input_modes == modes
    assert adapter.cli_args == ["--model", "example"]


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--file-mime-type=text/csv"], "file_mime_types requires file_input=True."),
        (["--file-input", "--file-mime-type=application/pdf"], "only supported file types."),
        (["--file-input", "--file-mime-type="], "only supported file types."),
    ],
)
def test_codex_cli_reports_file_config_errors_before_serving(tmp_path, flags, message, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve, pytest.raises(SystemExit, match="2"):
        main(["codex", "--cwd", str(tmp_path), *flags])
    serve.assert_not_called()
    error = capsys.readouterr().err
    assert message in error and "Traceback" not in error


@pytest.mark.parametrize(
    ("flags", "modes"),
    [
        (["--file-input"], ["text", "application/pdf", *FILE_SUFFIXES]),
        (
            [
                "--file-input",
                "--file-mime-type=application/pdf",
                "--image-input",
                "--image-mime-type=image/png",
            ],
            ["text", "image/png", "application/pdf"],
        ),
    ],
)
@pytest.mark.parametrize("agent", ["antigravity", "claude"])
def test_cli_pdf_and_file_modes(tmp_path, agent, flags, modes):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main([agent, "--cwd", str(tmp_path), *flags, "--", "--model", "example"])
    adapter = serve.call_args.args[0]
    assert adapter.get_metadata().input_modes == modes
    assert adapter.cli_args == ["--model", "example"]


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--file-mime-type=application/pdf"], "file_mime_types requires file_input=True."),
        (["--file-input", "--file-mime-type=image/png"], "only supported file types."),
    ],
)
@pytest.mark.parametrize("agent", ["antigravity", "claude"])
def test_cli_reports_file_config_errors_before_serving(tmp_path, agent, flags, message, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve, pytest.raises(SystemExit, match="2"):
        main([agent, "--cwd", str(tmp_path), *flags])
    serve.assert_not_called()
    error = capsys.readouterr().err
    assert message in error and "Traceback" not in error


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--file-input", "--", "--worktree"], "locally in working_dir"),
        (["--file-input", "--", "--input-format", "text"], "file_input manages input format"),
    ],
)
def test_claude_cli_reports_native_flags_that_files_rule_out(tmp_path, flags, message, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve, pytest.raises(SystemExit, match="2"):
        main(["claude", "--cwd", str(tmp_path), *flags])
    serve.assert_not_called()
    error = capsys.readouterr().err
    assert message in error and "Traceback" not in error


def test_codex_cli_keeps_files_and_codex_in_one_directory(tmp_path, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve, pytest.raises(SystemExit, match="2"):
        main(["codex", "--cwd", str(tmp_path), "--file-input", "--", "--worktree"])
    serve.assert_not_called()
    assert "local exec in working_dir" in capsys.readouterr().err


def test_claude_cli_file_output(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("A2A_CLAUDE_SKIP_PERMISSIONS", raising=False)
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["claude", "--cwd", str(tmp_path), "--file-output", "--file-input"])
        agent = serve.call_args.args[0]
        assert agent.get_metadata().output_modes == ["text", *OUTPUT_TYPES]
        assert agent.get_metadata().input_modes == ["text", "application/pdf", *FILE_SUFFIXES]
        assert not agent.skip_permissions
        with pytest.raises(SystemExit, match="2"):
            main(["claude", "--cwd", str(tmp_path), "--file-output", "--", "--worktree"])
        assert "file_output" in capsys.readouterr().err
        serve.assert_called_once()


def test_codex_cli_file_output(tmp_path, capsys):
    def serve(*args):
        with patch("a2a_adapter.cli.serve_agent") as serve_agent:
            main(["codex", "--cwd", str(tmp_path), *args])
        return serve_agent.call_args.args[0].get_metadata()

    assert serve().output_modes == ["text"]
    on = serve("--file-output", "--", "--sandbox", "workspace-write")
    assert on.output_modes == ["text", *OUTPUT_TYPES] and on.input_modes == ["text"]
    with pytest.raises(SystemExit, match="2"):
        serve("--file-output", "--", "--worktree")
    assert "file output requires local exec in working_dir" in capsys.readouterr().err


@pytest.mark.parametrize("agent", ["openclaw"])
@pytest.mark.parametrize("flag", ["--file-input", "--file-mime-type=text/csv"])
def test_other_agents_reject_file_flags(tmp_path, agent, flag, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve, pytest.raises(SystemExit, match="2"):
        main([agent, "--cwd", str(tmp_path), flag])
    serve.assert_not_called()
    assert "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize("agent", ["pi", "omp"])
def test_rpc_cli_file_output(tmp_path, agent):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main([agent, "--cwd", str(tmp_path), "--file-output"])
    adapter = serve.call_args.args[0]
    assert adapter.get_metadata().output_modes == ["text", *OUTPUT_TYPES]
    assert adapter.get_metadata().input_modes == ["text"]
    assert adapter.cli_args == []


@pytest.mark.parametrize("agent", ["pi", "omp"])
def test_rpc_cli_file_input(tmp_path, agent):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main([agent, "--cwd", str(tmp_path), "--file-input", "--file-mime-type", "text/csv"])
    metadata = serve.call_args.args[0].get_metadata()
    assert (metadata.input_modes, metadata.output_modes) == (["text", "text/csv"], ["text"])


def test_antigravity_cli_file_output(tmp_path, monkeypatch):
    monkeypatch.delenv("A2A_ANTIGRAVITY_SKIP_PERMISSIONS", raising=False)
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["antigravity", "--cwd", str(tmp_path), "--file-output", "--", "--mode", "plan"])
    adapter = serve.call_args.args[0]
    assert adapter.get_metadata().output_modes == ["text", *OUTPUT_TYPES]
    assert adapter.get_metadata().input_modes == ["text"]
    assert adapter.cli_args == ["--mode", "plan"] and not adapter.skip_permissions


def test_antigravity_cli_forwards_native_args(tmp_path):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(
            [
                "antigravity",
                "--cwd",
                str(tmp_path),
                "--executable",
                "/opt/agy",
                "--",
                "--model",
                "example-model",
            ]
        )

    adapter = serve.call_args.args[0]
    assert isinstance(adapter, AntigravityAdapter)
    assert adapter.working_dir == str(tmp_path.resolve())
    command = adapter._build_command("hello", "ctx").args
    assert command[:3] == ["/opt/agy", "--model", "example-model"]
    assert command[-1] == "--print=hello"


def test_omp_cli_maps_options_and_forwards_native_args(tmp_path, monkeypatch):
    monkeypatch.delenv("A2A_OMP_COMMAND", raising=False)
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(
            [
                "omp",
                "--cwd",
                str(tmp_path),
                "--model",
                "anthropic/example",
                "--approval-mode",
                "always-ask",
                "--session-dir",
                str(tmp_path / "s"),
                "--timeout",
                "90",
                "--",
                "--thinking",
                "high",
                "--config",
                "overlay.yml",
            ]
        )

    adapter = serve.call_args.args[0]
    assert isinstance(adapter, OmpAdapter)
    assert adapter.working_dir == str(tmp_path.resolve())
    assert adapter.omp_command == ["omp"]
    assert adapter.model == "anthropic/example"
    assert adapter.approval_mode == "always-ask"
    assert adapter.session_dir == str(tmp_path / "s")
    assert adapter.timeout == 90
    assert adapter.cli_args == ["--thinking", "high", "--config", "overlay.yml"]


def test_omp_cli_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("A2A_OMP_COMMAND", raising=False)
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["omp", "--cwd", str(tmp_path)])
    adapter = serve.call_args.args[0]
    assert adapter.model is None
    assert adapter.approval_mode is None
    assert adapter.cli_args == []


def test_omp_cli_command_from_env_and_executable(tmp_path, monkeypatch):
    monkeypatch.setenv("A2A_OMP_COMMAND", "bun /opt/omp/cli.ts")
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["omp", "--cwd", str(tmp_path)])
    assert serve.call_args.args[0].omp_command == ["bun", "/opt/omp/cli.ts"]
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["omp", "--cwd", str(tmp_path), "--executable", "/opt/omp"])
    assert serve.call_args.args[0].omp_command == ["/opt/omp"]


def test_omp_cli_rejects_an_empty_command_env(tmp_path, monkeypatch):
    monkeypatch.setenv("A2A_OMP_COMMAND", " ")
    with pytest.raises(SystemExit, match="2"):
        main(["omp", "--cwd", str(tmp_path)])


def test_omp_cli_rejects_an_unknown_approval_mode(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        main(["omp", "--cwd", str(tmp_path), "--approval-mode", "never"])


@pytest.mark.parametrize("subcommand", ["acp", "plugin", "update"])
def test_omp_cli_rejects_a_leading_subcommand(tmp_path, subcommand, capsys):
    with pytest.raises(SystemExit, match="2"):
        main(["omp", "--cwd", str(tmp_path), "--", subcommand])
    assert "subcommands are managed" in capsys.readouterr().err


@pytest.mark.parametrize("native_option", ["-print", "-color", "-pignored", "-cx"])
def test_omp_cli_forwards_single_dash_words_that_start_with_managed_flags(tmp_path, native_option):
    """omp matches flags exactly, like Pi."""
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["omp", "--cwd", str(tmp_path), "--", native_option])
    assert serve.call_args.args[0].cli_args == [native_option]


@pytest.mark.parametrize(("flags", "has_media"), [([], False), (["--media-output"], True)])
def test_openclaw_cli_media_output_modes(tmp_path, flags, has_media):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["openclaw", "--cwd", str(tmp_path), *flags])
    modes = build_agent_card(serve.call_args.args[0]).default_output_modes
    assert modes[0] == "text"
    assert ("image/png" in modes) is has_media
    assert ("application/octet-stream" in modes) is has_media


def test_openclaw_cli_maps_owned_options_and_forwards_native_args(tmp_path):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(
            [
                "openclaw",
                "--cwd",
                str(tmp_path),
                "--agent-id",
                "main",
                "--thinking",
                "high",
                "--",
                "--native-option",
                "value",
            ]
        )

    adapter = serve.call_args.args[0]
    assert isinstance(adapter, OpenClawAdapter)
    assert adapter.working_directory == str(tmp_path.resolve())
    command = adapter._build_command("hello", "session")
    assert command.stdin == "hello"
    assert command.args == [
        "openclaw",
        "agent",
        "--native-option",
        "value",
        "--message-file",
        "-",
        "--json",
        "--session-id",
        "session",
        "--thinking",
        "high",
        "--agent",
        "main",
    ]


@pytest.mark.parametrize("local", [False, True])
def test_openclaw_cli_local_option(tmp_path, local):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["openclaw", "--cwd", str(tmp_path), *(["--local"] if local else [])])

    command = serve.call_args.args[0]._build_command("hello", "session")
    assert ("--local" in command.args) is local


@pytest.mark.parametrize(
    "argv",
    [
        ["-help"],
        ["pi", "-help"],
        ["codex", "-help"],
        ["claude", "-help"],
        ["antigravity", "-help"],
        ["omp", "-help"],
        ["openclaw", "-help"],
        ["dsh", "-help"],
    ],
)
def test_help_aliases_include_usage(argv, capsys):
    with pytest.raises(SystemExit, match="0"):
        main(argv)
    assert "usage:" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("agent", "managed_option"),
    [
        ("pi", "--mode"),
        ("pi", "--session-id=other"),
        ("codex", "--json"),
        ("codex", "-C/tmp"),
        ("codex", "-opath"),
        ("claude", "--output-format"),
        ("claude", "-csession-id"),
        ("claude", "-pignored"),
        # Commander clusters short flags: -print is -p plus -r "int".
        ("claude", "-print"),
        ("claude", "-color"),
        ("antigravity", "-p"),
        ("antigravity", "-pignored"),
        ("antigravity", "--print"),
        ("antigravity", "--prompt=hi"),
        ("antigravity", "--output-format"),
        ("antigravity", "--input-format=stream-json"),
        ("antigravity", "--conversation"),
        ("antigravity", "--conversation=abc"),
        ("antigravity", "--continue"),
        ("antigravity", "-c"),
        ("antigravity", "--disable-slash-commands"),
        ("omp", "--mode"),
        ("omp", "--mode=rpc"),
        ("omp", "-p"),
        ("omp", "--print"),
        ("omp", "-c"),
        ("omp", "--continue"),
        ("omp", "-r"),
        ("omp", "--resume=abc"),
        ("omp", "--session"),
        ("omp", "--fork"),
        ("omp", "--restore"),
        ("omp", "--session-dir"),
        ("omp", "--no-session"),
        ("omp", "--goal"),
        ("omp", "--export"),
        ("omp", "--alias"),
        ("omp", "--from-claude"),
        ("omp", "--from-codex"),
        ("omp", "--cwd"),
        ("omp", "--model"),
        ("omp", "--model=x"),
        ("omp", "--approval-mode"),
        ("omp", "--max-time"),
        ("omp", "--auto-approve"),
        ("omp", "--yolo"),
        ("omp", "--yolo=true"),
        # Every CLI adapter appends its own flags after cli_args: "--" would stop option parsing.
        ("pi", "--"),
        ("codex", "--"),
        ("claude", "--"),
        ("antigravity", "--"),
        ("omp", "--"),
        ("openclaw", "--"),
        ("omp", "--session-id"),
        ("omp", "--session-id=abc"),
        # A resumed session's saved model would override it; use --model provider/id.
        ("omp", "--provider"),
        ("omp", "--provider=openai"),
        ("openclaw", "--message"),
        ("openclaw", "--message-file"),
        ("openclaw", "--message-file=prompt.md"),
        ("openclaw", "-m"),
        ("openclaw", "-mhello"),
    ],
)
def test_cli_rejects_adapter_managed_native_options(tmp_path, agent, managed_option):
    with pytest.raises(SystemExit, match="2"):
        main([agent, "--cwd", str(tmp_path), "--", managed_option])


@pytest.mark.parametrize("native_option", ["-print", "-color", "-pignored"])
def test_pi_cli_forwards_single_dash_words_that_start_with_managed_flags(tmp_path, native_option):
    """Pi matches flags exactly, so -print is not its managed -p."""
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["pi", "--cwd", str(tmp_path), "--", native_option])

    assert serve.call_args.args[0].cli_args == [native_option]


def test_dsh_cli_maps_options_to_the_sdk_adapter(tmp_path):
    home = tmp_path / "dsh-home"
    with patch("a2a_adapter.cli.serve_agent") as serve:
        result = main(
            [
                "dsh",
                "--cwd",
                str(tmp_path),
                "--model",
                "deepseek-example",
                "--provider",
                "deepseek-official",
                "--profile",
                "sdk-minimal",
                "--dsh-home",
                str(home),
                "--reasoning-effort",
                "high",
                "--max-tokens",
                "2048",
                "--startup-timeout",
                "45",
                "--timeout",
                "120",
                "--executable",
                "/opt/dsh",
            ]
        )

    assert result == 0
    adapter = serve.call_args.args[0]
    assert isinstance(adapter, DeepSeekHarnessAdapter)
    assert adapter.working_dir == str(tmp_path.resolve())
    assert adapter.model == "deepseek-example"
    assert adapter.provider == "deepseek-official"
    assert adapter.profile == "sdk-minimal"
    assert adapter.dsh_home == str(home)
    assert adapter.reasoning_effort == "high"
    assert adapter.max_tokens == 2048
    assert adapter.startup_timeout == 45
    assert adapter.timeout == 120
    assert adapter.dsh_bin == "/opt/dsh"
    serve.assert_called_once_with(
        adapter, host="127.0.0.1", port=9000, log_level="warning", display=ANY, auth_token=None
    )


def test_dsh_cli_leaves_unset_options_to_the_sdk(tmp_path, monkeypatch):
    monkeypatch.delenv("DSH_HOME", raising=False)
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["dsh", "--cwd", str(tmp_path)])

    adapter = serve.call_args.args[0]
    assert adapter.model is None
    assert adapter.provider is None
    assert adapter.profile == "sdk"
    assert adapter.reasoning_effort is None
    assert adapter.max_tokens is None
    assert adapter.dsh_bin is None
    assert adapter.startup_timeout == 30
    assert adapter.get_metadata().input_modes == ["text"]


_DSH_VISION_ROUTE = ["--provider=deepseek-official", "--model=deepseek-flash"]


def test_dsh_cli_limits_image_modes_on_an_explicit_route(tmp_path):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(
            [
                "dsh",
                "--cwd",
                str(tmp_path),
                "--profile=sdk-minimal",
                *_DSH_VISION_ROUTE,
                "--image-input",
                "--image-mime-type=image/jpeg",
                "--image-mime-type",
                "IMAGE/PNG",
            ]
        )
    assert serve.call_args.args[0].get_metadata().input_modes == ["text", "image/png", "image/jpeg"]


@pytest.mark.parametrize(
    "flags",
    [
        ["--image-mime-type=image/png"],
        ["--image-input", "--provider=deepseek-official"],
        ["--image-input", "--model=deepseek-flash"],
        ["--image-input", "--provider=deepseek-official", "--model=deepseek-v4-flash"],
        ["--image-input", *_DSH_VISION_ROUTE, "--profile=custom"],
        ["--image-input", *_DSH_VISION_ROUTE, "--image-mime-type=image/*"],
    ],
)
def test_dsh_cli_reports_image_config_errors_before_serving(tmp_path, flags, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve, pytest.raises(SystemExit, match="2"):
        main(["dsh", "--cwd", str(tmp_path), *flags])
    serve.assert_not_called()
    error = capsys.readouterr().err
    assert "error:" in error and "Traceback" not in error


@pytest.mark.parametrize(
    ("flags", "modes"),
    [
        (["--file-input"], ["text", *FILE_SUFFIXES]),
        (
            ["--file-input", "--file-mime-type=text/csv", "--image-input", *_DSH_VISION_ROUTE]
            + ["--image-mime-type=image/png"],
            ["text", "image/png", "text/csv"],
        ),
    ],
)
def test_dsh_cli_file_modes(tmp_path, flags, modes):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["dsh", "--cwd", str(tmp_path), *flags])
    assert serve.call_args.args[0].get_metadata().input_modes == modes


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--file-mime-type=text/csv"], "file_mime_types requires file_input=True."),
        (["--file-input", "--file-mime-type=application/pdf"], "only supported file types."),
    ],
)
def test_dsh_cli_reports_file_config_errors_before_serving(tmp_path, flags, message, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve, pytest.raises(SystemExit, match="2"):
        main(["dsh", "--cwd", str(tmp_path), *flags])
    serve.assert_not_called()
    assert message in capsys.readouterr().err


def test_dsh_cli_output_does_not_enable_input_or_change_profile(tmp_path):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["dsh", "--cwd", str(tmp_path), "--file-output"])
    adapter = serve.call_args.args[0]
    assert adapter.profile == "sdk"
    assert adapter.get_metadata().input_modes == ["text"]
    assert adapter.get_metadata().output_modes == ["text", *OUTPUT_TYPES]


def test_dsh_cli_rejects_native_args_after_separator(tmp_path, capsys):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        with pytest.raises(SystemExit, match="2"):
            main(["dsh", "--cwd", str(tmp_path), "--", "--model", "x"])
    serve.assert_not_called()
    assert "does not accept native options after '--'" in capsys.readouterr().err


def test_dsh_cli_rejects_executable_missing_from_path(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("a2a_adapter.integrations.deepseek_harness.shutil.which", lambda n: None)
    with patch("a2a_adapter.cli.serve_agent") as serve:
        with pytest.raises(SystemExit, match="2"):
            main(["dsh", "--cwd", str(tmp_path), "--executable", "dsh"])
    serve.assert_not_called()
    assert "not found on PATH" in capsys.readouterr().err


def test_dsh_cli_fails_fast_without_the_sdk(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("a2a_adapter.cli._dsh_sdk_installed", lambda: False)
    with patch("a2a_adapter.cli.serve_agent") as serve:
        with pytest.raises(SystemExit, match="2"):
            main(["dsh", "--cwd", str(tmp_path)])
    serve.assert_not_called()
    err = capsys.readouterr().err
    # One command per installer, since upgrading never adds an extra.
    for command in [
        'uv tool install "a2a-adapter[deepseek-harness]"',
        'pipx install --force "a2a-adapter[deepseek-harness]"',
        'pip install "a2a-adapter[deepseek-harness]"',
    ]:
        assert command in err


@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_dsh_cli_rejects_invalid_max_tokens(tmp_path, value):
    with pytest.raises(SystemExit, match="2"):
        main(["dsh", "--cwd", str(tmp_path), "--max-tokens", value])


def test_cli_rejects_missing_working_directory(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        main(["pi", "--cwd", str(tmp_path / "missing")])


def test_cli_does_not_expose_hermes_in_v1():
    with pytest.raises(SystemExit, match="2"):
        main(["hermes"])


def test_cli_uses_official_claude_command_name_only():
    with pytest.raises(SystemExit, match="2"):
        main(["claude-code"])


@pytest.mark.parametrize(
    "agent, product",
    [
        ("pi", "Pi"),
        ("codex", "Codex"),
        ("claude", "Claude Code"),
        ("antigravity", "Antigravity"),
        ("omp", "omp"),
        ("openclaw", "OpenClaw"),
        ("dsh", "DeepSeek Harness"),
    ],
)
def test_cli_defaults_agent_card_to_product_and_folder(tmp_path, agent, product):
    workspace = tmp_path / "my-project"
    workspace.mkdir()

    with patch("a2a_adapter.cli.serve_agent") as serve:
        main([agent, "--cwd", str(workspace)])

    meta = serve.call_args.args[0].get_metadata()
    assert meta.name == f"{product} (my-project)"
    assert meta.description == f"{product} agent working in my-project"


def test_cli_name_and_description_override_defaults(tmp_path):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(
            ["claude", "--cwd", str(tmp_path), "--name", "Reviewer", "--description", "Reviews PRs"]
        )

    meta = serve.call_args.args[0].get_metadata()
    assert meta.name == "Reviewer"
    assert meta.description == "Reviews PRs"


@pytest.mark.parametrize(
    "agent", ["pi", "codex", "claude", "antigravity", "omp", "openclaw", "dsh"]
)
def test_cli_defaults_to_one_skill_describing_the_agent(tmp_path, agent):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main([agent, "--cwd", str(tmp_path), "--name", "Reviewer", "--description", "Reviews"])

    meta = serve.call_args.args[0].get_metadata()
    assert meta.skills == [
        {"id": agent, "name": "Reviewer", "description": "Reviews", "tags": [agent]}
    ]


def test_cli_skill_options_replace_the_default(tmp_path):
    review = {
        "id": "security-review",
        "name": "Security review",
        "description": "Reviews a diff for security issues",
        "tags": ["code-review", "security"],
        "examples": ["Review this diff"],
    }
    summary = {
        "id": "summary",
        "name": "Summary",
        "description": "Summarizes a diff",
        "tags": ["summary"],
    }
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(
            [
                "claude",
                "--cwd",
                str(tmp_path),
                "--skill",
                json.dumps(review),
                "--skill",
                json.dumps(summary),
            ]
        )

    meta = serve.call_args.args[0].get_metadata()
    assert [s["id"] for s in meta.skills] == ["security-review", "summary"]
    assert meta.skills[0] == review


def test_cli_agent_card_with_default_skill_is_spec_compliant(tmp_path, caplog):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["claude", "--cwd", str(tmp_path)])

    card = build_agent_card(serve.call_args.args[0], url="http://127.0.0.1:9000/")
    with caplog.at_level(logging.WARNING):
        data = _agent_card_json(card)

    assert data["skills"][0]["id"] == "claude"
    assert "not spec-compliant" not in caplog.text


def test_cli_agent_card_with_skill_options_is_spec_compliant(tmp_path, caplog):
    skill = {
        "id": "review",
        "name": "Review",
        "description": "Reviews a diff",
        "tags": ["code-review"],
    }
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["claude", "--cwd", str(tmp_path), "--skill", json.dumps(skill)])

    card = build_agent_card(serve.call_args.args[0], url="http://127.0.0.1:9000/")
    with caplog.at_level(logging.WARNING):
        data = _agent_card_json(card)

    assert data["skills"][0]["tags"] == ["code-review"]
    assert "not spec-compliant" not in caplog.text


@pytest.mark.parametrize(
    "value, message",
    [
        ("not json", "must be a JSON object"),
        ('["a"]', "must be a JSON object"),
        ('{"id": "x", "name": "X"}', "non-empty string 'description'"),
        ('{"id": "x", "name": "X", "description": "d"}', "needs 'tags'"),
        ('{"id": "x", "name": "X", "description": "d", "tags": []}', "needs 'tags'"),
        ('{"id": "x", "name": "X", "description": "d", "tags": "t"}', "needs 'tags'"),
        ('{"id": "x", "name": "X", "description": "d", "tags": [""]}', "needs 'tags'"),
        (
            '{"id": "x", "name": "X", "description": "d", "tags": ["t"], "examples": "e"}',
            "'examples' must be a list",
        ),
        (
            '{"id": "x", "name": "X", "description": "d", "tags": ["t"], "extra": 1}',
            "unknown keys: extra",
        ),
    ],
)
def test_cli_rejects_invalid_skill(tmp_path, capsys, value, message):
    with pytest.raises(SystemExit):
        main(["claude", "--cwd", str(tmp_path), "--skill", value])
    assert message in capsys.readouterr().err


# ── Terminal display ─────────────────────────────────────────


def _display(argv):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(argv)
    display = serve.call_args.kwargs["display"]
    assert isinstance(display, TerminalDisplay)
    return display


@pytest.mark.parametrize(
    "flags, verbosity",
    [
        ([], Verbosity.NORMAL),
        (["--quiet"], Verbosity.QUIET),
        (["-q"], Verbosity.QUIET),
        (["-v"], Verbosity.VERBOSE),
        (["--verbose"], Verbosity.VERBOSE),
        (["--debug"], Verbosity.DEBUG),
    ],
)
def test_cli_verbosity_flags(tmp_path, flags, verbosity):
    display = _display(["claude", "--cwd", str(tmp_path), *flags])
    assert display.verbosity == verbosity


@pytest.mark.parametrize("flags", [["-q", "-v"], ["--quiet", "--debug"], ["-v", "--debug"]])
def test_cli_verbosity_flags_are_exclusive(tmp_path, capsys, flags):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        with pytest.raises(SystemExit, match="2"):
            main(["claude", "--cwd", str(tmp_path), *flags])
    serve.assert_not_called()
    assert "not allowed with" in capsys.readouterr().err


def test_cli_prints_nothing_before_the_server_is_ready(tmp_path, capsys):
    with patch("a2a_adapter.cli.serve_agent"):
        main(["claude", "--cwd", str(tmp_path)])
    assert capsys.readouterr().out == ""


def test_cli_log_level_still_reaches_uvicorn(tmp_path):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(["claude", "--cwd", str(tmp_path), "--log-level", "info"])
    assert serve.call_args.kwargs["log_level"] == "info"


@pytest.mark.parametrize(
    "argv, command",
    [
        (
            ["claude", "--executable", "/opt/claude", "--", "--model", "opus"],
            "/opt/claude --model opus",
        ),
        (["codex"], "codex"),
        (["antigravity", "--", "--model", "m"], "agy --model m"),
        (["openclaw", "--", "--verbose"], "openclaw --verbose"),
    ],
)
def test_cli_backend_shows_executable_and_native_args(tmp_path, argv, command):
    display = _display([argv[0], "--cwd", str(tmp_path), "--timeout", "90", *argv[1:]])
    assert display.backend.command == command
    assert display.backend.cwd == str(tmp_path.resolve())
    assert display.backend.timeout == 90


def test_cli_backend_for_pi_uses_the_pi_command(tmp_path, monkeypatch):
    monkeypatch.setenv("A2A_PI_COMMAND", "npx tsx /opt/pi/cli.ts")
    display = _display(["pi", "--cwd", str(tmp_path), "--", "--thinking", "high"])
    assert display.backend.command == "npx tsx /opt/pi/cli.ts --thinking high"


def test_cli_backend_for_omp_uses_the_omp_command(tmp_path, monkeypatch):
    monkeypatch.setenv("A2A_OMP_COMMAND", "bun /opt/omp/cli.ts")
    display = _display(["omp", "--cwd", str(tmp_path), "--", "--thinking", "high"])
    assert display.backend.command == "bun /opt/omp/cli.ts --thinking high"


def test_cli_backend_for_dsh_names_the_binary_and_profile(tmp_path, monkeypatch):
    monkeypatch.setattr("a2a_adapter.cli.resolve_dsh_bin", lambda value: "/opt/bin/dsh")
    display = _display(["dsh", "--cwd", str(tmp_path), "--model", "m1"])
    assert display.backend.command == "/opt/bin/dsh · profile sdk · model m1"


# ── --auth-token (Fix 4) ─────────────────────────────────────


def _serve_kwargs(argv):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        main(argv)
    return serve.call_args.kwargs


def test_cli_auth_token_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("A2A_AUTH_TOKEN", raising=False)
    kwargs = _serve_kwargs(["claude", "--cwd", str(tmp_path), "--auth-token", "flag-token"])
    assert kwargs["auth_token"] == "flag-token"


def test_cli_auth_token_env(tmp_path, monkeypatch):
    monkeypatch.setenv("A2A_AUTH_TOKEN", "  env-token \n")
    assert _serve_kwargs(["claude", "--cwd", str(tmp_path)])["auth_token"] == "env-token"


def test_cli_no_auth_token_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("A2A_AUTH_TOKEN", raising=False)
    assert _serve_kwargs(["claude", "--cwd", str(tmp_path)])["auth_token"] is None


@pytest.mark.parametrize("value", ["", "   ", "\t"])
def test_cli_empty_or_whitespace_env_token_is_unset(tmp_path, monkeypatch, value):
    monkeypatch.setenv("A2A_AUTH_TOKEN", value)
    assert _serve_kwargs(["claude", "--cwd", str(tmp_path)])["auth_token"] is None


def test_cli_auth_token_flag_beats_env(tmp_path, monkeypatch):
    monkeypatch.setenv("A2A_AUTH_TOKEN", "env-token")
    kwargs = _serve_kwargs(["codex", "--cwd", str(tmp_path), "--auth-token", "flag-token"])
    assert kwargs["auth_token"] == "flag-token"


@pytest.mark.parametrize("value", ["", "  "])
def test_cli_rejects_empty_auth_token_flag(tmp_path, capsys, value):
    with patch("a2a_adapter.cli.serve_agent") as serve:
        with pytest.raises(SystemExit) as exit_info:
            main(["claude", "--cwd", str(tmp_path), "--auth-token", value])
    assert exit_info.value.code == 2
    serve.assert_not_called()
    assert "auth-token" in capsys.readouterr().err


def test_cli_removes_token_from_environ(tmp_path, monkeypatch):
    import os

    monkeypatch.setenv("A2A_AUTH_TOKEN", "env-token")
    _serve_kwargs(["claude", "--cwd", str(tmp_path)])
    assert "A2A_AUTH_TOKEN" not in os.environ


def test_cli_auth_token_flag_is_stripped(tmp_path):
    kwargs = _serve_kwargs(["claude", "--cwd", str(tmp_path), "--auth-token", " tok\n"])
    assert kwargs["auth_token"] == "tok"


@pytest.mark.parametrize("source", ["flag", "env"])
def test_cli_rejects_non_ascii_token_as_usage_error(tmp_path, monkeypatch, capsys, source):
    argv = ["claude", "--cwd", str(tmp_path)]
    if source == "flag":
        argv += ["--auth-token", "tök"]
    else:
        monkeypatch.setenv("A2A_AUTH_TOKEN", "tök")
    with patch("a2a_adapter.cli.serve_agent") as serve:
        with pytest.raises(SystemExit) as exit_info:
            main(argv)
    assert exit_info.value.code == 2
    serve.assert_not_called()
    assert "printable ASCII" in capsys.readouterr().err


def test_cli_push_flags_left_to_the_sdk_by_default(tmp_path):
    kwargs = _serve_kwargs(["claude", "--cwd", str(tmp_path)])
    assert "push_notifications" not in kwargs
    assert "allow_private_push_urls" not in kwargs


@pytest.mark.parametrize(
    "flags, expected",
    [
        (["--push-notifications"], {"push_notifications": True}),
        (["--no-push-notifications"], {"push_notifications": False}),
        (
            ["--push-notifications", "--allow-private-push-urls"],
            {"push_notifications": True, "allow_private_push_urls": True},
        ),
        (
            ["--push-notifications", "--no-allow-private-push-urls"],
            {"push_notifications": True, "allow_private_push_urls": False},
        ),
    ],
)
def test_cli_push_flags_reach_serve_agent(tmp_path, flags, expected):
    kwargs = _serve_kwargs(["claude", "--cwd", str(tmp_path), *flags])
    for key in ("push_notifications", "allow_private_push_urls"):
        assert kwargs.get(key) == expected.get(key), key


@pytest.mark.parametrize("push", [[], ["--no-push-notifications"]])
def test_cli_allow_private_without_push_warns_and_is_ignored(tmp_path, capsys, push):
    kwargs = _serve_kwargs(["claude", "--cwd", str(tmp_path), *push, "--allow-private-push-urls"])
    assert "allow_private_push_urls" not in kwargs
    assert "--allow-private-push-urls" in capsys.readouterr().err


def test_cli_expose_error_details_is_left_out_by_default(tmp_path):
    assert "expose_error_details" not in _serve_kwargs(["claude", "--cwd", str(tmp_path)])


def test_cli_expose_error_details_flag(tmp_path):
    kwargs = _serve_kwargs(["claude", "--cwd", str(tmp_path), "--expose-error-details"])
    assert kwargs["expose_error_details"] is True


def test_cli_adapters_reject_option_terminator_in_cli_args(tmp_path):
    bad_args = ["--model", "example", "--"]
    cwd = str(tmp_path)
    for build in (
        lambda: PiAdapter(working_dir=cwd, cli_args=bad_args),
        lambda: PiRpcProcess(
            command=["pi"],
            cli_args=bad_args,
            working_dir=cwd,
            session_id="s1",
            session_dir=cwd,
        ),
        lambda: OmpAdapter(working_dir=cwd, cli_args=bad_args),
        lambda: OmpRpcProcess(
            command=["omp"],
            cli_args=bad_args,
            working_dir=cwd,
            session_dir=cwd,
        ),
        lambda: CodexAdapter(working_dir=cwd, cli_args=bad_args),
        lambda: ClaudeCodeAdapter(working_dir=cwd, cli_args=bad_args),
        lambda: AntigravityAdapter(working_dir=cwd, cli_args=bad_args),
        lambda: OpenClawAdapter(working_directory=cwd, cli_args=bad_args),
    ):
        with pytest.raises(ValueError, match="'--'"):
            build()
