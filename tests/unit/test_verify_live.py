"""Offline checks for the manual release driver. Never launch a server or agent."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from a2a_adapter import cli

DRIVER = Path(__file__).resolve().parents[2] / ".claude/skills/verify-live/verify_live.py"


@pytest.fixture
def live(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("verify_live", DRIVER)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected process"))
    monkeypatch.delenv("CI", raising=False)
    return module


def make_run(live, agent, *args):
    profile = live.PROFILES[agent]
    options = live.parse_args([agent, "9138", *args])
    with patch.object(subprocess, "run"):  # git init
        return live.Run(options, profile, f"/bin/{profile.binary}")


def adapter_for(run, label, **options):
    command = run.server(label, **options).command
    with patch.dict(os.environ, run.env(), clear=True), patch.object(cli, "serve_agent") as serve:
        cli.main(command[3:])
    return serve.call_args.args[0]


def test_omp_uses_server_model_and_reopens_only_the_main_session(live):
    run = make_run(live, "omp", "--model", "vendor/name", "--", "--thinking", "high")
    main = adapter_for(run, "main")
    assert main.model == "vendor/name"
    assert main.cli_args == ["--thinking", "high"]
    assert run.context("send") == run.context("session") == run.context("cancel")
    assert Path(main.session_dir).is_relative_to(run.dir)
    assert adapter_for(run, "restart").session_dir == main.session_dir
    bad = adapter_for(run, "error-model", model="invalid")
    assert bad.model == "invalid"
    assert bad.session_dir != main.session_dir


def test_agy_forwards_native_model_without_inherited_permission_bypass(live, monkeypatch):
    monkeypatch.setenv("A2A_ANTIGRAVITY_SKIP_PERMISSIONS", "1")
    run = make_run(live, "antigravity", "--model", "gemini", "--", "--mode", "plan")
    agent = adapter_for(run, "main")
    assert agent.agy_path == "/bin/agy"
    assert not agent.skip_permissions
    assert agent.cli_args == ["--model", "gemini", "--mode", "plan"]
    assert run.context("session") != run.context("cancel")
    assert Path(run.env()["XDG_STATE_HOME"]).is_relative_to(run.dir)


def test_agy_prompt_does_not_count_as_running_the_tool(live, monkeypatch):
    marker = "712.3049"
    agent = live.Proc(101, 100, 101, f"agy --print=run sleep {marker}")
    detached = live.Proc(103, 1, 103, f"/bin/sleep {marker}")
    unrelated = live.Proc(104, 1, 104, f"sleep {marker}1")
    monkeypatch.setattr(live, "ps_table", lambda: [agent, detached, unrelated])
    assert live.marker_procs(marker) == [detached]


@pytest.mark.parametrize("agent", ["omp", "openclaw"])
def test_the_agent_is_asked_to_run_a_script_that_becomes_the_sleep(live, agent):
    run = make_run(live, agent)
    script = run.workspace / "job.sh"
    for _ in range(2):  # cancel, then timeout: each has its own duration
        marker = run.marker()
        assert script.read_text() == f"#!/bin/sh\nexec sleep {marker}\n"
        assert os.access(script, os.X_OK)
    # OpenClaw's shell may not start in the workspace.
    named = str(script) if agent == "openclaw" else "./job.sh"
    assert f"run {named} in" in run.job_prompt()


def test_claude_may_run_only_the_job_script(live):
    agent = adapter_for(make_run(live, "claude"), "main")
    assert agent.cli_args == ["--allowedTools=Bash(./job.sh:*)"]


def test_version_probe_and_dsh_server_use_the_same_fresh_home(live, monkeypatch):
    monkeypatch.setenv("DSH_HOME", "/owner/home")
    run = make_run(live, "dsh")
    with patch.object(subprocess, "run") as probe:
        probe.return_value = subprocess.CompletedProcess([], 0, "notice\ndsh 1.2.3", "")
        assert live.cli_version(run) == "dsh 1.2.3"
        home = probe.call_args.kwargs["env"]["DSH_HOME"]
        assert home == run.env()["DSH_HOME"]
        assert Path(home).is_relative_to(run.dir)
        probe.return_value = subprocess.CompletedProcess([], 1, "", "failed to load 3.2")
        assert "unknown" in live.cli_version(run)


@pytest.mark.parametrize(
    "args",
    [
        ["omp", "--only", ""],
        ["omp", "--", "--model=vendor/name"],
        ["openclaw", "--model", "unsupported"],
        ["dsh", "--", "--flag"],
    ],
)
def test_invalid_selection_cannot_start_a_paid_run(live, args):
    with patch.object(live.shutil, "which", side_effect=AssertionError("unexpected lookup")):
        assert live.main(args) == 2


def test_ci_refuses_even_an_explicit_target(live, monkeypatch):
    monkeypatch.setenv("CI", "true")
    with patch.object(live.shutil, "which", side_effect=AssertionError("unexpected lookup")):
        assert live.main(["antigravity"]) == 2


def test_release_report_preserves_versions_and_masks_failure_evidence(live, capsys):
    run = make_run(live, "omp", "--", "--config", "private-overlay.yml")
    failure = live.failed("send", "reply", "token=test-value", "Bearer test-secret")
    assert live.report(run, "omp 19.4.2", [failure]) == 1
    text = (run.logs / "report.json").read_text()
    summary = json.loads(text)
    assert summary["versions"]["cli"] == "omp 19.4.2"
    assert summary["release"] == "FAIL"
    assert summary["results"][0]["expected"] == "reply"
    output = text + capsys.readouterr().out
    for value in ("test-value", "test-secret", "private-overlay.yml"):
        assert value not in output


async def test_card_only_is_not_a_release_pass(live):
    run = make_run(live, "omp", "--only", "card")
    with (
        patch.object(live.Server, "__aenter__"),
        patch.object(live.Server, "stop"),
        patch.object(live, "check_card", return_value=live.passed("card", "ok")),
    ):
        results = await live.run_checks(run, {"card"})
    assert live.report(run, "omp 19.4.2", results) == 0
    summary = json.loads((run.logs / "report.json").read_text())
    assert summary["release"] == "INCOMPLETE"
    assert any("--only" in reason for reason in summary["gaps"])
