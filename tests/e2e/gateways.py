"""Real HTTP servers with only the OpenClaw and DeepSeek boundaries replaced."""

import argparse
import sys
from pathlib import Path

import httpx

from .contracts import (
    expect_card,
    expect_failure,
    expect_parts,
    expect_reply,
    expect_stream,
    expect_user_error,
)
from .harness import (
    Server,
    Workspace,
    call,
    cancel_mid_run,
    cancel_mid_stream,
    check,
    cli_args,
    client_for,
    expect,
    send,
)

# The media URLs the fake OpenClaw (fake_gateway.MEDIA_OUTPUTS) replies with.
PNG = "https://cdn.example.com/chart.png"
PDF = "https://cdn.example.com/report.pdf"


def _executable(ws: Workspace, agent: str) -> Path:
    return ws.wrapper(
        f"fake-{agent}", [sys.executable, "-m", "tests.e2e.fake_gateway", str(ws.cwd)]
    )


async def _sessions(client: httpx.AsyncClient) -> None:
    # A lossy normalization of the context ID would expose the first prompt to the second.
    await expect_reply(client, "--help\n你好", "previous: none\n\n--help\n你好", context_id="Team")
    await expect_reply(client, "other", "previous: none\n\nother", context_id="team")
    await expect_reply(client, "next", "previous: --help\n你好\n\nnext", context_id="Team")


async def _expect_media(
    client: httpx.AsyncClient,
    prompt: str,
    expected: list[dict],
    accepted_output_modes: list[str] | None = None,
) -> None:
    # The SendMessage reply and the stored task (GetTask) carry the same parts.
    task = await send(client, prompt, accepted_output_modes=accepted_output_modes)
    stored = await call(client, "GetTask", {"id": task["id"]})
    for result in (task, stored):
        state = result["status"]["state"]
        expect(state == "TASK_STATE_COMPLETED", f"state {result['status']}")
        expect_parts(result, expected)


async def _expect_stored_failure(client: httpx.AsyncClient, task: dict) -> None:
    stored = await call(client, "GetTask", {"id": task["id"]})
    expect(stored["status"]["state"] == "TASK_STATE_FAILED", f"stored {stored['status']}")
    expect(not stored.get("artifacts"), f"stored artifacts {stored.get('artifacts')}")


async def scenario_openclaw(ws: Workspace) -> None:
    def args(*extra: str) -> list[str]:
        return cli_args(
            "openclaw",
            ws,
            "--session-id",
            "verify",
            "--agent-id",
            "reviewer",
            "--thinking",
            "medium",
            *extra,
            executable=_executable(ws, "openclaw"),
        )

    async with Server(ws, args()) as server, client_for(server) as client:
        async with check("openclaw: JSON payloads preserve prompt and separate sessions"):
            modes = (await expect_card(client, streaming=False))["defaultOutputModes"]
            expect(modes == ["text"], f"output modes {modes}")
            await _sessions(client)
        async with check("openclaw: media is not returned unless --media-output is set"):
            expect_parts(await send(client, "media-mixed"), [{"text": "chart:\n\ndone"}])
        async with check("openclaw: an error in a successful exit overrides visible payloads"):
            await expect_failure(client, "fail")
        async with check("openclaw: cancel stops the CLI and its child"):
            await cancel_mid_run(ws, client, "hang", tag="openclaw-cancel")

    png = {"url": PNG, "mediaType": "image/png"}
    async with Server(ws, args("--media-output")) as server, client_for(server) as client:
        async with check("openclaw: --media-output lists media types in the card"):
            modes = (await expect_card(client, streaming=False))["defaultOutputModes"]
            expect(modes[0] == "text" and "image/png" in modes, f"output modes {modes}")
        async with check("openclaw: media URLs keep payload order and are sent once"):
            await _expect_media(
                client,
                "media-mixed",
                [
                    {"text": "chart:"},
                    png,
                    {"url": PDF, "mediaType": "application/pdf"},
                    {"text": "done"},
                ],
            )
            await _expect_media(client, "media-only", [png])
        async with check("openclaw: local media paths are never sent to the client"):
            await _expect_media(client, "media-local-with-text", [{"text": "saved"}])
            failed = await expect_user_error(
                client,
                "media-local-only",
                "OpenClaw returned media that A2A clients cannot access.",
            )
            await _expect_stored_failure(client, failed)
        async with check("openclaw: a reported error outranks media"):
            await _expect_stored_failure(client, await expect_failure(client, "media-fail"))
        async with check("openclaw: media outside acceptedOutputModes is not sent"):
            text_only = [{"text": "chart:"}, {"text": "done"}]
            await _expect_media(client, "media-mixed", text_only, ["text/plain"])
            await _expect_media(
                client, "media-mixed", [{"text": "chart:"}, png, {"text": "done"}], ["image/*"]
            )
            failed = await expect_user_error(
                client,
                "media-only",
                "The agent's response has no parts in the accepted output modes.",
                accepted_output_modes=["text"],
            )
            await _expect_stored_failure(client, failed)


def dsh_env() -> dict[str, str]:
    # Only the dsh server can import the fake package; exercise the real CLI preflight too.
    return {
        "PYTHONPATH": str(Path(__file__).parent / "fake_sdk"),
        "PYTHONSAFEPATH": "1",
        "DEEPSEEK_API_KEY": "",
    }


async def scenario_dsh(ws: Workspace) -> None:
    args = cli_args("dsh", ws, "--dsh-home", str(ws.root / "sdk-home"))
    async with Server(ws, args, dsh_env()) as server, client_for(server) as client:
        async with check("dsh: final response without notifications and isolated sessions"):
            await expect_card(client, streaming=True)
            await _sessions(client)
        async with check("dsh: stream only this session's assistant messages in order"):
            await expect_stream(client, "stream", "checking\n\nready")
        async with check("dsh: a failed turn with no answer is sanitized"):
            await expect_failure(client, "fail")
        async with check("dsh: cancel closes the runtime; next turn resumes on a new one"):
            await expect_reply(client, "before", "previous: none\n\nbefore", context_id="resume")
            await cancel_mid_stream(ws, client, "hang", context_id="resume")
            await expect_reply(client, "after", "resumed: before\n\nafter", context_id="resume")


async def scenario_dsh_headless(ws: Workspace) -> None:
    args = ["-m", "tests.e2e.gateways", str(ws.cwd), str(_executable(ws, "dsh-headless"))]
    async with Server(ws, args, {"DEEPSEEK_API_KEY": ""}) as server, client_for(server) as client:
        async with check("dsh-headless: fresh stdin task even in the same context"):
            await expect_card(client, streaming=False)
            first = await expect_reply(client, "--help\n你好", "headless: --help\n你好")
            await expect_reply(client, "next", "headless: next", context_id=first["contextId"])
        async with check("dsh-headless: partial output on error and empty success both fail"):
            await expect_failure(client, "fail")
            await expect_failure(client, "empty")
        async with check("dsh-headless: cancel stops the CLI and its child"):
            await cancel_mid_run(ws, client, "hang", tag="dsh-headless-cancel")


if __name__ == "__main__":
    # Headless is a Python adapter, not an a2a-adapter CLI subcommand.
    from a2a_adapter import DeepSeekHarnessHeadlessAdapter, serve_agent

    parser = argparse.ArgumentParser()
    parser.add_argument("cwd")
    parser.add_argument("executable")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--name", required=True)
    options = parser.parse_args()
    adapter = DeepSeekHarnessHeadlessAdapter(
        working_dir=options.cwd,
        dsh_path=options.executable,
        dsh_home=str(Path(options.cwd) / "headless-home"),
        name=options.name,
    )
    serve_agent(adapter, host="127.0.0.1", port=options.port, log_level="warning")
