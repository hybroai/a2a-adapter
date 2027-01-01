"""Offline native image checks. Run with uv run --extra images python -m tests.image_runtime."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import signal
from io import BytesIO
from pathlib import Path

from PIL import Image, PngImagePlugin

from .e2e.contracts import expect_card, expect_reply, expect_stream, raw_part
from .e2e.cli_lifecycle import agy_executable, rpc_executable
from .e2e.gateways import dsh_env, gateway_executable
from .e2e.hermes import folders, hermes_server, stop_mid_stream
from .e2e.harness import (
    Server,
    Workspace,
    artifact_text,
    cancel_mid_run,
    cancel_mid_stream,
    check,
    cli_args,
    client_for,
    expect,
    final_status,
    send,
    status_text,
    stream,
)
from .e2e.runtime import (
    AGENT_TIMEOUT,
    PDF_MARKER,
    SECRET_STDERR,
    pdf_part,
    run_scenarios,
    session_of,
)
from .omp_fake import FakeOmp

PNG_MARKER = "private-png-metadata-7e8852"


def _image(fmt: str, color: str) -> tuple[dict, list[str]]:
    """Build the A2A part and the digest expected at the native boundary."""
    buffer = BytesIO()
    with Image.new("RGB", (3, 2), color) as image:
        if fmt == "PNG":
            info = PngImagePlugin.PngInfo()
            info.add_text("Comment", PNG_MARKER)
            image.save(buffer, fmt, pnginfo=info)
        else:
            image.save(buffer, fmt)
    data = buffer.getvalue()
    mime = f"image/{fmt.lower()}"
    return raw_part(data, mime), ["image", mime, hashlib.sha256(data).hexdigest()]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _text_block(text: str) -> list[str]:
    return ["text", _digest(text)]


def _take_inputs(log: Path) -> list[dict]:
    received = [json.loads(line) for line in log.read_text().splitlines()]
    log.write_text("")
    return received


def _expect_inputs(log: Path, *expected: dict) -> None:
    """Compare every native attempt since the last check, including stale resumes."""
    received = _take_inputs(log)
    expect(received == list(expected), f"unexpected prompt digests or resume state: {received}")


async def scenario_claude(ws: Workspace) -> None:
    png, png_block = _image("PNG", "gold")
    jpeg, jpeg_block = _image("JPEG", "blue")
    gif, gif_block = _image("GIF", "red")
    webp, webp_block = _image("WEBP", "green")
    log = ws.fake_state / "claude-input.jsonl"
    log.touch()
    env = {"FAKE_CLAUDE_INPUT_LOG": str(log)}
    args = cli_args("claude", ws, "--image-input", "--expose-error-details", debug=True)
    async with Server(ws, args, env) as server, client_for(server) as client:
        async with check("claude: image opt-in advertises four static formats and text output"):
            card = await expect_card(client, streaming=True)
            modes = ["text", "image/png", "image/jpeg", "image/webp", "image/gif"]
            expect(card["defaultInputModes"] == modes, "wrong input modes")
            expect(card["defaultOutputModes"] == ["text"], "image input changed output modes")

        async with check("claude: ordered text and images, pure-image SSE resume, then plain text"):
            a, b = 'A\n"景"', "B\tend"
            first = await send(client, [{"text": a}, png, {"text": b}, jpeg])
            expect(first["status"]["state"] == "TASK_STATE_COMPLETED", "first image turn failed")
            session = session_of(artifact_text(first))
            context = first["contextId"]
            blocks = [_text_block(a), png_block, _text_block(b), jpeg_block]
            _expect_inputs(log, {"resume": None, "blocks": blocks})

            await expect_stream(
                client,
                [gif],
                f"echo=received session={session} turn=2 auth_env=absent",
                context_id=context,
            )
            _expect_inputs(log, {"resume": session, "blocks": [gif_block]})
            text = "after images"
            await expect_reply(
                client,
                text,
                f"echo=received session={session} turn=3 auth_env=absent",
                context_id=context,
            )
            _expect_inputs(log, {"resume": session, "stdin": _digest(text)})

        async with check("claude: stale image resume retries once with identical bytes"):
            first = await send(client, "start")
            session = session_of(artifact_text(first))
            _expect_inputs(log, {"resume": None, "stdin": _digest("start")})
            (ws.fake_state / "sessions" / session).unlink()
            fresh = await send(client, [webp], context_id=first["contextId"])
            expect(fresh["status"]["state"] == "TASK_STATE_COMPLETED", "stale retry failed")
            expect(session_of(artifact_text(fresh)) != session, "did not start a new session")
            _expect_inputs(
                log,
                {"resume": session, "blocks": [webp_block]},
                {"resume": None, "blocks": [webp_block]},
            )

        async with check("claude: cancel an image stream and reap the process group"):
            tag = "image-cancel"
            control = f"mode:child tag:{tag}"
            await cancel_mid_stream(ws, client, [{"text": control}, png], tag=tag)
            _expect_inputs(log, {"resume": None, "blocks": [_text_block(control), png_block]})

        async with check("claude: failed image turn never exposes agent stderr or retries"):
            failed = await send(client, [{"text": "mode:crash"}, png])
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", "crash reported as success")
            error = status_text(failed["status"])
            expect(SECRET_STDERR not in error and png["raw"] not in error, "unsafe error details")
            _expect_inputs(log, {"resume": None, "blocks": [_text_block("mode:crash"), png_block]})

    restricted = [*args, "--image-mime-type", "image/png"]
    async with Server(ws, restricted, env) as limited, client_for(limited) as client:
        async with check("claude: MIME restriction applies to both Agent Card and execution"):
            card = await expect_card(client, streaming=True)
            expect(card["defaultInputModes"] == ["text", "image/png"], "wrong restricted modes")
            accepted = await send(client, [png])
            expect(accepted["status"]["state"] == "TASK_STATE_COMPLETED", "allowed PNG rejected")
            _expect_inputs(log, {"resume": None, "blocks": [png_block]})

        async with check("claude: reject the entire invalid turn before invoking the CLI"):
            url = f"{limited.url}/must-not-download"
            invalid = [
                jpeg,
                raw_part(b"", "image/png"),
                {"raw": png["raw"]},
                raw_part(b"not a PNG", "image/png"),
                raw_part(b"%PDF-1.4", "application/pdf"),
                {"url": url, "mediaType": "image/png"},
                {"data": {"unrelated": True}},
            ]
            for part in invalid:
                rejected = await send(client, [{"text": "do not run"}, png, part])
                expect(rejected["status"]["state"] == "TASK_STATE_FAILED", "invalid part accepted")
                error = status_text(rejected["status"])
                expect(bool(error) and url not in error and png["raw"] not in error, "unsafe error")
            _expect_inputs(log)

    async with Server(ws, [*args, "--file-input"], env) as mixed, client_for(mixed) as client:
        async with check("claude: text, images and PDFs in one message keep their order"):
            pdf, pdf_block = pdf_part()
            card = await expect_card(client, streaming=True)
            expect(
                card["defaultInputModes"][: len(modes) + 1] == [*modes, "application/pdf"],
                "wrong mixed modes",
            )
            task = await send(client, [pdf, {"text": "compare"}, png, pdf])
            expect(task["status"]["state"] == "TASK_STATE_COMPLETED", "mixed turn failed")
            blocks = [pdf_block, _text_block("compare"), png_block, pdf_block]
            _expect_inputs(log, {"resume": None, "blocks": blocks})

    async with check("claude: debug and subprocess logs contain no file data or stderr"):
        markers = [PNG_MARKER, SECRET_STDERR, png["raw"][56:88], jpeg["raw"][:40]]
        markers += [PDF_MARKER, pdf["raw"][16:48]]
        for path in (server.log_path, limited.log_path, mixed.log_path):
            output = path.read_text(errors="replace")
            expect(bool(output), "no server output captured")
            for marker in markers:
                expect(marker not in output, "sensitive data in server output")


def _prompt_images(frame: dict) -> list[tuple[str, str]]:
    return [
        (item["mimeType"], hashlib.sha256(base64.b64decode(item["data"])).hexdigest())
        for item in frame.get("images", [])
    ]


def _pi_image_scenario() -> dict:
    settled = {"frame": {"type": "agent_settled"}}
    two_images = {
        "frame": {
            "type": "message_start",
            "message": {
                "role": "user",
                "content": [{"type": "image"}, {"type": "image"}],
            },
        }
    }
    one_image = {
        "frame": {
            "type": "message_start",
            "message": {"role": "user", "content": [{"type": "image"}]},
        }
    }
    return {
        "startup": {"no_ready": True},
        "prompts": {
            "inspect": [
                {"reply": {"data": {"disposition": "started"}}},
                {"stderr": SECRET_STDERR},
                two_images,
                {"delta": "seen"},
                settled,
            ],
            "": [
                {"reply": {"data": {"disposition": "started"}}},
                one_image,
                {"delta": "seen"},
                settled,
            ],
            "*": [{"reply": {}}, {"delta": "plain"}, settled],
        },
        "on_abort": [{"abort_reply": {}}, settled],
    }


async def scenario_pi(ws: Workspace) -> None:
    """Pi 1.10.0 JSONL fixture: ack disposition, user-image confirmation and stderr drain."""
    fake = FakeOmp(ws.root / "pi-image", _pi_image_scenario())
    args = cli_args(
        "pi",
        ws,
        "--image-input",
        "--session-id",
        "fake-session",
        "--session-dir",
        str(ws.root / "pi-image-sessions"),
        "--",
        "--no-extensions",
        executable=rpc_executable(ws, fake),
        debug=True,
    )
    png, png_part = _image("PNG", "gold")
    jpeg, jpeg_part = _image("JPEG", "blue")
    gif, gif_part = _image("GIF", "red")
    async with Server(ws, args, fake.env) as server, client_for(server) as client:
        async with check("pi: image opt-in, ordered payloads, pure image and plain text"):
            card = await expect_card(client, streaming=True)
            modes = ["text", "image/png", "image/jpeg", "image/webp", "image/gif"]
            expect(card["defaultInputModes"] == modes, "wrong Pi input modes")
            first = await send(client, [{"text": "inspect"}, png, jpeg])
            expect(first["status"]["state"] == "TASK_STATE_COMPLETED", "Pi image turn failed")
            prompt = fake.received("prompt")[-1]
            expect(prompt["message"] == "inspect", "Pi lost the joined message text")
            expect(
                _prompt_images(prompt) == [tuple(png_part[1:]), tuple(jpeg_part[1:])],
                "Pi image bytes or order changed",
            )
            await send(client, [gif], context_id=first["contextId"])
            prompt = fake.received("prompt")[-1]
            expect(
                prompt["message"] == "" and _prompt_images(prompt) == [tuple(gif_part[1:])],
                "Pi pure image failed",
            )
            await expect_reply(client, "plain", "plain", context_id=first["contextId"])
            expect("images" not in fake.received("prompt")[-1], "Pi reused old images")

        async with check("pi: invalid image does not invoke RPC or download a URL"):
            count = len(fake.received("prompt"))
            rejected = await send(
                client,
                [{"text": "do not run"}, png, raw_part(b"not an image", "image/png")],
            )
            expect(rejected["status"]["state"] == "TASK_STATE_FAILED", "invalid Pi image accepted")
            expect(len(fake.received("prompt")) == count, "invalid Pi turn reached the process")

    async with check("pi: debug and stderr logs contain no image data"):
        for marker in (PNG_MARKER, SECRET_STDERR, png["raw"][56:88]):
            expect(
                marker not in server.log_path.read_text(errors="replace"),
                "sensitive Pi data in log",
            )


async def scenario_omp(ws: Workspace) -> None:
    """omp 19.4.1/19.6.1 RPC v1 fixture: the shared image block and plain-text isolation."""
    actions = [
        {"stderr": SECRET_STDERR},
        {"reply": {}},
        {"delta": "seen"},
        {"result": {"status": "completed"}},
        {"settled": True},
    ]
    fake = FakeOmp(
        ws.root / "omp-image",
        {
            "prompts": {
                "inspect": actions,
                "": [
                    {"reply": {}},
                    {"delta": "seen"},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ],
                "*": [
                    {"reply": {}},
                    {"delta": "plain"},
                    {"result": {"status": "completed"}},
                    {"settled": True},
                ],
            }
        },
    )
    args = cli_args(
        "omp",
        ws,
        "--image-input",
        "--session-dir",
        str(ws.root / "omp-image-sessions"),
        "--",
        "--no-extensions",
        executable=rpc_executable(ws, fake),
        debug=True,
    )
    png, png_part = _image("PNG", "gold")
    jpeg, jpeg_part = _image("JPEG", "blue")
    gif, gif_part = _image("GIF", "red")
    async with Server(ws, args, fake.env) as server, client_for(server) as client:
        async with check("omp: image opt-in, shared image blocks, pure image and plain text"):
            card = await expect_card(client, streaming=True)
            modes = ["text", "image/png", "image/jpeg", "image/webp", "image/gif"]
            expect(card["defaultInputModes"] == modes, "wrong omp input modes")
            first = await send(client, [{"text": "inspect"}, png, jpeg])
            expect(first["status"]["state"] == "TASK_STATE_COMPLETED", "omp image turn failed")
            prompt = fake.received("prompt")[-1]
            expect(prompt["message"] == "inspect", "omp lost the joined message text")
            expect(
                _prompt_images(prompt) == [tuple(png_part[1:]), tuple(jpeg_part[1:])],
                "omp image bytes or order changed",
            )
            await send(client, [gif], context_id=first["contextId"])
            prompt = fake.received("prompt")[-1]
            expect(
                prompt["message"] == "" and _prompt_images(prompt) == [tuple(gif_part[1:])],
                "omp pure image failed",
            )
            await expect_reply(client, "plain", "plain", context_id=first["contextId"])
            expect("images" not in fake.received("prompt")[-1], "omp reused old images")

        async with check("omp: invalid image does not reach RPC"):
            count = len(fake.received("prompt"))
            rejected = await send(client, [{"text": "do not run"}, raw_part(b"bad", "image/png")])
            expect(rejected["status"]["state"] == "TASK_STATE_FAILED", "invalid omp image accepted")
            expect(len(fake.received("prompt")) == count, "invalid omp turn reached the process")

    async with check("omp: debug and stderr logs contain no image data"):
        for marker in (PNG_MARKER, SECRET_STDERR, png["raw"][56:88]):
            expect(
                marker not in server.log_path.read_text(errors="replace"),
                "sensitive omp data in log",
            )


async def scenario_dsh(ws: Workspace) -> None:
    """Exercise the CLI and real A2A bridge up to the synchronous SDK boundary."""
    png, png_block = _image("PNG", "gold")
    jpeg, jpeg_block = _image("JPEG", "blue")
    markers = (PNG_MARKER, "private-dsh-error", png["raw"][56:88], jpeg["raw"][:40])
    log = ws.fake_state / "dsh-input.jsonl"
    log.touch()
    env = {**dsh_env(), "FAKE_DSH_INPUT_LOG": str(log)}
    args = cli_args(
        "dsh",
        ws,
        "--dsh-home",
        str(ws.root / "sdk-home"),
        "--provider=deepseek-official",
        "--model=deepseek-flash",
        "--image-input",
        "--expose-error-details",
        debug=True,
    )
    async with Server(ws, args, env) as server, client_for(server) as client:
        async with check("dsh: SDK image input advertises static formats and text output"):
            card = await expect_card(client, streaming=True)
            modes = ["text", "image/png", "image/jpeg", "image/webp", "image/gif"]
            expect(card["defaultInputModes"] == modes, "wrong input modes")
            expect(card["defaultOutputModes"] == ["text"], "image input changed output modes")

        async with check("dsh: preserve interleaved text and image bytes on SendMessage"):
            a, b = 'A\n"景"', "B\tend"
            await expect_reply(
                client,
                [{"text": a}, png, {"text": b}, jpeg],
                "ready",
                context_id="images",
            )
            blocks = [_text_block(a), png_block, _text_block(b), jpeg_block]
            _expect_inputs(log, {"resume": False, "blocks": blocks})

        async with check("dsh: cancel after a delta, resume with only an image, then send text"):
            await cancel_mid_stream(ws, client, [{"text": "hang"}, png], context_id="images")
            _expect_inputs(log, {"resume": False, "blocks": [_text_block("hang"), png_block]})
            await expect_stream(client, [jpeg], "ready", context_id="images")
            _expect_inputs(log, {"resume": True, "blocks": [jpeg_block]})
            await expect_reply(client, "plain", "resumed: stream\n\nplain", context_id="images")
            _expect_inputs(log, {"resume": True, "text": _digest("plain")})

        async with check("dsh: invalid second attachment rejects the whole prompt before run"):
            url = f"{server.url}/must-not-download"
            for part in (raw_part(b"bad", "image/png"), {"url": url, "mediaType": "image/png"}):
                rejected = await send(client, [{"text": "do not run"}, png, part])
                expect(rejected["status"]["state"] == "TASK_STATE_FAILED", "invalid part accepted")
                error = status_text(rejected["status"])
                expect(bool(error) and url not in error and png["raw"] not in error, "unsafe error")
            _expect_inputs(log)

        async with check("dsh: partial response cannot hide an attachment failure or be replayed"):
            events = []
            await stream(client, [{"text": "fail"}, png], events)
            status = final_status(events)
            expect(status["state"] == "TASK_STATE_FAILED", "partial response counted as success")
            updates = [e["artifactUpdate"] for _, e in events if "artifactUpdate" in e]
            artifacts = [update["artifact"] for update in updates]
            expect(artifact_text({"artifacts": artifacts}) == "partial", "wrong partial response")
            expect(updates[-1].get("lastChunk"), "partial artifact was not closed")
            expect(bool(status_text(status)), "missing failure message")
            response = json.dumps(events)
            for marker in markers:
                expect(marker not in response, "sensitive data in SDK failure stream")
            _expect_inputs(log, {"resume": False, "blocks": [_text_block("fail"), png_block]})

    async with Server(ws, [*args, "--file-input"], env) as mixed, client_for(mixed) as client:
        async with check("dsh: images and text files in one message"):
            text = "# private-note-text-61fa\n"
            note = raw_part(text.encode(), "text/markdown")
            await expect_reply(client, [png, note, {"text": "both"}], "ready", context_id="mixed")
            files = [[".md", _digest(text)]]
            blocks = [png_block, _text_block("both")]
            _expect_inputs(log, {"resume": False, "files": files, "blocks": blocks})
            expect(not list(ws.cwd.glob(".a2a-files-*")), "text files left behind")

    async with check("dsh: SDK errors and debug logs contain no file data"):
        for path in (server.log_path, mixed.log_path):
            output = path.read_text(errors="replace")
            expect(bool(output), "no server output captured")
            for marker in (*markers, text.strip(), note["raw"], ".a2a-files-"):
                expect(marker not in output, "sensitive data in server output")


async def scenario_codex(ws: Workspace) -> None:
    """Exercise Codex exec and exec resume with local image files and a stdin prompt."""
    png, png_block = _image("PNG", "gold")
    jpeg, jpeg_block = _image("JPEG", "blue")
    gif, gif_block = _image("GIF", "red")
    webp, webp_block = _image("WEBP", "green")
    tmp = ws.root.resolve() / "private codex images-531d"
    tmp.mkdir()
    log = ws.fake_state / "codex-input.jsonl"
    log.touch()
    env = {
        "FAKE_CODEX_INPUT_LOG": str(log),
        "TMPDIR": str(tmp),
        "A2A_CODEX_BYPASS_APPROVALS": "0",
        "A2A_CODEX_SKIP_GIT_CHECK": "0",
    }
    args = cli_args("codex", ws, "--image-input", "--expose-error-details", debug=True)
    native = ["--", "--model", "fixture-vision"]
    markers = [
        tmp.name,
        PNG_MARKER,
        SECRET_STDERR,
        png["raw"][56:88],
        jpeg["raw"][:40],
        gif["raw"][:40],
        webp["raw"][:40],
    ]

    async def expect_turn(text: str, images: list, *sessions: str | None) -> None:
        attempts = _take_inputs(log)
        expect([a["resume"] for a in attempts] == list(sessions), "wrong attempts or resume ID")
        for attempt in attempts:
            expect(attempt["stdin"] == _digest(text), "wrong current-turn text on stdin")
            expect(attempt["images"] == images, "wrong image bytes, extensions or order")
            expect(attempt["paths"] == attempts[0]["paths"], "retry changed image paths")
        # CancelTask can publish its terminal status before the invocation's finally runs.
        async with asyncio.timeout(5):
            while any(tmp.iterdir()):
                await asyncio.sleep(0.02)

    async with Server(ws, [*args, *native], env) as server, client_for(server) as client:
        async with check("codex: image opt-in retains non-streaming text output"):
            card = await expect_card(client, streaming=False)
            modes = ["text", "image/png", "image/jpeg", "image/webp", "image/gif"]
            expect(card["defaultInputModes"] == modes, "wrong input modes")
            expect(card["defaultOutputModes"] == ["text"], "image input changed output modes")

        async with check("codex: private ordered files and stdin on new, resumed and plain turns"):
            a, b = 'A\n"景"', "B\tend"
            first = await send(client, [{"text": a}, png, {"text": b}, jpeg])
            expect(first["status"]["state"] == "TASK_STATE_COMPLETED", "first image turn failed")
            session = session_of(artifact_text(first))
            context = first["contextId"]
            await expect_turn(f"{a}\n{b}", [png_block, jpeg_block], None)
            await expect_reply(
                client,
                [gif, {"text": "next"}, webp],
                f"echo=received session={session} turn=2 auth_env=absent",
                context_id=context,
            )
            await expect_turn("next", [gif_block, webp_block], session)
            await expect_reply(
                client,
                "plain",
                f"echo=received session={session} turn=3 auth_env=absent",
                context_id=context,
            )
            await expect_turn("plain", [], session)

        async with check("codex: stale resume retries once with the same private files"):
            first = await send(client, "start")
            session = session_of(artifact_text(first))
            await expect_turn("start", [], None)
            (ws.fake_state / "sessions" / session).unlink()
            parts = [{"text": "retry"}, jpeg, png]
            fresh = await send(client, parts, context_id=first["contextId"])
            expect(fresh["status"]["state"] == "TASK_STATE_COMPLETED", "stale retry failed")
            expect(session_of(artifact_text(fresh)) != session, "did not start a new session")
            await expect_turn("retry", [jpeg_block, png_block], session, None)

        async with check("codex: reject missing text or a corrupt second image before exec"):
            invalid = [
                [png],
                [png, {"text": " \t\n"}],
                [{"text": "do not run"}, png, raw_part(b"bad", "image/png")],
            ]
            for parts in invalid:
                rejected = await send(client, parts)
                expect(rejected["status"]["state"] == "TASK_STATE_FAILED", "invalid turn accepted")
                error = status_text(rejected["status"])
                expect(bool(error) and png["raw"] not in error, "missing or unsafe rejection")
            _expect_inputs(log)
            expect(not any(tmp.iterdir()), "rejected turn left temporary files")

        async with check("codex: failed exec cleans up without leaking echoed stderr"):
            failed = await send(client, [{"text": "mode:crash"}, png])
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", "crash reported as success")
            error = status_text(failed["status"])
            expect(bool(error) and not any(m in error for m in markers), "unsafe failure details")
            await expect_turn("mode:crash", [png_block], None)

        async with check("codex: cancel reaps the process group and removes image files"):
            tag = "codex-image-cancel"
            control = f"mode:child tag:{tag}"
            await cancel_mid_run(ws, client, [{"text": control}, png], tag=tag)
            await expect_turn(control, [png_block], None)

    async with Server(ws, [*args, "--file-input", *native], env) as mixed, client_for(mixed) as c:
        async with check("codex: images and text files in one message"):
            text = "# private-note-text-3d92\n"
            note = raw_part(text.encode(), "text/markdown")
            task = await send(c, [note, {"text": "both"}, png])
            expect(task["status"]["state"] == "TASK_STATE_COMPLETED", "mixed turn failed")
            (attempt,) = _take_inputs(log)
            expect(attempt["stdin"] == _digest("both"), "wrong text")
            expect(attempt["images"] == [png_block], "wrong image")
            expect(attempt["files"] == [[".md", _digest(text)]], "wrong text file")
            expect(not any(tmp.iterdir()), "images left behind")
            expect(not list(ws.cwd.glob(".a2a-files-*")), "text files left behind")

    restricted = [*args, "--image-mime-type", "image/png", "--timeout", str(AGENT_TIMEOUT)]
    async with Server(ws, [*restricted, *native], env) as limited, client_for(limited) as client:
        async with check("codex: MIME subset restricts both the card and actual dispatch"):
            card = await expect_card(client, streaming=False)
            expect(card["defaultInputModes"] == ["text", "image/png"], "wrong restricted modes")
            rejected = await send(client, [{"text": "do not run"}, jpeg])
            expect(rejected["status"]["state"] == "TASK_STATE_FAILED", "disallowed JPEG accepted")
            _expect_inputs(log)

        async with check("codex: timeout reaps the process group and removes image files"):
            tag = "codex-image-timeout"
            control = f"mode:child tag:{tag}"
            failed = await send(client, [{"text": control}, png])
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", "timeout reported as success")
            expect("timed out" in status_text(failed["status"]), "expected a timeout error")
            alive = await ws.wait_dead(await ws.pids(tag))
            expect(not alive, f"processes still alive after timeout: {alive}")
            await expect_turn(control, [png_block], None)

    async with check("codex: debug and agent logs contain no file data or private paths"):
        markers += [text.strip(), note["raw"], ".a2a-files-"]
        for path in (server.log_path, limited.log_path, mixed.log_path):
            output = path.read_text(errors="replace")
            expect(bool(output), "no server output captured")
            for marker in markers:
                expect(marker not in output, "sensitive data in server output")


async def scenario_antigravity(ws: Workspace) -> None:
    """Images, a PDF and a text file reach agy as files in the working directory."""
    png, png_block = _image("PNG", "gold")
    jpeg, jpeg_block = _image("JPEG", "blue")
    pdf, pdf_block = pdf_part()
    text = "private-agy-note-8a40\n"
    note = raw_part(text.encode(), "text/markdown")
    record = ws.fake_state / "agy-file-dirs"
    args = cli_args(
        "antigravity",
        ws,
        "--image-input",
        "--file-input",
        "--expose-error-details",
        executable=agy_executable(ws),
        debug=True,
    )

    def expect_runs(count: int) -> None:
        runs = record.read_text().splitlines() if record.exists() else []
        expect(len(runs) == count, f"agy got files {len(runs)} times, not {count}")
        expect(not list(ws.cwd.glob(".a2a-files-*")), "files left behind")

    async with Server(ws, args) as server, client_for(server) as client:
        async with check("antigravity: images, PDFs and text files in order, new and resumed"):
            card = await expect_card(client, streaming=True)
            images = ["image/png", "image/jpeg", "image/webp", "image/gif"]
            expect(card["defaultInputModes"][:5] == ["text", *images], "wrong input modes")
            digests = " ".join([png_block[2], pdf_block[2], _digest(text), jpeg_block[2]])
            first = await expect_reply(
                client, [png, {"text": "read"}, pdf, note, jpeg], f"new: {digests}"
            )
            expect_runs(1)
            await expect_stream(
                client,
                [{"text": "again"}, jpeg],
                f"resumed: {jpeg_block[2]}",
                context_id=first["contextId"],
            )
            expect_runs(2)

        async with check("antigravity: a message with a bad image or no text never starts agy"):
            bad = raw_part(b"bad", "image/png")
            for parts in ([{"text": "do not run"}, png, bad], [png, pdf]):
                rejected = await send(client, parts)
                expect(rejected["status"]["state"] == "TASK_STATE_FAILED", "invalid turn accepted")
                error = status_text(rejected["status"])
                expect(bool(error) and png["raw"] not in error, "missing or unsafe rejection")
            expect_runs(2)

        async with check("antigravity: a failed turn removes the files and hides agy's text"):
            failed = await send(client, [{"text": "agy-file-fail"}, note, png, pdf])
            expect(failed["status"]["state"] == "TASK_STATE_FAILED", "failure reported as success")
            expected = "Agent execution failed: Antigravity file request failed (RuntimeError)"
            expect(status_text(failed["status"]) == expected, "unexpected error")
            expect_runs(3)

    async with check("antigravity: debug log contains no file data or private paths"):
        log = server.log_path.read_text(errors="replace")
        expect("agy-file-fail" in log, "the debug log is missing the prompts")
        markers = [".a2a-files-", PNG_MARKER, PDF_MARKER, text.strip()]
        markers += [part["raw"][:40] for part in (png, jpeg, pdf, note)]
        for marker in markers:
            expect(marker not in log, "sensitive data in server output")


async def scenario_dsh_headless(ws: Workspace) -> None:
    """Images and a text file reach headless dsh as files in the working directory."""
    png, png_block = _image("PNG", "gold")
    text = "item,qty\nprivate-dsh-row-5e1c,2\n"
    csv = raw_part(text.encode(), "text/csv")
    executable = str(gateway_executable(ws, "dsh-headless"))
    args = ["-m", "tests.e2e.gateways", str(ws.cwd), executable, "--files", "--images"]
    async with Server(ws, args, {"DEEPSEEK_API_KEY": ""}) as server, client_for(server) as client:
        async with check("dsh-headless: an image and a text file arrive in order and are removed"):
            card = await expect_card(client, streaming=False)
            images = ["image/png", "image/jpeg", "image/webp", "image/gif"]
            expect(card["defaultInputModes"][:5] == ["text", *images], "wrong input modes")
            expected = f"headless: .png:{png_block[2]} .csv:{_digest(text)}"
            await expect_reply(client, [png, {"text": "inspect"}, csv], expected)
            expect(not list(ws.cwd.glob(".a2a-*")), "files left behind")


async def scenario_openclaw(ws: Workspace) -> None:
    """Images and a text file reach OpenClaw as files in the working directory."""
    png, png_block = _image("PNG", "teal")
    text = "item,qty\nprivate-openclaw-row-7a90,2\n"
    csv = raw_part(text.encode(), "text/csv")
    gateway = ws.fake_state / "openclaw-gateway"  # exists while the fake Gateway runs
    gateway.parent.mkdir(parents=True, exist_ok=True)
    gateway.touch()
    options = ["--session-id", "verify", "--agent-id", "reviewer", "--thinking", "medium"]
    options += ["--image-input", "--file-input"]
    args = cli_args("openclaw", ws, *options, executable=gateway_executable(ws, "openclaw"))
    async with Server(ws, args) as server, client_for(server) as client:
        async with check("openclaw: an image and a text file arrive in order and are removed"):
            card = await expect_card(client, streaming=False)
            images = ["image/png", "image/jpeg", "image/webp", "image/gif"]
            expect(card["defaultInputModes"][:5] == ["text", *images], "wrong input modes")
            expected = f"previous: none\n\n.png:{png_block[2]} .csv:{_digest(text)}"
            await expect_reply(client, [png, {"text": "inspect"}, csv], expected)
            expect(not list(ws.cwd.glob(".a2a-*")), "files left behind")


async def scenario_hermes(ws: Workspace) -> None:
    """Images reach Hermes as native parts, a text file as a path."""
    png, png_block = _image("PNG", "purple")
    text = "item,qty\nprivate-hermes-row-3b77,2\n"
    csv = raw_part(text.encode(), "text/csv")
    server, home = hermes_server(ws, "--files", "--images", "--debug")
    async with server, client_for(server) as client:
        async with check("hermes: an image and a text file arrive unchanged; the file is removed"):
            card = await expect_card(client, streaming=True)
            images = ["image/png", "image/jpeg", "image/webp", "image/gif"]
            expect(card["defaultInputModes"][:5] == ["text", *images], "wrong input modes")
            expected = f"previous: none\n\n.csv:{_digest(text)} image/png:{png_block[2]}"
            await expect_reply(client, [png, {"text": "inspect"}, csv], expected)
            expect(not folders(home), "files left behind")
        async with check("hermes: an image alone reaches the agent and is not saved"):
            await expect_stream(client, [png], f"previous: none\n\nimage/png:{png_block[2]}")
            expect(not folders(home), "an image was saved")
    async with check("hermes: the debug log holds no image or file content"):
        output = server.log_path.read_text(errors="replace")
        expect(bool(output), "no server output captured")
        for marker in (PNG_MARKER, png["raw"][56:88], "private-hermes-row"):
            expect(marker not in output, "sensitive data in server output")
    for sig in (signal.SIGINT, signal.SIGTERM):
        async with check(f"hermes: {sig.name} during a stream with an image leaves no file"):
            await stop_mid_stream(ws, [png, {"text": "hang"}, csv], sig, "--files", "--images")


SCENARIOS = {
    "antigravity": scenario_antigravity,
    "claude": scenario_claude,
    "pi": scenario_pi,
    "omp": scenario_omp,
    "dsh": scenario_dsh,
    "dsh-headless": scenario_dsh_headless,
    "openclaw": scenario_openclaw,
    "hermes": scenario_hermes,
    "codex": scenario_codex,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-k", default="", help="run only scenarios whose name contains this")
    return run_scenarios(parser, SCENARIOS, parser.parse_args().k)


if __name__ == "__main__":
    raise SystemExit(main())
