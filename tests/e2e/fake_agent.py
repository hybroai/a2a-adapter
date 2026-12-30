"""Fake coding-agent CLI for the verify skill. Standard library only.

Stands in for ``claude`` or ``codex``: the adapters launch it through
``a2a-adapter <agent> --executable <wrapper>``. The dialect follows argv:
``exec ...`` is Codex (``codex exec [resume ID] --json -``), anything else is
Claude Code (``claude -p --output-format stream-json [--resume ID]``). The
prompt arrives on stdin, as with the real CLIs.

The prompt picks the behaviour: ``mode:<name> tag:<tag> <text>``.

  reply   one answer naming the session and turn (the default)
  slow    five answers, 0.1 s apart (Claude streams each one)
  long    print "started" and "working", then "finished" 3.5 s later
  child   print "started", start a child in the same group and a
          tool command in a session of its own (as claude 2.1.336 and codex
          0.162.1 run them), then sleep forever
  orphan  print "started", start a child that keeps stdout open, then exit 0
  linger  print "started", close stdout, keep running (stderr stays open)
  drip    print "tick N" every 0.2 s forever (never quiet long enough for a per-line timeout)
  crash   write a secret marker to stderr and exit 3
  file    leave report.csv and a link to a file outside in the folder that
          the prompt names for the user's files, then answer
  export  leave just report.csv, no assistant text
  refuse  report a refused file, answer without it and succeed. As with claude
          2.1.358, the file leaves the session only when that turn ends: if the
          run is killed before, the next one reports it again

Every run records its PIDs (its own, plus its children's) in
``$FAKE_AGENT_STATE/pids/<tag>.json`` before it blocks, so the driver can
check nothing outlives a cancel or timeout. Untagged runs use a unique tag.
Sessions live in ``$FAKE_AGENT_STATE/sessions/<id>`` (the turn count),
which is what a resumed run continues. FAKE_CLAUDE_INPUT_LOG enables strict
Claude stdin checks and records ordered digests, never the prompt or image.
FAKE_CODEX_INPUT_LOG checks Codex argv and private files while they are live,
recording only digests of the prompt, images, text files and paths.
"""

import base64
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path

STATE = Path(os.environ["FAKE_AGENT_STATE"])
SECRET_STDERR = "FAKE-AGENT-SECRET-STDERR"
FILE_FOR_USER = b"a,b\r\nFAKE-AGENT-FILE-CONTENT,\xff\x00\n"


def parse_prompt(prompt: str) -> tuple[str, str, str]:
    mode, tag, words = "reply", f"untagged-{os.getpid()}", []
    for word in prompt.split():
        if word.startswith("mode:"):
            mode = word[5:]
        elif word.startswith("tag:"):
            tag = word[4:]
        else:
            words.append(word)
    return mode, tag, " ".join(words)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def record_pids(tag: str, *children: subprocess.Popen) -> None:
    pids = [os.getpid()] + [child.pid for child in children]
    write_json(STATE / "pids" / f"{tag}.json", pids)


def start_child(**options) -> subprocess.Popen:
    # Inherits stdout and stderr, so it holds the CLI's pipes like an MCP server would.
    # The state path in argv lets the driver tell this child from a reused PID.
    sleeper = "import time; time.sleep(3600)"
    return subprocess.Popen([sys.executable, "-c", sleeper, str(STATE)], **options)


def start_tool() -> subprocess.Popen:
    null = subprocess.DEVNULL
    return start_child(start_new_session=True, stdin=null, stdout=null, stderr=null)


class Dialect:
    def __init__(self, argv: list[str]) -> None:
        self.codex = bool(argv) and argv[0] == "exec"
        flag = "resume" if self.codex else "--resume"
        self.resume = argv[argv.index(flag) + 1] if flag in argv else None

    def emit(self, record: dict) -> None:
        sys.stdout.write(json.dumps(record) + "\n")
        sys.stdout.flush()

    def start(self, session: str) -> None:
        if self.codex:
            self.emit({"type": "thread.started", "thread_id": session})
        else:
            self.emit({"type": "system", "subtype": "init", "session_id": session})

    def say(self, text: str) -> None:
        if self.codex:
            self.emit({"type": "item.completed", "item": {"type": "agent_message", "text": text}})
        else:
            content = [{"type": "text", "text": text}]
            self.emit({"type": "assistant", "message": {"content": content}})

    def finish(self, session: str) -> None:
        if self.codex:
            self.emit({"type": "turn.completed"})
        else:
            self.emit({"type": "result", "is_error": False, "session_id": session})


def _claude_prompt(argv: list[str], prompt: str, resume: str | None, log: Path) -> str:
    """Claude Code 2.1.347, as pinned by claude-agent-sdk-python@33f3d43a.
    https://code.claude.com/docs/en/agent-sdk/streaming-vs-single-mode
    """
    if "--input-format" not in argv:
        receipt = {"stdin": hashlib.sha256(prompt.encode()).hexdigest()}
    else:
        if (
            argv.count("--input-format") != 1
            or argv[argv.index("--input-format") + 1] != "stream-json"
            or argv[argv.index("--output-format") + 1] != "stream-json"
            or "-p" not in argv
            or "--verbose" not in argv
            or "--replay-user-messages" in argv
            or not prompt.endswith("\n")
            or prompt.count("\n") != 1
        ):
            raise ValueError("Expected a single stream-json frame")
        frame = json.loads(prompt)
        message = frame["message"]
        if (
            frame.get("type") != "user"
            or frame.get("session_id") != "default"
            or message.get("role") != "user"
        ):
            raise ValueError("Invalid Claude user envelope")
        blocks, texts, files = [], [], []
        for block in message["content"]:
            if block["type"] == "text":
                text, listed = _attached_files(block["text"], absolute=True)
                files.extend(listed)
                texts.append(text)
                blocks.append(["text", hashlib.sha256(text.encode()).hexdigest()])
            elif block["type"] in ("image", "document"):
                kind, source = block["type"], block["source"]
                if source["type"] != "base64" or any(source["data"] in arg for arg in argv):
                    raise ValueError("Expected inline file data only on stdin")
                if (kind == "document") != (source["media_type"] == "application/pdf"):
                    raise ValueError("Expected PDFs, and only those, in document blocks")
                data = base64.b64decode(source["data"], validate=True)
                blocks.append([kind, source["media_type"], hashlib.sha256(data).hexdigest()])
            else:
                raise ValueError("Unexpected Claude block")
        receipt = {"blocks": blocks} | ({"files": files} if files else {})
        prompt = "\n".join(texts)
    with log.open("a") as out:
        out.write(json.dumps({"resume": resume, **receipt}) + "\n")
    return prompt


_FILE_LIST = "\n\nThe user attached these files"


def _attached_files(prompt: str, *, absolute: bool) -> tuple[str, list[list[str]]]:
    """The prompt without its file list, and each listed file."""
    text, found, listed = prompt.partition(_FILE_LIST)
    files = []
    for line in listed.splitlines()[1:] if found else []:
        path = Path(line.removeprefix("- "))
        if path.is_absolute() != absolute or not path.parent.name.startswith(".a2a-files-"):
            raise ValueError("Expected files in a private directory of the working directory")
        modes = [stat.S_IMODE(p.lstat().st_mode) for p in (path.parent, path)]
        if modes != [0o700, 0o600] or (path.parent / ".gitignore").read_text() != "*\n":
            raise ValueError("Expected private, git-ignored files")
        data = path.read_bytes()
        files.append([path.suffix, hashlib.sha256(data).hexdigest()])
        if "mode:crash" in prompt:
            print(path.absolute(), data.decode(), file=sys.stderr)
    return text, files


def _codex_prompt(argv: list[str], prompt: str, resume: str | None, log: Path) -> str:
    """openai/codex@444f8ae65eac698eb4eb1e384a21a0551ceae9d8, codex-rs/exec/src/cli.rs."""
    prefix = ["exec", "--model", "fixture-vision"]
    if resume:
        prefix.extend(["resume", resume])
    prefix.append("--json")
    if argv[: len(prefix)] != prefix or argv[-1] != "-":
        raise ValueError("Expected Codex exec with JSON output and stdin prompt")
    args = argv[len(prefix) : -1]
    root = Path(os.environ["TMPDIR"])
    paths = []
    images = []
    options = iter(args)
    for flag, value in zip(options, options, strict=True):
        path = Path(value)
        if (
            flag != "--image"
            or "," in value
            or not path.is_absolute()
            or path.parent.parent != root
            or (paths and path.parent != paths[0].parent)
            or path in paths
        ):
            raise ValueError("Expected separate local image paths in one private directory")
        directory = path.parent.lstat().st_mode
        file = path.lstat().st_mode
        if not stat.S_ISDIR(directory) or stat.S_IMODE(directory) != 0o700:
            raise ValueError("Expected a private image directory")
        if not stat.S_ISREG(file) or stat.S_IMODE(file) != 0o600:
            raise ValueError("Expected a private image file")
        paths.append(path)
        fmt = path.suffix[1:]
        mime = "image/jpeg" if fmt == "jpg" else f"image/{fmt}"
        data = path.read_bytes()
        images.append(["image", mime, hashlib.sha256(data).hexdigest()])
        if "mode:crash" in prompt:
            print(path, base64.b64encode(data).decode("ascii"), file=sys.stderr)
    prompt, files = _attached_files(prompt, absolute=False)
    receipt = {
        "resume": resume,
        "stdin": hashlib.sha256(prompt.encode()).hexdigest(),
        "images": images,
        "files": files,
        "paths": hashlib.sha256("\0".join(args).encode()).hexdigest(),
    }
    with log.open("a") as out:
        out.write(json.dumps(receipt) + "\n")
    return prompt


def main() -> int:
    argv = sys.argv[1:]
    dialect = Dialect(argv)
    prompt = sys.stdin.read()
    if log := os.getenv("FAKE_CLAUDE_INPUT_LOG"):
        prompt = _claude_prompt(argv, prompt, dialect.resume, Path(log))
    elif log := os.getenv("FAKE_CODEX_INPUT_LOG"):
        prompt = _codex_prompt(argv, prompt, dialect.resume, Path(log))
    mode, tag, text = parse_prompt(prompt)

    if dialect.resume:
        session = dialect.resume
        if not (STATE / "sessions" / session).exists():
            # Each CLI's own wording, which its adapter recognises as a stale session.
            if dialect.codex:
                print(f"Error: thread not found: {session}", file=sys.stderr)
            else:
                message = f"No conversation found with session ID: {session}"
                print(message, file=sys.stderr)
                dialect.emit({"type": "result", "is_error": True, "errors": [message]})
            return 1
    else:
        session = uuid.uuid4().hex[:12]
    turn_file = STATE / "sessions" / session
    turn = int(turn_file.read_text()) + 1 if turn_file.exists() else 1
    write_json(turn_file, turn)

    if mode not in ("child", "orphan", "linger"):
        record_pids(tag)  # the blocking modes record once their child exists
    if mode == "crash":
        print(
            f"Traceback (most recent call last):\n  {SECRET_STDERR} /home/u/.secret",
            file=sys.stderr,
        )
        return 3

    dialect.start(session)
    refused = STATE / "refused" / session
    if mode == "refuse":
        write_json(refused, True)
    if refused.exists():
        error = "API Error: a document in the conversation could not be processed and was removed."
        dialect.emit(
            {
                "type": "assistant",
                "message": {
                    "model": "<synthetic>",
                    "content": [{"type": "text", "text": error}],
                },
                "parent_tool_use_id": None,
                "error": "invalid_request",
            }
        )
        time.sleep(0.3)
        refused.unlink()
    if mode == "refuse":
        dialect.say("answer without the file")
    elif mode == "reply":
        auth_env = "present" if "A2A_AUTH_TOKEN" in os.environ else "absent"
        # Do not echo the image fixture even if a regression sends JSON as plain text.
        echo = "received" if log else text.partition(" If the user should get a file")[0]
        dialect.say(f"echo={echo} session={session} turn={turn} auth_env={auth_env}")
    elif mode == "slow":
        for i in range(1, 6):
            dialect.say(f"chunk {i}")
            time.sleep(0.1)
    elif mode == "long":
        dialect.say("started")
        dialect.say("working")
        time.sleep(3.5)  # longer than the server keeps an idle stream after SIGTERM
        dialect.say("finished")
    elif mode in ("file", "export"):
        folder = Path(re.search(r"\.a2a-out-[^/`]+/files", prompt).group())
        modes = [stat.S_IMODE(p.lstat().st_mode) for p in (folder.parent, folder)]
        if modes != [0o700] * 2 or (folder.parent / ".gitignore").read_text() != "*\n":
            raise ValueError("Expected a private, git-ignored folder")
        (folder / "report.csv").write_bytes(FILE_FOR_USER)
        if mode == "file":
            (folder / "link.txt").symlink_to(turn_file)
            dialect.say("looking")
            dialect.say("here it is")
    elif mode == "drip":
        for i in range(1, 100_000):
            dialect.say(f"tick {i}")
            time.sleep(0.2)
    elif mode in ("child", "orphan", "linger"):
        dialect.say("started")
        children = [start_child()] if mode in ("child", "orphan") else []
        if mode == "child":
            children.append(start_tool())
        record_pids(tag, *children)
        if mode == "orphan":
            return 0  # the child keeps stdout open after the CLI exits
        if mode == "linger":
            sys.stdout.flush()
            os.close(1)  # EOF for the adapter; the process keeps running
        time.sleep(3600)
    else:
        print(f"fake_agent: unknown mode {mode!r}", file=sys.stderr)
        return 2
    dialect.finish(session)
    return 0


if __name__ == "__main__":
    sys.exit(main())
