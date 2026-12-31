"""Admission, private storage and cleanup of inline A2A files."""

import os
import shutil
import stat
import subprocess
import traceback
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from a2a.types import Message, Part
from google.protobuf.struct_pb2 import Value

from a2a_adapter import _file_input
from a2a_adapter._file_input import FILE_SUFFIXES, prompt_with_files, read_files, staged_files
from a2a_adapter._image_input import IMAGE_SUFFIXES, PDF_TYPES, ImageInputPolicy
from a2a_adapter.exceptions import UserFacingError

MIB = 1024 * 1024
TYPES = tuple(FILE_SUFFIXES)
URL_ERROR = "URL attachments are not supported. Send inline files instead."
DATA_ERROR = "Only text and inline file parts can be combined with files."
COUNT_ERROR = "Send at most 10 files per message."
EMPTY_ERROR = "Inline file data must not be empty."
SIZE_ERROR = "Each file is limited to 3145728 bytes."
TOTAL_ERROR = "Files together are limited to 16777216 bytes."
TYPE_ERROR = "Missing or unsupported file MIME type."
CONTENT_ERROR = "Files must be valid UTF-8 text without NUL bytes."


def _file(data=b"hello", media_type="text/plain", filename="../../private-name.sh"):
    return Part(raw=data, media_type=media_type, filename=filename)


def _read(*parts, allowed=TYPES, images=False):
    context = SimpleNamespace(message=Message(parts=parts))
    return read_files(context, ImageInputPolicy(images), allowed)


def _leftovers(path):
    return list(Path(path).glob(".a2a-files-*"))


# ──── Validation ────


def test_files_keep_their_order_type_and_bytes():
    data = "\ufeffname,值\r\n".encode()
    files = _read(
        _file(data, "text/csv"), Part(text="between"), _file(b"{broken", "application/json")
    )
    assert files == [("text/csv", data), ("application/json", b"{broken")]


def test_images_pdfs_and_text_files_share_one_order():
    image = pytest.importorskip("PIL.Image")
    buffer = BytesIO()
    image.new("RGB", (3, 2), "gold").save(buffer, "PNG")
    expected = [
        ("text/csv", b"a,b\n"),
        ("image/png", buffer.getvalue()),
        ("application/pdf", b"%PDF-1.4\n%%EOF"),
        ("text/plain", b"hello"),
    ]
    parts = [_file(data, media_type) for media_type, data in expected]
    allowed = (*PDF_TYPES, *TYPES)
    assert _read(*parts, Part(text="between"), allowed=allowed, images=True) == expected
    assert _read(parts[1], allowed=(), images=True) == [expected[1]]


@pytest.mark.parametrize("media_type", TYPES)
def test_every_supported_type(media_type):
    assert _read(_file(media_type=media_type)) == [(media_type, b"hello")]


def test_type_parameters_and_case_are_ignored():
    assert _read(_file(media_type="Text/Markdown ; charset=UTF-8")) == [("text/markdown", b"hello")]


@pytest.mark.parametrize(
    "parts",
    [
        [_file(b"x" * 3 * MIB)],
        [_file(b"x" * 3 * MIB)] * 5 + [_file(b"x" * MIB)],
        [_file(b"x")] * 10,
    ],
    ids=["size", "total", "count"],
)
def test_exact_limits_are_accepted(parts):
    assert len(_read(*parts)) == len(parts)


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ([Part(url="https://private.invalid/a.txt", media_type="text/plain")], URL_ERROR),
        ([Part(data=Value(string_value="x"))], DATA_ERROR),
        ([_file()] * 10, COUNT_ERROR),
        ([_file(b"")], EMPTY_ERROR),
        ([_file(b"x" * (3 * MIB + 1))], SIZE_ERROR),
        ([_file(b"x" * 3 * MIB)] * 5 + [_file(b"x" * MIB)], TOTAL_ERROR),
        ([_file(media_type="")], TYPE_ERROR),
        ([_file(media_type="image/png")], TYPE_ERROR),
        ([_file(media_type="application/pdf")], TYPE_ERROR),
        ([_file("text".encode("utf-16"))], CONTENT_ERROR),
        ([_file(b"\xff\xfe\xfd")], CONTENT_ERROR),
        ([_file(b"a\0b")], CONTENT_ERROR),
    ],
    ids=[
        "url",
        "data",
        "count",
        "empty",
        "size",
        "total",
        "no-type",
        "image",
        "pdf",
        "utf-16",
        "invalid-utf-8",
        "nul",
    ],
)
def test_one_bad_part_fails_the_whole_message(bad, error):
    with pytest.raises(UserFacingError) as caught:
        _read(Part(text="hi"), _file(), *bad)
    assert str(caught.value) == error


def test_type_must_be_in_the_allowed_subset():
    assert _read(_file(), allowed=("text/plain",))
    with pytest.raises(UserFacingError, match="MIME"):
        _read(_file(media_type="text/csv"), allowed=("text/plain",))


def test_first_fault_wins_and_content_is_checked_last():
    not_text = _file(b"\0")
    with pytest.raises(UserFacingError) as caught:
        _read(not_text, _file(b"x" * (3 * MIB + 1)), Part(url="https://private.invalid"))
    assert str(caught.value) == SIZE_ERROR


# ──── Storage ────


async def test_staged_files_are_private_exact_and_removed(tmp_path):
    types = [*TYPES, *PDF_TYPES, *IMAGE_SUFFIXES]
    files = [(media_type, f"{media_type}\r\n".encode()) for media_type in types]
    async with staged_files(files, str(tmp_path)) as paths:
        (folder,) = _leftovers(tmp_path)
        suffixes = [".txt", ".md", ".csv", ".json", ".log", ".diff", ".patch"]
        suffixes += [".pdf", ".png", ".jpg", ".webp", ".gif"]
        assert paths == [f"{folder.name}/{i}{suffix}" for i, suffix in enumerate(suffixes)]
        assert [(tmp_path / path).read_bytes() for path in paths] == [data for _, data in files]
        assert (folder / ".gitignore").read_text().strip() == "*"
        assert len(list(folder.iterdir())) == len(files) + 1
        if os.name == "posix":
            assert stat.S_IMODE(folder.stat().st_mode) == 0o700
            assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in folder.iterdir())
    assert list(tmp_path.iterdir()) == []


async def test_removed_when_the_body_fails(tmp_path):
    with pytest.raises(LookupError):
        async with staged_files([("text/plain", b"x")], str(tmp_path)):
            raise LookupError
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
async def test_git_does_not_see_the_files(tmp_path):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

    def git(*args):
        done = subprocess.run(
            ["git", *args], cwd=tmp_path, env=env, capture_output=True, text=True, check=True
        )
        return done.stdout

    git("init", "-q")
    ignore = tmp_path / ".gitignore"
    ignore.write_text("build/\n")
    git("add", ".gitignore")
    before = git("status", "--porcelain", "-uall")
    async with staged_files([("text/plain", b"x")], str(tmp_path)) as paths:
        assert (tmp_path / paths[0]).exists()
        assert git("status", "--porcelain", "-uall") == before == "A  .gitignore\n"
        git("add", "-A")
        assert git("status", "--porcelain", "-uall") == before
        assert ignore.read_text() == "build/\n"


def _fail_open(monkeypatch, suffix):
    """Fail the write of one staged file, with its path in the error as the OS does."""
    real, failed = os.open, []

    def fail(path, *args, **kwargs):
        if str(path).endswith(suffix):
            failed.append(Path(path).parent)
            raise OSError(28, "No space left on device", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", fail)
    return failed


async def test_failed_write_leaves_nothing_and_hides_the_path(tmp_path, monkeypatch):
    failed = _fail_open(monkeypatch, "1.txt")
    with pytest.raises(RuntimeError) as caught:
        async with staged_files([("text/plain", b"a"), ("text/plain", b"b")], str(tmp_path)):
            pytest.fail("entered with a missing file")
    assert len(failed) == 1
    assert str(caught.value) == "Could not save the files (OSError)"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure", ["mkdtemp", "write"])
def test_the_worker_itself_raises_without_a_path(tmp_path, monkeypatch, failure):
    # On Python 3.14 asyncio.shield logs a worker's own late exception, so the
    # path must already be gone from it, not only from what staged_files raises.
    working_dir = tmp_path if failure == "write" else tmp_path / "private-missing"
    if failure == "write":
        _fail_open(monkeypatch, "0.txt")
    with ExitStack() as cleanup, pytest.raises(RuntimeError) as caught:
        _file_input._write_files([("text/plain", b"a")], str(working_dir), cleanup)
    shown = "".join(traceback.format_exception(caught.value))
    assert "Could not save the files (" in shown
    assert str(working_dir) not in shown and ".a2a-files-" not in shown


async def test_failed_removal_warns_without_a_path_and_keeps_the_result(
    tmp_path, monkeypatch, caplog
):
    def fail(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    with monkeypatch.context() as patch, caplog.at_level("DEBUG"):
        patch.setattr(shutil, "rmtree", fail)
        async with staged_files([("text/plain", b"x")], str(tmp_path)):
            pass
    (warning,) = [r for r in caplog.records if r.name == _file_input.__name__]
    assert warning.levelname == "WARNING" and "PermissionError" in warning.getMessage()
    assert len(_leftovers(tmp_path)) == 1
    assert str(tmp_path) not in caplog.text and ".a2a-files-" not in caplog.text


# ──── Prompt ────


def test_prompt_lists_the_paths_after_the_text():
    assert prompt_with_files("Compare\nthese", [".a2a-files-x/0.md", ".a2a-files-x/1.csv"]) == (
        "Compare\nthese\n\n"
        "The user attached these files, in this order. They exist only for this message. "
        "Read them before answering. If you cannot read one, say so instead of guessing:\n"
        "- .a2a-files-x/0.md\n"
        "- .a2a-files-x/1.csv"
    )
