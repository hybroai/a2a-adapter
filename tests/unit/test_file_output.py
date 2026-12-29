"""The outbox: a private folder in which an agent leaves files for the user."""

import asyncio
import os
import stat
import sys
import threading
from pathlib import Path

import pytest

from a2a_adapter import _file_output
from a2a_adapter._file_output import OUTPUT_TYPES, outbox

POSIX = pytest.mark.skipif(os.name != "posix", reason="needs POSIX files")
SECRET = "private-content-77ce"


@pytest.fixture
def _small_limits(monkeypatch):
    monkeypatch.setattr(_file_output, "MAX_FILE_BYTES", 10)
    monkeypatch.setattr(_file_output, "MAX_TOTAL_BYTES", 16)


def _folder(workdir: Path) -> Path:
    (root,) = workdir.glob(".a2a-out-*")
    return root / "files"


async def _collect(workdir: Path, **files: bytes) -> tuple[list[tuple[str, bytes]], str]:
    async with outbox(str(workdir)) as box:
        for name, data in files.items():
            (_folder(workdir) / name).write_bytes(data)
        parts, note = await box.collect()
    assert list(workdir.iterdir()) == []
    return [(part.filename, part.raw) for part in parts], note


async def test_folder_is_private_ignored_by_git_and_named_in_the_instruction(tmp_path):
    async with outbox(str(tmp_path)) as box:
        folder = _folder(tmp_path)
        assert f"`{folder.parent.name}/files`" in box.instruction
        assert str(tmp_path) not in box.instruction
        assert (folder.parent / ".gitignore").read_text() == "*\n"
        assert list(folder.iterdir()) == []
        if os.name == "posix":
            assert [stat.S_IMODE(p.stat().st_mode) for p in (folder.parent, folder)] == [0o700] * 2
        assert await box.collect() == ([], "")
    assert list(tmp_path.iterdir()) == []


async def test_names_types_and_order(tmp_path):
    async with outbox(str(tmp_path)) as box:
        for name in ("b.PDF", "a.csv", "c.tar.gz", "d", "e.jpeg", "f.patch"):
            (_folder(tmp_path) / name).write_bytes(name.encode())
        parts, note = await box.collect()
    assert note == ""
    assert [(p.filename, p.media_type, p.raw) for p in parts] == [
        ("a.csv", "text/csv", b"a.csv"),
        ("b.PDF", "application/pdf", b"b.PDF"),
        ("c.tar.gz", "application/octet-stream", b"c.tar.gz"),
        ("d", "application/octet-stream", b"d"),
        ("e.jpeg", "image/jpeg", b"e.jpeg"),
        ("f.patch", "text/x-patch", b"f.patch"),
    ]
    assert {p.media_type for p in parts} <= set(OUTPUT_TYPES)
    assert len(OUTPUT_TYPES) == len(set(OUTPUT_TYPES))


async def test_size_limits_skip_only_the_files_that_do_not_fit(tmp_path, _small_limits):
    files = {"a": b"x" * 11, "b": b"x" * 10, "c": b"x" * 7, "d": b"x" * 6, "e": b"x", "f": b""}
    kept, note = await _collect(tmp_path, **files)
    assert kept == [("b", b"x" * 10), ("d", b"x" * 6), ("f", b"")]
    assert note == (
        "[Not sent: `a` (over 10 MiB), `c` (over 16 MiB in total), `e` (over 16 MiB in total)]"
    )


async def test_at_most_ten_files_and_ten_names(tmp_path):
    kept, note = await _collect(tmp_path, **{f"{i:02}": b"" for i in range(23)})
    assert [name for name, _ in kept] == [f"{i:02}" for i in range(10)]
    listed = ", ".join(f"`{i}` (more than 10 files)" for i in range(10, 20))
    assert note == f"[Not sent: {listed}, and 3 more]"


async def test_a_file_that_grows_while_it_is_read(tmp_path, monkeypatch, _small_limits):
    real = os.fstat

    async with outbox(str(tmp_path)) as box:
        path = _folder(tmp_path) / "a"
        path.write_bytes(b"x")

        def grow(fd):
            info = real(fd)
            if stat.S_ISREG(info.st_mode):
                with path.open("ab") as writer:
                    writer.write(b"x" * 100)
            return info

        with monkeypatch.context() as patch:
            patch.setattr(os, "fstat", grow)
            assert await box.collect() == ([], "[Not sent: `a` (over 10 MiB)]")
    assert list(tmp_path.iterdir()) == []


@POSIX
async def test_only_regular_files_are_read(tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    workdir = tmp_path / "project"
    workdir.mkdir()
    async with outbox(str(workdir)) as box:
        folder = _folder(workdir)
        (folder / "dir").mkdir()
        (folder / "dir" / "inside.txt").write_text("secret")
        (folder / "link").symlink_to(outside)
        (folder / "hard").hardlink_to(outside)
        os.mkfifo(folder / "pipe")
        (folder / "real").write_bytes(b"ok")
        async with asyncio.timeout(5):
            parts, note = await box.collect()
    assert [p.raw for p in parts] == [b"ok"]
    reason = "(not a regular file)"
    assert note == f"[Not sent: `dir` {reason}, `hard` {reason}, `link` {reason}, `pipe` {reason}]"
    assert outside.read_text() == "secret" and list(workdir.iterdir()) == []


@POSIX
async def test_an_entry_swapped_after_the_check_is_not_followed(tmp_path, monkeypatch):
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    workdir = tmp_path / "project"
    workdir.mkdir()
    async with outbox(str(workdir)) as box:
        (_folder(workdir) / "link").symlink_to(outside)
        regular = outside.stat()
        real = os.stat
        monkeypatch.setattr(
            _file_output.os,
            "stat",
            lambda path, **kw: regular if path == "link" else real(path, **kw),
        )
        assert await box.collect() == ([], "[Not sent: `link` (not readable)]")


@POSIX
async def test_reset_discards_previous_files_without_following_links(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "report").write_bytes(b"private")
    async with outbox(str(tmp_path)) as box:
        folder = _folder(tmp_path)
        (folder / "old").mkdir()
        (folder / "old" / "file").write_bytes(b"old")
        (folder / "link").symlink_to(other)
        await box.reset()
        (folder / "report").write_bytes(b"final")
        parts, note = await box.collect()
    assert not note and [part.raw for part in parts] == [b"final"]
    assert (other / "report").read_bytes() == b"private"


@POSIX
async def test_a_replaced_folder_is_not_followed(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "secret.txt").write_text("secret")
    workdir = tmp_path / "project"
    workdir.mkdir()
    async with outbox(str(workdir)) as box:
        folder = _folder(workdir)
        folder.rmdir()
        folder.symlink_to(other)
        assert (await box.collect())[0] == []
    assert (other / "secret.txt").read_text() == "secret" and list(workdir.iterdir()) == []


async def test_without_a_folder_descriptor(tmp_path, monkeypatch):
    """As on Windows."""
    monkeypatch.setattr(_file_output, "_BY_DESCRIPTOR", False)
    assert await _collect(tmp_path, a=b"x") == ([("a", b"x")], "")
    if os.name != "posix":
        return
    async with outbox(str(tmp_path)) as box:
        folder = _folder(tmp_path)
        folder.rename(tmp_path / "moved")
        (tmp_path / "moved" / "a").write_text("secret")
        folder.symlink_to(tmp_path / "moved")
        assert await box.collect() == ([], "[The files could not be read.]")


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file modes")
async def test_unreadable_entries_and_a_read_only_subfolder(tmp_path):
    async with outbox(str(tmp_path)) as box:
        folder = _folder(tmp_path)
        (folder / "a").write_bytes(b"x")
        (folder / "a").chmod(0)
        (folder / "b").write_bytes(b"ok")
        (folder / "sub").mkdir()
        (folder / "sub" / "deep").write_bytes(b"x")
        (folder / "sub").chmod(0o500)
        parts, note = await box.collect()
    assert [p.raw for p in parts] == [b"ok"]
    assert note == "[Not sent: `a` (not readable), `sub` (not a regular file)]"
    assert list(tmp_path.iterdir()) == []


@POSIX
async def test_names_are_safe_to_send(tmp_path):
    long = "n" * 240 + ".csv"
    kept, note = await _collect(tmp_path, **{"a\nb\x1b.txt": b"1", "\x01": b"2", long: b"3"})
    assert kept == [("file", b"2"), ("ab.txt", b"1"), ("n" * 196 + ".csv", b"3")]
    if sys.platform != "darwin":  # APFS refuses such a name
        async with outbox(str(tmp_path)) as box:
            Path(os.fsdecode(os.fsencode(_folder(tmp_path)) + b"/\xff.txt")).write_bytes(b"x")
            (part,), _ = await box.collect()
        assert part.filename == "?.txt" and part.SerializeToString()


async def test_a_folder_that_cannot_be_read(tmp_path, monkeypatch, caplog):
    def broken(path):
        raise OSError(5, "Input/output error", SECRET)

    async with outbox(str(tmp_path)) as box:
        with monkeypatch.context() as patch:
            patch.setattr(os, "listdir", broken)
            assert await box.collect() == ([], "[The files could not be read.]")
    assert "OSError" in caplog.text
    assert SECRET not in caplog.text and str(tmp_path) not in caplog.text


async def test_a_folder_that_cannot_be_created(tmp_path):
    with pytest.raises(RuntimeError) as caught:
        async with outbox(str(tmp_path / "missing")):
            pytest.fail("entered")
    assert str(caught.value) == "Could not create the output folder (FileNotFoundError)"
    assert caught.value.__suppress_context__


@pytest.mark.parametrize("step", ["create", "read"])
async def test_a_cancel_waits_for_the_worker_and_then_removes_the_folder(
    tmp_path, monkeypatch, step
):
    loop, entered, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    name = {"create": "mkdir", "read": "listdir"}[step]
    real = getattr(os, name)

    def slow(path, *args, **kwargs):
        if (step == "read" and isinstance(path, int)) or str(path).endswith("files"):
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(_file_output.os, name, slow)

    async def turn():
        async with outbox(str(tmp_path)) as box:
            await box.collect()

    async with asyncio.timeout(10):
        job = asyncio.create_task(turn())
        await entered.wait()
        job.cancel()
        await asyncio.sleep(0.05)
        assert not job.done() and list(tmp_path.iterdir())
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await job
    assert list(tmp_path.iterdir()) == []


@POSIX
async def test_no_descriptor_is_left_open(tmp_path):
    before = len(os.listdir("/dev/fd"))
    for _ in range(5):
        await _collect(tmp_path, a=b"x")
    assert len(os.listdir("/dev/fd")) <= before
