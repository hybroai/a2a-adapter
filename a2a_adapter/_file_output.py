"""Collect files a local agent leaves for the user in a per-turn directory."""

from __future__ import annotations

import logging
import os
import shutil
import stat
import tempfile
import unicodedata
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager

from a2a.types import Part

from ._file_input import FILE_SUFFIXES, _in_worker, _remove_files, _write_private

logger = logging.getLogger(__name__)

MAX_FILES = 10
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 16 * 1024 * 1024
_MAX_NAMES = 10
_MAX_NAME_LENGTH = 200

_OTHER_TYPE = "application/octet-stream"
_OFFICE = "application/vnd.openxmlformats-officedocument"
_TYPES = {suffix: media_type for media_type, suffix in FILE_SUFFIXES.items()} | {
    ".markdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
    ".xml": "application/xml",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".zip": "application/zip",
    ".docx": f"{_OFFICE}.wordprocessingml.document",
    ".xlsx": f"{_OFFICE}.spreadsheetml.sheet",
    ".pptx": f"{_OFFICE}.presentationml.presentation",
}
OUTPUT_TYPES = (*dict.fromkeys(_TYPES.values()), _OTHER_TYPE)

_BY_DESCRIPTOR = os.listdir in os.supports_fd and {os.open, os.stat} <= os.supports_dir_fd
_READ_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
)


def _sendable_name(name: str) -> str:
    # POSIX names can contain undecodable bytes, which a protobuf string cannot hold.
    name = name.encode("utf-8", "replace").decode("utf-8")
    name = "".join(c for c in name if unicodedata.category(c) not in ("Cc", "Cf"))
    name = name.replace("\\", "_")
    if len(name) > _MAX_NAME_LENGTH:
        suffix = os.path.splitext(name)[1][:20]
        name = name[: _MAX_NAME_LENGTH - len(suffix)] + suffix
    return name if name not in ("", ".", "..") else "file"


class Outbox:
    """Keep the original directory open even if the agent replaces its path."""

    def __init__(self, folder: str, descriptor: int | None) -> None:
        self._folder = folder
        self._descriptor = descriptor
        self._real = os.path.realpath(folder) if descriptor is None else None

    @property
    def instruction(self) -> str:
        root = os.path.basename(os.path.dirname(self._folder))
        return self._instruction(f"{root}/files")

    @property
    def absolute_instruction(self) -> str:
        """For agents whose session can move away from its initial working directory."""
        return self._instruction(os.path.abspath(self._folder))

    @staticmethod
    def _instruction(path: str) -> str:
        return (
            "\n\nIf the user should get a file from you, save the finished file in "
            f"`{path}`. Everything in that folder is sent to the user "
            "when you finish, and the folder exists only for this message. Leave it empty if no "
            "file is needed. If you cannot write there, say so."
        )

    async def collect(self) -> tuple[list[Part], str]:
        """Return files in name order and a note about any that could not be sent."""
        return await _in_worker(self._collect)

    def _entries(self) -> list[str]:
        if self._descriptor is not None:
            return os.listdir(self._descriptor)
        if os.path.realpath(self._folder) != self._real:
            raise OSError("Output folder replaced")
        return os.listdir(self._folder)

    async def reset(self) -> None:
        """A failed attempt's files must never accompany the next attempt's reply."""
        await _in_worker(self._clear)

    def _clear(self) -> None:
        fd = self._descriptor
        try:
            for entry in self._entries():
                path = entry if fd is not None else os.path.join(self._folder, entry)
                if stat.S_ISDIR(os.stat(path, dir_fd=fd, follow_symlinks=False).st_mode):
                    shutil.rmtree(path, dir_fd=fd)
                else:
                    os.unlink(path, dir_fd=fd)
        except OSError as error:
            raise RuntimeError(
                f"Could not reset the output folder ({type(error).__name__})"
            ) from None

    def _collect(self) -> tuple[list[Part], str]:
        try:
            entries = self._entries()
        except OSError as error:
            logger.warning("Could not read the output folder (%s)", type(error).__name__)
            return [], "[The files could not be read.]"

        files: list[Part] = []
        skipped: list[str] = []
        left = MAX_TOTAL_BYTES
        entries.sort()
        for entry in entries:
            if len(files) == MAX_FILES and len(skipped) == _MAX_NAMES:
                break
            name = _sendable_name(entry)
            if len(files) == MAX_FILES:
                problem = "more than 10 files"
            else:
                data, problem = self._read(entry, left)
                if not problem:
                    left -= len(data)
                    media_type = _TYPES.get(os.path.splitext(entry)[1].lower(), _OTHER_TYPE)
                    files.append(Part(raw=data, media_type=media_type, filename=name))
                    continue
            if len(skipped) < _MAX_NAMES:
                skipped.append(f"`{name}` ({problem})")
        if not skipped:
            return files, ""
        more = len(entries) - len(files) - len(skipped)
        if more:
            skipped.append(f"and {more} more")
        return files, f"[Not sent: {', '.join(skipped)}]"

    def _read(self, entry: str, left: int) -> tuple[bytes, str]:
        """Check the opened file too: an entry can change after the first check."""
        fd = self._descriptor
        path = entry if fd is not None else os.path.join(self._folder, entry)
        try:
            found = os.stat(path, dir_fd=fd, follow_symlinks=False)
            if not stat.S_ISREG(found.st_mode) or found.st_nlink > 1:
                return b"", "not a regular file"
            with os.fdopen(os.open(path, _READ_FLAGS, dir_fd=fd), "rb") as handle:
                opened = os.fstat(handle.fileno())
                if not stat.S_ISREG(opened.st_mode) or opened.st_nlink > 1:
                    return b"", "not a regular file"
                if opened.st_size > MAX_FILE_BYTES:
                    return b"", "over 10 MiB"
                if opened.st_size > left:
                    return b"", "over 16 MiB in total"
                data = handle.read(min(left, MAX_FILE_BYTES) + 1)
        except OSError:
            return b"", "not readable"
        if len(data) > MAX_FILE_BYTES:
            return b"", "over 10 MiB"
        if len(data) > left:
            return b"", "over 16 MiB in total"
        return data, ""


@asynccontextmanager
async def outbox(working_dir: str) -> AsyncIterator[Outbox]:
    """Wait for pending filesystem work before releasing the turn's directory."""
    cleanup = ExitStack()
    try:
        yield await _in_worker(lambda: _create(working_dir, cleanup))
    finally:
        await _in_worker(lambda: _remove_files(cleanup))


def _create(working_dir: str, cleanup: ExitStack) -> Outbox:
    try:
        root = cleanup.enter_context(
            tempfile.TemporaryDirectory(prefix=".a2a-out-", dir=working_dir)
        )
        _write_private(os.path.join(root, ".gitignore"), b"*\n")
        folder = os.path.join(root, "files")
        os.mkdir(folder, 0o700)
        descriptor = None
        if _BY_DESCRIPTOR:
            descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            cleanup.callback(os.close, descriptor)
        return Outbox(folder, descriptor)
    except OSError as error:
        raise RuntimeError(f"Could not create the output folder ({type(error).__name__})") from None
