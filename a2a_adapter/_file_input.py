"""Check one turn's inline A2A text files and lend them to a CLI as private files."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import ExitStack, asynccontextmanager
from typing import TYPE_CHECKING, TypeVar

from ._image_input import await_image_worker
from .exceptions import UserFacingError

if TYPE_CHECKING:
    from a2a.server.agent_execution import RequestContext

logger = logging.getLogger(__name__)

# Supported types, in Agent Card order, and the suffix each file is saved with.
FILE_SUFFIXES = {
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/csv": ".csv",
    "application/json": ".json",
    "text/x-log": ".log",
    "text/x-diff": ".diff",
    "text/x-patch": ".patch",
}
# The same limits as for images.
_MAX_FILES = 10
_MAX_FILE_BYTES = 3 * 1024 * 1024
_MAX_TOTAL_BYTES = 16 * 1024 * 1024

_T = TypeVar("_T")


def read_files(context: RequestContext, allowed: Sequence[str]) -> list[tuple[str, bytes]]:
    """Return the message's files as ``(media type, bytes)``; one bad part fails them all."""
    assert context.message is not None
    files: list[tuple[str, bytes]] = []
    total = 0
    for part in context.message.parts:
        if part.HasField("text"):
            continue
        if part.HasField("url"):
            raise UserFacingError("URL attachments are not supported. Send inline files instead.")
        if not part.HasField("raw"):
            raise UserFacingError("Only text and inline file parts can be combined with files.")
        if len(files) == _MAX_FILES:
            raise UserFacingError(f"Send at most {_MAX_FILES} files per message.")
        data = part.raw
        if not data:
            raise UserFacingError("Inline file data must not be empty.")
        if len(data) > _MAX_FILE_BYTES:
            raise UserFacingError(f"Each file is limited to {_MAX_FILE_BYTES} bytes.")
        total += len(data)
        if total > _MAX_TOTAL_BYTES:
            raise UserFacingError(f"Files together are limited to {_MAX_TOTAL_BYTES} bytes.")
        media_type = part.media_type.partition(";")[0].strip().lower()
        if media_type not in allowed:
            raise UserFacingError("Missing or unsupported file MIME type.")
        files.append((media_type, data))

    # Only now, so nothing is decoded until every size is known to be fine.
    for _, data in files:
        if not _is_text(data):
            raise UserFacingError("Files must be valid UTF-8 text without NUL bytes.")
    return files


def _is_text(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return b"\0" not in data


def prompt_with_files(text: str, paths: Sequence[str]) -> str:
    listed = "\n".join(f"- {path}" for path in paths)
    return (
        f"{text}\n\n"
        "The user attached these files, in this order. They exist only for this message. "
        "Read them before answering. If you cannot read one, say so instead of guessing:\n"
        f"{listed}"
    )


@asynccontextmanager
async def staged_files(
    files: Sequence[tuple[str, bytes]], working_dir: str
) -> AsyncIterator[list[str]]:
    """Save ``files`` in a new private directory; yield their paths from ``working_dir``.

    The directory is always removed on exit, after any write still running.
    """
    cleanup = ExitStack()
    try:
        yield await _in_worker(lambda: _write_files(files, working_dir, cleanup))
    finally:
        await _in_worker(lambda: _remove_files(cleanup))


async def _in_worker(operation: Callable[[], _T]) -> _T:
    return await await_image_worker(asyncio.create_task(asyncio.to_thread(operation)))


# Both run in a worker thread and deal with their own errors. After a cancel
# nobody awaits the worker's result, and Python 3.14 then logs its exception:
# an OSError would put the full path in the log.


def _write_files(
    files: Sequence[tuple[str, bytes]], working_dir: str, cleanup: ExitStack
) -> list[str]:
    try:
        # A new random name every time, so nothing already there is ever reused.
        root = cleanup.enter_context(
            tempfile.TemporaryDirectory(prefix=".a2a-files-", dir=working_dir)
        )
        _write_private(os.path.join(root, ".gitignore"), b"*\n")
        paths = []
        for index, (media_type, data) in enumerate(files):
            name = f"{index}{FILE_SUFFIXES[media_type]}"
            _write_private(os.path.join(root, name), data)
            paths.append(f"{os.path.basename(root)}/{name}")
        return paths
    except Exception as error:
        raise RuntimeError(f"Could not save the files ({type(error).__name__})") from None


def _write_private(path: str, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as handle:
        handle.write(data)


def _remove_files(cleanup: ExitStack) -> None:
    try:
        cleanup.close()
    except Exception as error:
        # The reply is already sent; failing the turn would invite a retry of finished work.
        logger.warning(
            "Could not remove a directory with a turn's files (%s)", type(error).__name__
        )
