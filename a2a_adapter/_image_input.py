"""Validate one turn's inline A2A images and files without changing their bytes."""

from __future__ import annotations

import asyncio
import base64
import logging
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    closing,
)
from contextvars import ContextVar
from dataclasses import dataclass, field
from io import BytesIO
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

from a2a.types import Message, Part

from .base_adapter import _finish_cleanup
from .exceptions import AgentTimeoutError, CancelledByAdapterError, UserFacingError

if TYPE_CHECKING:
    from a2a.server.agent_execution import RequestContext


_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP", "image/gif": "GIF"}
NO_ATTACHMENTS = "Attachment input is not enabled."
_INVALID_IMAGE = "Invalid, truncated, or incorrectly labeled image."
# The suffix a file is saved with, for an agent that gets its path.
IMAGE_SUFFIXES = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
PDF_TYPES = {"application/pdf": ".pdf"}
_MAX_PDF_BYTES = 10 * 1024 * 1024
_MAX_TEXT_FILE_BYTES = 3 * 1024 * 1024
_DECODING = ContextVar("a2a_decoding_image", default=False)


def _outside_decode(record: logging.LogRecord) -> bool:
    return not _DECODING.get()


def _require_decoders(mime_types: tuple[str, ...]) -> None:
    try:
        from PIL import (
            GifImagePlugin,
            Image,
            ImageFile,
            JpegImagePlugin,
            PngImagePlugin,
            TiffImagePlugin,
            WebPImagePlugin,
        )
    except ImportError:
        raise ValueError("Image input requires Pillow. Install 'a2a-adapter[images]'.") from None

    available = {
        "PNG": hasattr(Image.core, "zip_decoder"),
        "JPEG": hasattr(Image.core, "jpeg_decoder"),
        "WEBP": WebPImagePlugin.SUPPORTED,
        "GIF": hasattr(Image.core, "gif_decoder"),
    }
    for mime in mime_types:
        fmt = _FORMATS[mime]
        if not available[fmt] or fmt not in Image.OPEN:
            raise ValueError(f"Image input requires Pillow with {fmt} decoding support.")

    # Logger filters do not run on propagated records. Install the same filter
    # idempotently at each source, including the EXIF reader used by JPEG.
    for plugin in (
        Image,
        ImageFile,
        PngImagePlugin,
        JpegImagePlugin,
        TiffImagePlugin,
        WebPImagePlugin,
        GifImagePlugin,
    ):
        logging.getLogger(plugin.__name__).addFilter(_outside_decode)


def allowed_types(
    kind: str, enabled: bool, mime_types: Sequence[str] | None, supported: Mapping[str, str]
) -> tuple[str, ...]:
    """Check the ``<kind>_input`` and ``<kind>_mime_types`` options of an adapter.

    Returns the enabled types in the order of ``supported``; empty means off.
    """
    if type(enabled) is not bool:
        raise ValueError(f"{kind}_input must be a boolean.")
    if mime_types is None:
        return tuple(supported) if enabled else ()
    if not enabled:
        raise ValueError(f"{kind}_mime_types requires {kind}_input=True.")
    if (
        not isinstance(mime_types, Sequence)
        or isinstance(mime_types, (str, bytes))
        or not mime_types
    ):
        raise ValueError(f"{kind}_mime_types must be a non-empty sequence of MIME types.")
    requested = set()
    for mime in mime_types:
        if not isinstance(mime, str) or (normalized := mime.lower()) not in supported:
            raise ValueError(f"{kind}_mime_types must contain only supported {kind} types.")
        requested.add(normalized)
    return tuple(mime for mime in supported if mime in requested)


@dataclass(frozen=True, slots=True)
class ImageInputPolicy:
    """The advertised formats and admission limits, frozen at adapter startup."""

    enabled: bool
    mime_types: tuple[str, ...]
    max_images: ClassVar[int] = 10
    max_image_bytes: ClassVar[int] = 3 * 1024 * 1024
    max_total_bytes: ClassVar[int] = 16 * 1024 * 1024
    max_side: ClassVar[int] = 8000
    max_pixels: ClassVar[int] = 16_000_000

    def __init__(self, enabled: bool = False, mime_types: Sequence[str] | None = None) -> None:
        allowed = allowed_types("image", enabled, mime_types, _FORMATS)
        if enabled:
            _require_decoders(allowed)
        object.__setattr__(self, "enabled", enabled)
        object.__setattr__(self, "mime_types", allowed)


@dataclass(frozen=True, slots=True)
class InlineImage:
    data: bytes = field(repr=False)
    media_type: str

    def base64_data(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    def content_block(self) -> dict[str, str]:
        return {"type": "image", "data": self.base64_data(), "mimeType": self.media_type}


@dataclass(frozen=True, slots=True)
class InlineFile:
    """A PDF or a text file."""

    data: bytes = field(repr=False)
    media_type: str

    def base64_data(self) -> str:
        return base64.b64encode(self.data).decode("ascii")


@dataclass(frozen=True, slots=True)
class ImageInput:
    parts: tuple[str | InlineImage | InlineFile, ...] = field(repr=False)


def has_attachments(context: RequestContext | None) -> bool:
    """Check presence, not truthiness: empty raw and URL parts still opt into validation."""
    message = getattr(context, "message", None)
    parts = message.parts if isinstance(message, Message) else getattr(message, "parts", None)
    if parts is None or not isinstance(parts, Sequence):
        return False
    return any(
        part.HasField("raw") or part.HasField("url") for part in parts if isinstance(part, Part)
    )


def extract_image_input(
    context: RequestContext | None, policy: ImageInputPolicy, *, file_types: Sequence[str] = ()
) -> ImageInput | None:
    """Run in the adapter's bounded worker. No attachments means use the old text path.

    ``file_types`` are accepted too, also when images are off: PDF, or types of
    UTF-8 text. Images and files share the policy's limits on count and total size.
    """
    if not has_attachments(context):
        return None
    if not policy.enabled and not file_types:
        raise UserFacingError(NO_ATTACHMENTS)

    assert context is not None and context.message is not None
    kind = "file" if file_types else "image"
    parts: list[str | InlineImage | InlineFile] = []
    count = total = 0
    for part in context.message.parts:
        if part.HasField("text"):
            if text := part.text:
                parts.append(text)
            continue
        if part.HasField("url"):
            raise UserFacingError(
                f"URL attachments are not supported. Send inline {kind}s instead."
            )
        if not part.HasField("raw"):
            raise UserFacingError(
                f"Only text and inline {kind} parts can be combined with {kind}s."
            )
        count += 1
        if count > policy.max_images:
            raise UserFacingError(f"Send at most {policy.max_images} {kind}s per message.")
        data = part.raw
        if not data:
            raise UserFacingError(f"Inline {kind} data must not be empty.")
        mime = part.media_type.lower()
        file_type = mime.partition(";")[0].strip()
        is_file = file_type in file_types
        if not is_file and mime not in policy.mime_types:
            raise UserFacingError(f"Missing or unsupported {kind} MIME type.")
        if not is_file:
            name, limit = "image", policy.max_image_bytes
        elif file_type in PDF_TYPES:
            name, limit = "PDF", _MAX_PDF_BYTES
        else:
            name, limit = "file", _MAX_TEXT_FILE_BYTES
        if len(data) > limit:
            raise UserFacingError(f"Each {name} is limited to {limit} bytes.")
        total += len(data)
        if total > policy.max_total_bytes:
            raise UserFacingError(
                f"{kind.capitalize()}s together are limited to {policy.max_total_bytes} bytes."
            )
        parts.append(InlineFile(data, file_type) if is_file else InlineImage(data, mime))

    # Reject the entire envelope before spending CPU or allocating pixel buffers.
    token = _DECODING.set(True)
    try:
        for item in parts:
            if isinstance(item, InlineImage):
                if error := _decode_error(item, policy):
                    raise UserFacingError(error)
            elif isinstance(item, InlineFile) and item.media_type in PDF_TYPES:
                if not _looks_like_pdf(item.data):
                    raise UserFacingError("Invalid, truncated, or incorrectly labeled PDF.")
            elif isinstance(item, InlineFile) and not _is_text(item.data):
                raise UserFacingError("Files must be valid UTF-8 text without NUL bytes.")
    finally:
        _DECODING.reset(token)
    return ImageInput(tuple(parts))


def _is_text(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return b"\0" not in data


def _looks_like_pdf(data: bytes) -> bool:
    """Only the header and trailer, where PDF readers look for them. The agent sees to the rest."""
    header = data.find(b"%PDF-", 0, 1024)
    return header != -1 and data.find(b"%%EOF", max(header, len(data) - 1024)) != -1


def image_content_blocks(image_input: ImageInput) -> tuple[dict[str, str], ...]:
    """The image block shared by Pi, omp and the DeepSeek Harness SDK."""
    return tuple(
        part.content_block() for part in image_input.parts if isinstance(part, InlineImage)
    )


def message_text_for_images(context: Any) -> str:
    """Join this turn's text parts with the SDK's default separator."""
    return "\n".join(
        part.text
        for part in context.message.parts
        if isinstance(part, Part) and part.HasField("text")
    )


def starts_with_slash_command(text: str) -> bool:
    return text.lstrip().startswith("/")


def model_supports_images(state_response: Any) -> bool:
    """Accept only a positive, verifiable ``image`` input capability."""
    if not isinstance(state_response, dict):
        return False
    data = state_response.get("data")
    model = data.get("model") if isinstance(data, dict) else None
    inputs = model.get("input") if isinstance(model, dict) else None
    return (
        isinstance(inputs, list)
        and all(isinstance(value, str) for value in inputs)
        and "image" in inputs
    )


_T = TypeVar("_T")


async def await_image_worker(worker: asyncio.Future[_T]) -> _T:
    """Do not let cancellation, even a second deadline, orphan blocking IO."""
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # The executor cannot stop running work. Keep its slot and any
        # temporary files until the actual worker returns, not just its waiter.
        await _finish_cleanup(asyncio.gather(worker, return_exceptions=True))
        raise


class RpcTurnGate:
    """Serialize RPC turns. Queueing and preparing attachments are interruptible.

    ``place`` returns the context manager of a turn's place among the running
    ones. It is entered after the lock, so a queued turn takes no place.
    """

    def __init__(self, place: Callable[[], AbstractAsyncContextManager[None]]) -> None:
        self._lock = asyncio.Lock()
        self._place = place
        self._pending: dict[str, asyncio.Task] = {}
        self._closed = False

    def cancel(self, task_id: str) -> bool:
        task = self._pending.get(task_id)
        return task is not None and (bool(task.cancelling()) or task.cancel())

    async def close(self) -> None:
        self._closed = True
        for task_id in self._pending:
            self.cancel(task_id)
        if self._pending:
            await asyncio.gather(*self._pending.values(), return_exceptions=True)

    @asynccontextmanager
    async def enter(
        self,
        task_id: str,
        context: Any,
        policy: ImageInputPolicy,
        text: str,
        timeout: float | None,
        file_types: Sequence[str] = (),
    ) -> AsyncIterator[
        tuple[str, tuple[dict[str, str], ...], list[tuple[str, bytes]], float | None]
    ]:
        """Yield the turn's text, image blocks, files as ``(media type, bytes)`` and deadline."""
        if not has_attachments(context):
            async with self._lock, self._place():
                yield text, (), [], None
            return
        if not policy.enabled and not file_types:
            raise UserFacingError(NO_ATTACHMENTS)
        if self._closed:
            raise RuntimeError("Adapter is closed")
        deadline = None if timeout is None else asyncio.get_running_loop().time() + timeout
        text = message_text_for_images(context)
        if starts_with_slash_command(text):
            kind = "File" if file_types else "Image"
            raise UserFacingError(f"{kind} requests cannot start with a slash command.")

        def encode() -> tuple[tuple[dict[str, str], ...], list[tuple[str, bytes]]]:
            message = extract_image_input(context, policy, file_types=file_types)
            assert message is not None
            files = [(p.media_type, p.data) for p in message.parts if isinstance(p, InlineFile)]
            if files and not text.strip():
                raise UserFacingError("Send a text prompt alongside files.")
            return image_content_blocks(message), files

        async def prepare() -> tuple[tuple[dict[str, str], ...], list[tuple[str, bytes]]]:
            async with asyncio.timeout_at(deadline):
                # Queue before decoding: only running turns retain encoded images.
                await stack.enter_async_context(self._lock)
                await stack.enter_async_context(self._place())
                return await await_image_worker(asyncio.create_task(asyncio.to_thread(encode)))

        # Keep the lock and the place through the turn but never put the caller's yield
        # inside timeout_at, nor cancel the consumer while it handles a chunk.
        async with AsyncExitStack() as stack:
            task = asyncio.create_task(prepare())
            self._pending[task_id] = task
            try:
                images, files = await task
            except asyncio.CancelledError:
                caller = asyncio.current_task()
                if caller is not None and caller.cancelling():
                    raise
                if self._closed:
                    raise RuntimeError("Adapter is closed") from None
                raise CancelledByAdapterError("Image request cancelled") from None
            except TimeoutError:
                raise AgentTimeoutError(f"Command timed out after {timeout} seconds") from None
            finally:
                self._pending.pop(task_id, None)
            yield text, images, files, deadline


def _decode_error(image: InlineImage, policy: ImageInputPolicy) -> str | None:
    """Only a safe summary crosses this boundary, never a Pillow exception chain."""
    from PIL import Image, ImageFile

    # Do not relax another Pillow user's settings, or let verbose format
    # probing turn exceptions containing untrusted metadata into warnings.
    if ImageFile.LOAD_TRUNCATED_IMAGES or Image.WARN_POSSIBLE_FORMATS:
        return "Strict image validation is unavailable."

    fmt = _FORMATS[image.media_type]
    data = image.data
    try:
        with closing(Image.open(BytesIO(data), formats=(fmt,))) as decoded:
            if decoded.format != fmt:
                return _INVALID_IMAGE
            width, height = decoded.size
            if max(width, height) > policy.max_side:
                return f"Each image side is limited to {policy.max_side} pixels."
            pixels = width * height
            if pixels > policy.max_pixels:
                return f"Each image is limited to {policy.max_pixels} pixels."
            if Image.MAX_IMAGE_PIXELS is not None and pixels > Image.MAX_IMAGE_PIXELS:
                return _INVALID_IMAGE
            if getattr(decoded, "is_animated", False) or getattr(decoded, "n_frames", 1) > 1:
                return "Only static images are supported."

            # Pillow can finish decoding the pixels even with a missing trailer.
            # PNG verify() also checks chunk CRCs but stops before the IEND CRC.
            if fmt == "PNG":
                if not data.endswith(b"\0\0\0\0IEND\xaeB`\x82"):
                    return _INVALID_IMAGE
                decoded.verify()
            else:
                if fmt == "GIF" and not data.endswith(b";"):
                    return _INVALID_IMAGE
                if fmt == "JPEG" and not data.endswith(b"\xff\xd9"):
                    return _INVALID_IMAGE
                if fmt == "WEBP" and int.from_bytes(data[4:8], "little") + 8 != len(data):
                    return _INVALID_IMAGE
                decoded.load()
                return None
        # PNG verify() invalidates the reader; reopen to exercise the actual decoder.
        with closing(Image.open(BytesIO(data), formats=(fmt,))) as decoded:
            decoded.load()
    except Exception:
        # The decoder parses attacker-controlled bytes; no exception detail may escape.
        return _INVALID_IMAGE
    return None
