"""Admission, integrity, and privacy of native A2A image parts."""

import base64
import logging
import struct
import sys
import threading
import time
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from io import BytesIO, StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from a2a.types import Message, Part
from google.protobuf.struct_pb2 import Value
from PIL import Image, ImageFile, PngImagePlugin, WebPImagePlugin

from a2a_adapter._image_input import (
    _MAX_PDF_BYTES,
    _MAX_TEXT_FILE_BYTES,
    ImageInputPolicy,
    InlineImage,
    InlineFile,
    extract_image_input,
    has_attachments,
)
from a2a_adapter.exceptions import UserFacingError


def _context(*parts):
    return SimpleNamespace(message=Message(parts=parts))


def _picture(fmt="PNG", size=(2, 3), *, animated=False):
    output = BytesIO()
    with Image.new("RGB", size, "red") as first:
        if animated:
            with Image.new("RGB", size, "blue") as second:
                first.save(output, fmt, save_all=True, append_images=[second], duration=100)
        else:
            first.save(output, fmt)
    return output.getvalue()


def _raw(data, mime="image/png"):
    return Part(raw=data, media_type=mime, filename="private-name.png")


PDF = ("application/pdf",)


def _pdf(size=0):
    head, tail = b"%PDF-1.7\n", b"\n%%EOF\n"
    return head + b" " * (size - len(head) - len(tail)) + tail


@pytest.fixture
def policy():
    return ImageInputPolicy(enabled=True)


def test_policy_snapshots_a_normalized_subset():
    assert ImageInputPolicy(True).mime_types == (
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
    )
    choices = ["image/gif", "IMAGE/PNG", "image/png"]
    policy = ImageInputPolicy(True, choices)
    choices.append("image/webp")
    assert policy.mime_types == ("image/png", "image/gif")
    with pytest.raises(FrozenInstanceError):
        policy.enabled = False
    with pytest.raises(UserFacingError, match="MIME"):
        extract_image_input(_context(_raw(_picture("WEBP"), "image/webp")), policy)


@pytest.mark.parametrize("enabled", ["false", 0, 1, None])
def test_non_boolean_configuration_never_enables_images(enabled):
    with pytest.raises(ValueError, match="image_input"):
        ImageInputPolicy(enabled)


@pytest.mark.parametrize(
    "types",
    [[], "image/png", b"image/png", {"image/jpeg"}, [1], [""], ["image/*"], ["image/svg+xml"]],
)
def test_invalid_mime_configuration(types):
    with pytest.raises(ValueError, match="image_mime_types"):
        ImageInputPolicy(True, types)


def test_disabled_policy_needs_no_decoder(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    policy = ImageInputPolicy()
    assert policy.mime_types == ()
    assert extract_image_input(_context(Part(text="plain")), policy) is None
    with pytest.raises(ValueError, match="image_mime_types"):
        ImageInputPolicy(False, ["image/png"])
    with pytest.raises(ValueError, match=r"a2a-adapter\[images\]"):
        ImageInputPolicy(True)


def test_missing_selected_codec_fails_at_startup(monkeypatch):
    monkeypatch.setattr(WebPImagePlugin, "SUPPORTED", False)
    with pytest.raises(ValueError, match="WEBP"):
        ImageInputPolicy(True)
    assert ImageInputPolicy(True, ["image/png"]).mime_types == ("image/png",)


def test_plain_turn_ignores_history_and_preserves_old_input_path(policy):
    ctx = _context(Part(text=""), Part(text="  你好\n"), Part(data=Value(number_value=1)))
    ctx.current_task = SimpleNamespace(history=[Message(parts=[_raw(b"old")])])
    for context in (None, SimpleNamespace(message=None), MagicMock(), Mock(), ctx):
        assert not has_attachments(context)
        assert extract_image_input(context, policy) is None


@pytest.mark.parametrize("part", [Part(raw=b""), Part(url=""), Part(raw=b"x"), Part(url="x")])
def test_empty_and_nonempty_attachments_never_fall_back_to_text(part, policy):
    ctx = _context(Part(text="do not run"), part)
    assert has_attachments(ctx)
    with pytest.raises(UserFacingError, match="not enabled"):
        extract_image_input(ctx, ImageInputPolicy())
    with pytest.raises(UserFacingError, match="URL" if part.HasField("url") else "empty|MIME"):
        extract_image_input(ctx, policy)


def test_preserves_order_nonempty_text_and_unmodified_bytes(policy):
    png, jpeg = _picture(), _picture("JPEG")
    ctx = _context(
        Part(text="A\n"),
        _raw(png, "IMAGE/PNG"),
        Part(text=""),
        Part(text="  "),
        Part(text="B中"),
        _raw(jpeg, "image/jpeg"),
    )
    result = extract_image_input(ctx, policy)
    assert result.parts == (
        "A\n",
        InlineImage(png, "image/png"),
        "  ",
        "B中",
        InlineImage(jpeg, "image/jpeg"),
    )
    assert repr(png) not in repr(result.parts)
    for image in (result.parts[1], result.parts[4]):
        assert base64.b64decode(image.base64_data(), validate=True) == image.data


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "GIF"])
def test_image_only_and_missing_last_byte(fmt, policy):
    data = _picture(fmt)
    mime = f"image/{fmt.lower()}"
    result = extract_image_input(_context(_raw(data, mime)), policy)
    assert result.parts == (InlineImage(data, mime),)
    with pytest.raises(UserFacingError):
        extract_image_input(_context(_raw(data[:-1], mime)), policy)


@pytest.mark.parametrize("fmt", ["GIF", "WEBP", "PNG"])
def test_animated_images_are_rejected(fmt, policy):
    part = _raw(_picture(fmt, animated=True), f"image/{fmt.lower()}")
    with pytest.raises(UserFacingError, match="static"):
        extract_image_input(_context(part), policy)


@pytest.mark.parametrize(
    "bad",
    [
        Part(url="https://private-host/image", media_type="image/png"),
        Part(data=Value(string_value="private-data")),
        _raw(b"private-body", "application/pdf"),
        _raw(b"private-body", "image/private-type"),
        _raw(b"private-body", ""),
        _raw(b"\x89PNG\r\n\x1a\nprivate-body"),
        _raw(b"", "image/png"),
    ],
)
def test_invalid_second_attachment_rejects_the_whole_turn_without_echoing(bad, policy):
    ctx = _context(_raw(_picture()), Part(text="private-prompt"), bad)
    with pytest.raises(UserFacingError) as caught:
        extract_image_input(ctx, policy)
    assert "private" not in str(caught.value)
    assert caught.value.__context__ is None


def test_pdfs_and_images_keep_their_order_and_bytes(policy):
    png, pdf = _picture(), _pdf()
    # Some writers put bytes before the header and after the trailer; readers allow it.
    loose = b"\xef\xbb\xbf" + pdf + b"\0" * 20
    ctx = _context(
        _raw(pdf, "Application/PDF; version=1.7"),
        Part(text="A"),
        _raw(png),
        _raw(loose, "application/pdf"),
    )
    result = extract_image_input(ctx, policy, file_types=PDF)
    assert result.parts == (
        InlineFile(pdf, *PDF),
        "A",
        InlineImage(png, "image/png"),
        InlineFile(loose, *PDF),
    )
    assert "%PDF" not in repr(result) + repr(result.parts[0])


def test_pdfs_need_neither_images_nor_pillow(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    off = ImageInputPolicy()
    pdf = _raw(_pdf(), "application/pdf")
    result = extract_image_input(_context(pdf), off, file_types=PDF)
    assert result.parts == (InlineFile(pdf.raw, *PDF),)
    with pytest.raises(UserFacingError, match="unsupported file MIME"):
        extract_image_input(_context(pdf, _raw(b"\x89PNG")), off, file_types=PDF)


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (Part(url="https://private-host/a.pdf", media_type="application/pdf"), "inline files"),
        (Part(data=Value(string_value="private-data")), "Only text and inline file parts"),
        (_raw(b"", "application/pdf"), "Inline file data must not be empty"),
        (_raw(_pdf(), ""), "unsupported file MIME"),
        (_raw(_pdf(), "application/private-type"), "unsupported file MIME"),
        (_raw(b"private-body\n%%EOF", "application/pdf"), "truncated"),
        (_raw(b"%PDF-1.7\nprivate-body", "application/pdf"), "truncated"),
        (_raw(b"%%EOF\n%PDF-1.7", "application/pdf"), "truncated"),
        (_raw(b" " * 1024 + _pdf(), "application/pdf"), "truncated"),
        (_raw(_pdf() + b" " * 1024, "application/pdf"), "truncated"),
        (_raw(_pdf(_MAX_PDF_BYTES + 1), "application/pdf"), f"Each PDF is .* {_MAX_PDF_BYTES} "),
    ],
)
def test_one_bad_part_rejects_a_turn_with_pdfs(bad, error, policy):
    ctx = _context(_raw(_pdf(), "application/pdf"), Part(text="private-prompt"), bad)
    with pytest.raises(UserFacingError, match=error) as caught:
        extract_image_input(ctx, policy, file_types=PDF)
    assert "private" not in str(caught.value)


def test_text_files_next_to_images(policy):
    types = ("text/csv", "text/markdown")
    png, largest = _raw(_picture()), _raw(b"a" * _MAX_TEXT_FILE_BYTES, "text/csv; charset=utf-8")
    result = extract_image_input(_context(largest, png), policy, file_types=types)
    assert result.parts == (
        InlineFile(largest.raw, "text/csv"),
        InlineImage(png.raw, "image/png"),
    )
    for bad, error in [
        (_raw(largest.raw + b"a", "text/csv"), f"Each file .* {_MAX_TEXT_FILE_BYTES} "),
        (_raw(b"\xff", "text/csv"), "valid UTF-8"),
        (_raw(b"a\0", "text/markdown"), "valid UTF-8"),
        (_raw(_pdf(), *PDF), "unsupported file MIME"),
        (_raw(b"plain", "text/plain"), "unsupported file MIME"),
    ]:
        with pytest.raises(UserFacingError, match=error):
            extract_image_input(_context(png, bad), policy, file_types=types)


def test_pdfs_share_the_count_and_the_total_with_images(policy, monkeypatch):
    png, pdf = _raw(_picture()), _raw(_pdf(), "application/pdf")
    largest = _raw(_pdf(_MAX_PDF_BYTES), "application/pdf")
    assert extract_image_input(_context(largest), policy, file_types=PDF).parts == (
        InlineFile(largest.raw, *PDF),
    )
    for limit, exact in (("max_images", 2), ("max_total_bytes", len(png.raw) + len(pdf.raw))):
        with monkeypatch.context() as patch:
            patch.setattr(ImageInputPolicy, limit, exact)
            assert len(extract_image_input(_context(png, pdf), policy, file_types=PDF).parts) == 2
            patch.setattr(ImageInputPolicy, limit, exact - 1)
            with pytest.raises(UserFacingError, match=str(exact - 1)):
                extract_image_input(_context(png, pdf), policy, file_types=PDF)


def test_rejects_mislabeled_images_and_bad_chunk_crc(policy):
    png = _picture()
    broken = bytearray(png)
    broken[-13] ^= 1  # Last byte of IDAT CRC, not part of the compressed pixels.
    for part in (_raw(png, "image/jpeg"), _raw(bytes(broken))):
        with pytest.raises(UserFacingError):
            extract_image_input(_context(part), policy)


@pytest.mark.parametrize("limit", ["max_images", "max_image_bytes", "max_total_bytes"])
def test_envelope_limits_are_inclusive_and_checked_before_decoding(limit, policy, monkeypatch):
    data = _picture()
    sizes = {"max_images": 2, "max_image_bytes": len(data), "max_total_bytes": len(data) * 2}
    size = sizes[limit]
    monkeypatch.setattr(ImageInputPolicy, limit, size)
    ctx = _context(_raw(data), _raw(data))
    assert extract_image_input(ctx, policy).parts == (InlineImage(data, "image/png"),) * 2

    monkeypatch.setattr(ImageInputPolicy, limit, size - 1)
    monkeypatch.setattr(Image, "open", lambda *a, **kw: pytest.fail("decoded over-budget image"))
    with pytest.raises(UserFacingError, match=str(size - 1)):
        extract_image_input(ctx, policy)


def test_gif_comments_cost_about_the_same_as_other_extensions(policy):
    """Pillow before 13.0.0 took quadratic time to read GIF comments (CVE-2026-112401)."""
    gif = _picture("GIF")

    def cpu_time(label):
        block = bytes((0x21, label, 1, 65, 0))
        data = gif[:-1] + block * 300_000 + gif[-1:]
        start = time.thread_time()
        assert extract_image_input(_context(_raw(data, "image/gif")), policy) is not None
        return time.thread_time() - start

    # Same bytes apart from the label: about 1.3x when linear, over 20x when quadratic.
    plain_text, comment = 0x01, 0xFE
    assert cpu_time(comment) < 6 * cpu_time(plain_text)


@pytest.mark.parametrize(
    ("limit", "value", "too_large"),
    [("max_side", 3, (4, 1)), ("max_side", 3, (1, 4)), ("max_pixels", 6, (7, 1))],
)
def test_dimensions_checked_before_allocating_pixels(limit, value, too_large, policy, monkeypatch):
    monkeypatch.setattr(ImageInputPolicy, limit, value)
    small = _picture(size=(2, 3))
    large = _picture(size=too_large)
    result = extract_image_input(_context(_raw(small)), policy)
    assert result.parts == (InlineImage(small, "image/png"),)

    def unexpected_load(self):
        pytest.fail("decoded over-budget pixels")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", unexpected_load)
    with pytest.raises(UserFacingError, match="pixels"):
        extract_image_input(_context(_raw(large)), policy)


@pytest.mark.parametrize("limit", [4, 8])
def test_respects_stricter_pillow_bomb_protection(limit, policy, monkeypatch):
    data = _picture(size=(3, 3))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", limit)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with pytest.raises(UserFacingError):
            extract_image_input(_context(_raw(data)), policy)
    assert Image.MAX_IMAGE_PIXELS == limit


def test_does_not_inherit_permissive_decoder_settings(policy, monkeypatch):
    truncated = _picture("JPEG")[:-2]
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    with pytest.raises(UserFacingError):
        extract_image_input(_context(_raw(truncated, "image/jpeg")), policy)
    assert ImageFile.LOAD_TRUNCATED_IMAGES is True


def test_corrupted_pixels_with_valid_chunk_crc_are_rejected(policy):
    data = bytearray(_picture())
    pos = 8
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        if data[pos + 4 : pos + 8] == b"IDAT":
            payload = pos + 8
            data[payload + length // 2] ^= 0xFF
            crc = zlib.crc32(data[pos + 4 : payload + length])
            data[payload + length : payload + length + 4] = struct.pack(">I", crc)
            break
        pos += 12 + length
    else:
        pytest.fail("fixture has no IDAT chunk")
    with pytest.raises(UserFacingError):
        extract_image_input(_context(_raw(bytes(data))), policy)


def test_missing_trailers_are_rejected_even_if_pixels_are_complete(policy):
    for fmt, mime, tail in [
        ("PNG", "image/png", 12),
        ("JPEG", "image/jpeg", 2),
        ("WEBP", "image/webp", 1),
        ("GIF", "image/gif", 1),
    ]:
        data = _picture(fmt)
        with pytest.raises(UserFacingError):
            extract_image_input(_context(_raw(data[:-tail], mime)), policy)


@pytest.mark.parametrize("failure", [OSError, RuntimeError, AttributeError])
def test_pixel_decode_failure_does_not_retain_private_exception(failure, policy, monkeypatch):
    ctx = _context(_raw(_picture()))

    def corrupt_pixels(self):
        raise failure("private-decoder-details")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", corrupt_pixels)
    with pytest.raises(UserFacingError) as caught:
        extract_image_input(ctx, policy)
    assert "private" not in str(caught.value)
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None


def _profile_png(name, compression):
    # Insert a named iCCP immediately after IHDR. Pillow logs the name before
    # checking the compression method, even when the file is rejected.
    png = _picture()
    payload = name + b"\0" + bytes([compression]) + zlib.compress(b"profile")
    chunk = b"iCCP" + payload
    return (
        png[:33]
        + struct.pack(">I", len(payload))
        + chunk
        + struct.pack(">I", zlib.crc32(chunk))
        + png[33:]
    )


@pytest.mark.parametrize("compression", [0, 1])
def test_decoder_diagnostics_are_scoped_to_this_request(
    compression, policy, caplog, capfd, monkeypatch
):
    secret = b"private-image-marker"
    data = _profile_png(secret, compression)
    unrelated = _profile_png(b"unrelated-image-marker", 0)
    entered, release = threading.Event(), threading.Event()
    original = PngImagePlugin.PngStream.chunk_iCCP

    def pause_first_decode(self, pos, length):
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        return original(self, pos, length)

    monkeypatch.setattr(PngImagePlugin.PngStream, "chunk_iCCP", pause_first_decode)
    plugin = logging.getLogger(PngImagePlugin.__name__)
    separate = StringIO()
    handler = logging.StreamHandler(separate)
    plugin.addHandler(handler)
    caplog.set_level(logging.DEBUG)
    try:
        with warnings.catch_warnings(record=True) as emitted, ThreadPoolExecutor(1) as pool:
            warnings.simplefilter("always")
            job = pool.submit(extract_image_input, _context(_raw(data)), policy)
            try:
                assert entered.wait(5)
                with Image.open(BytesIO(unrelated)) as other:
                    other.load()
            finally:
                release.set()
            if compression:
                with pytest.raises(UserFacingError) as caught:
                    job.result(timeout=5)
                assert secret.decode() not in str(caught.value)
            else:
                assert job.result(timeout=5).parts == (InlineImage(data, "image/png"),)
            pool.submit(plugin.debug, "after-decode").result(timeout=5)
    finally:
        plugin.removeHandler(handler)

    for logs in (caplog.text, separate.getvalue()):
        assert "unrelated-image-marker" in logs
        assert "after-decode" in logs
        assert secret.decode() not in logs
    out, err = capfd.readouterr()
    assert secret.decode() not in out + err + "".join(str(w.message) for w in emitted)
