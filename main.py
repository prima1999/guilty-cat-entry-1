"""Reconstruct the Guilty Cat artwork from its embedded JPEG data.

The picture lives in :mod:`imagedata` as base64 so this module stays readable.
Running it decodes the payload, verifies a 1024x1024 JPEG, and writes it out.
"""

import argparse
import base64
import binascii
import hashlib
import struct
import sys
from pathlib import Path

from imagedata import IMAGE_B64

EXPECTED_SIZE = (1024, 1024)  # (width, height) of the artwork
DEFAULT_OUTPUT = Path("image.jpg")
JPEG_SOI, JPEG_EOI = b"\xff\xd8", b"\xff\xd9"
START_OF_FRAME = frozenset({0xC0, 0xC1, 0xC2})  # baseline/extended/progressive
STANDALONE = frozenset({0x01, *range(0xD0, 0xD8)})  # markers with no segment
START_OF_SCAN = 0xDA


class ImageDataError(ValueError):
    """Raised when the embedded payload is not the expected JPEG."""


def decode_image(encoded: str) -> bytes:
    """Decode the base64 payload, rejecting any stray characters."""
    compact = "".join(encoded.split())
    if not compact:
        raise ImageDataError("embedded image data is empty; nothing to decode")
    try:
        return base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageDataError(f"invalid base64 image data: {exc}") from exc


def jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Return (width, height) by walking the JPEG marker segments."""
    if len(data) < 4 or not data.startswith(JPEG_SOI):
        raise ImageDataError("image data lacks the JPEG SOI (start) marker")
    offset = len(JPEG_SOI)
    while offset + 4 <= len(data):
        if data[offset] != 0xFF:
            raise ImageDataError(f"expected a JPEG marker at byte {offset}")
        marker = data[offset + 1]
        if marker == 0xFF:  # padding byte ahead of a real marker
            offset += 1
            continue
        if marker in STANDALONE:
            offset += 2
            continue
        if marker == START_OF_SCAN:
            break
        (segment_length,) = struct.unpack_from(">H", data, offset + 2)
        if segment_length < 2 or offset + 2 + segment_length > len(data):
            raise ImageDataError(f"bad JPEG segment length at byte {offset}")
        if marker in START_OF_FRAME:
            height, width = struct.unpack_from(">HH", data, offset + 5)
            return width, height
        offset += 2 + segment_length
    raise ImageDataError("no start-of-frame segment before the scan data")


def validate_jpeg(data: bytes) -> tuple[int, int]:
    """Check the SOI/EOI markers and that the picture is 1024x1024."""
    if not data.endswith(JPEG_EOI):
        raise ImageDataError("image data lacks the JPEG EOI (end) marker")
    size = jpeg_dimensions(data)
    if size != EXPECTED_SIZE:
        raise ImageDataError(
            f"expected {EXPECTED_SIZE[0]}x{EXPECTED_SIZE[1]} image, got {size[0]}x{size[1]}"
        )
    return size


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the optional output path and the quiet flag."""
    parser = argparse.ArgumentParser(description="Decode and write the Guilty Cat JPEG (1024x1024).")
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT,
                        help="where to write the image (default: image.jpg)")
    parser.add_argument("-q", "--quiet", action="store_true", help="stay silent on success")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Decode, validate, and write the image; return an exit code."""
    args = parse_args(argv)
    try:
        data = decode_image(IMAGE_B64)
        width, height = validate_jpeg(data)
        if args.output.parent != Path("."):
            args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(data)
    except (ImageDataError, OSError) as exc:
        print(f"guilty-cat: error: {exc}", file=sys.stderr)
        return 1
    if not args.quiet:
        digest = hashlib.sha256(data).hexdigest()
        print(f"wrote {args.output}: {len(data)} bytes, {width}x{height} JPEG, sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
