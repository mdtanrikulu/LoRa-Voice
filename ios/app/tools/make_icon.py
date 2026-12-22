#!/usr/bin/env python3
"""Draws the icon of the app: the mark of LoRa-Voice, five bars in the colour of the sun on ink.

    python3 ios/app/tools/make_icon.py

It writes Resources/Assets.xcassets/AppIcon.appiconset/AppIcon.png, 1024 pixels wide and high and without
transparency, which is what Xcode makes every size of the icon from. The picture is the one of the Android app
(android/app/src/main/res/drawable/ic_launcher_foreground.xml): run this again if the mark changes.
"""

import struct
import zlib
from pathlib import Path

ICON = Path(__file__).resolve().parent.parent / "Resources/Assets.xcassets/AppIcon.appiconset/AppIcon.png"
SIZE = 1024
INK = (0x0B, 0x2B, 0x33)
SUN = (0xFF, 0xCF, 0x33)

# The mark is drawn for a square of 32: where each bar stands, and from where to where it reaches.
BARS = [(6, 13, 19), (11, 8, 24), (16, 11, 21), (21, 6, 26), (26, 13, 19)]
BAR_WIDTH = 3
# How much of the icon the square of the mark takes, as in the part of the Android icon that is always seen.
SHARE = 54.4 / 72


def row(y: int, bars: list) -> bytes:
    """One line of the picture. A pixel at the edge of a bar is mixed by how much of it the bar covers."""
    line = bytearray(INK * SIZE)
    for x, top, bottom, radius in bars:
        nearest = min(max(y + 0.5, top), bottom)
        for column in range(max(0, int(x - radius - 1)), min(SIZE, int(x + radius + 2))):
            distance = ((column + 0.5 - x) ** 2 + (y + 0.5 - nearest) ** 2) ** 0.5 - radius
            cover = min(max(0.5 - distance, 0.0), 1.0)
            if cover > 0:
                line[3 * column:3 * column + 3] = bytes(
                    round(ink + (sun - ink) * cover) for ink, sun in zip(INK, SUN)
                )
    return bytes(line)


def chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def main() -> None:
    unit = SIZE * SHARE / 32
    middle = SIZE / 2
    bars = [
        (middle + (x - 16) * unit, middle + (top - 16) * unit, middle + (bottom - 16) * unit, BAR_WIDTH * unit / 2)
        for x, top, bottom in BARS
    ]
    # Every line starts with the kind of filter it uses, which is none.
    pixels = b"".join(b"\x00" + row(y, bars) for y in range(SIZE))
    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels, 9)) + chunk(b"IEND", b"")
    ICON.parent.mkdir(parents=True, exist_ok=True)
    ICON.write_bytes(png)


if __name__ == "__main__":
    main()
