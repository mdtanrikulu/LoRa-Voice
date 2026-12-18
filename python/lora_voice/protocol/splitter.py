"""Splitting text into messages: protocol.md, section 6."""

from __future__ import annotations

from typing import Final

MAX_TEXT_BYTES: Final = 200
"""The longest text that fits into an encrypted direct message."""

# str.split() and str.isspace() accept more characters than the specification.
_WHITESPACE: Final = dict.fromkeys(
    [*range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x2028, 0x2029, 0x3000], " "
)
_TERMINATORS: Final = frozenset(".!?…")
_WIDE_TERMINATORS: Final = frozenset("。！？")


def split_text(text: str, limit: int = MAX_TEXT_BYTES) -> list[str]:
    """Split ``text`` into messages of at most ``limit`` UTF-8 bytes.

    Cuts after a sentence if possible, else between words, else between code
    points. Every implementation returns the same messages for the same text.

    Raises :class:`ValueError` for a limit below 4 or unpaired surrogates.
    """
    if limit < 4:
        raise ValueError("limit must be at least 4")
    if any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        raise ValueError("text contains unpaired surrogates")

    text = " ".join(filter(None, text.translate(_WHITESPACE).split(" ")))
    messages: list[str] = []
    start = 0
    while start < len(text):
        cut = _find_cut(text, start, limit)
        messages.append(text[start:cut])
        start = cut + 1 if text[cut : cut + 1] == " " else cut
    return messages


def _find_cut(text: str, start: int, limit: int) -> int:
    """Return the index at which the message that begins at ``start`` ends."""
    size = 0
    end = start
    sentence_end = word_end = None
    while end < len(text):
        char = text[end]
        size += len(char.encode())
        if size > limit:
            break
        if char == " ":
            word_end = end
        end += 1
        if 2 * size >= limit and (
            char in _WIDE_TERMINATORS or (char in _TERMINATORS and text[end : end + 1] == " ")
        ):
            sentence_end = end
    else:
        return end

    if sentence_end is not None:
        return sentence_end
    if text[end] == " " or word_end is None:
        return end
    return word_end
