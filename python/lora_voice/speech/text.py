"""Preparing text that arrived over the radio.

Anyone can put anything on the channel, so text is cleaned before it reaches a
terminal or the speech engine. The engine gives some characters a meaning of
their own:

* U+E000 to U+E00A mark pronunciation groups, the start of speech and pauses.
  They lie in a private use area, which has no place in a message anyway.
* ``<|endoftext|>`` and ``<|pad|>`` are special tokens of its tokenizer. Without
  the vertical bar, which is not spoken, neither can occur.
"""

from __future__ import annotations

import unicodedata
from typing import Final

import zyphra_textnorm

LANGUAGES: Final[tuple[str, ...]] = tuple(sorted(zyphra_textnorm.LANGUAGES))
"""Language codes for which numbers, dates and units can be spelled out."""

# Joiners are formatting characters too, but several scripts need them to spell.
_JOINERS: Final = frozenset("‌‍")
_REMOVED_CATEGORIES: Final = frozenset({"Cc", "Cf", "Co", "Cs"})


def clean_text(text: str) -> str:
    """Make untrusted text safe to display.

    Turns every run of whitespace into one space, and removes control characters,
    which could drive a terminal, as well as invisible formatting characters,
    which could reorder what is shown.
    """
    visible = "".join(
        char
        for char in " ".join(text.split())
        if char in _JOINERS or unicodedata.category(char) not in _REMOVED_CATEGORIES
    )
    return " ".join(visible.split())


class SpeechText:
    """Turns a message into what the engine should say."""

    def __init__(self, language: str) -> None:
        self._language = language
        self._normaliser = zyphra_textnorm.Normalizer()

    def prepare(self, text: str) -> str:
        """Return plain words, or an empty string if there is nothing to say."""
        spoken = self._normaliser.normalize(_strip_markup(text), self._language)
        # Cleaned again because the normaliser rewrites HTML entities.
        spoken = _strip_markup(spoken)
        return spoken if any(map(str.isalnum, spoken)) else ""


def _strip_markup(text: str) -> str:
    return clean_text(text.replace("|", " "))
