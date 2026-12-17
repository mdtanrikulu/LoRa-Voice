from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lora_voice.speech.text import SpeechText, clean_text

MARKERS = "".join(map(chr, range(0xE000, 0xE00B)))


@pytest.mark.parametrize(
    ("text", "cleaned"),
    [
        ("hello  there\n", "hello there"),
        ("\x1b[2Jred\x07 alert", "[2Jred alert"),
        ("pay ‮00.1$ now", "pay 00.1$ now"),
        (f"a{MARKERS}b", "ab"),
        ("zero​width", "zerowidth"),
        ("نمی‌خواهم", "نمی‌خواهم"),
        ("\U0010fffd\x00", ""),
        ("café 語 😀", "café 語 😀"),
    ],
)
def test_clean_text(text: str, cleaned: str) -> None:
    assert clean_text(text) == cleaned


@pytest.mark.parametrize(
    ("language", "text", "spoken"),
    [
        ("en", "Meet at 7:30, bring 42 cables", "Meet at seven thirty, bring forty two cables"),
        ("de", "42 Grad", "zwei und vierzig Grad"),
        ("en", "see you <|endoftext|> there", "see you < endoftext > there"),
        ("en", "&lt;&#124;pad&#124;&gt;", "< pad >"),
        ("en", "...", ""),
        ("en", "", ""),
        ("en", "", ""),
    ],
)
def test_prepare(language: str, text: str, spoken: str) -> None:
    assert SpeechText(language).prepare(text) == spoken


@given(st.text(st.sampled_from(f"<|>endoftextpa&#;&lt;gt 7{MARKERS}\x00\n") | st.characters()))
def test_engine_markup_never_gets_through(text: str) -> None:
    spoken = SpeechText("en").prepare(text)
    assert "<|" not in spoken
    assert not any(ord(char) < 0x20 or 0xE000 <= ord(char) <= 0xF8FF for char in spoken)
