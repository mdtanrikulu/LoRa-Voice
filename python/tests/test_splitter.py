from __future__ import annotations

import re
from typing import Any

import pytest
from conftest import load_core
from hypothesis import given
from hypothesis import strategies as st

from lora_voice.protocol import MAX_TEXT_BYTES, split_text

SPLITS = load_core("test-vectors.json")["splits"]

# Mostly characters the algorithm treats specially, of one to four bytes.
texts = st.text(st.sampled_from("ab. !?…。？\t 　üд語😀") | st.characters(codec="utf-8"))
WHITESPACE = re.compile("[\t-\r \x85\xa0  　]+")


@pytest.mark.parametrize("vector", SPLITS, ids=lambda vector: vector["name"])
def test_vectors(vector: dict[str, Any]) -> None:
    assert split_text(vector["text"], vector["limit"]) == vector["messages"]


def test_default_limit_is_the_radio_payload() -> None:
    assert list(map(len, split_text("a" * 500))) == [MAX_TEXT_BYTES, MAX_TEXT_BYTES, 100]


@given(texts, st.integers(4, 40))
def test_messages_are_valid(text: str, limit: int) -> None:
    for message in split_text(text, limit):
        assert 0 < len(message.encode()) <= limit
        assert message == message.strip(" ")


@given(texts, st.integers(4, 40))
def test_nothing_but_whitespace_is_lost(text: str, limit: int) -> None:
    assert "".join(split_text(text, limit)).replace(" ", "") == WHITESPACE.sub("", text)


@given(texts, st.integers(4, 40))
def test_every_message_is_final(text: str, limit: int) -> None:
    """Receivers that split again get the same messages."""
    for message in split_text(text, limit):
        assert split_text(message, limit) == [message]


@given(texts, st.integers(4, 40))
def test_agrees_with_the_specification_read_literally(text: str, limit: int) -> None:
    assert split_text(text, limit) == literal_split(text, limit)


def literal_split(text: str, limit: int) -> list[str]:
    """Section 6 step by step, without regard to speed."""
    messages = []
    while text := WHITESPACE.sub(" ", text).strip(" "):
        prefixes = [text[:i] for i in range(1, len(text) + 1) if len(text[:i].encode()) <= limit]
        longest = prefixes[-1]
        if longest == text:
            messages.append(text)
            break
        sentences = [
            prefix
            for prefix in prefixes
            if len(prefix.encode()) * 2 >= limit
            and (
                prefix[-1] in "。！？"
                or (prefix[-1] in ".!?…" and text[len(prefix) :].startswith(" "))
            )
        ]
        if sentences:
            part = sentences[-1]
        elif text[len(longest)] == " " or " " not in longest:
            part = longest
        else:
            part = longest[: longest.rindex(" ")]
        messages.append(part)
        text = text[len(part) :]
    return messages


def test_limit_must_fit_every_character() -> None:
    with pytest.raises(ValueError, match="at least 4"):
        split_text("text", 3)


def test_unpaired_surrogates_are_rejected() -> None:
    with pytest.raises(ValueError, match="surrogates"):
        split_text("a\ud800b")
