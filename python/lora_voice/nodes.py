"""Node numbers and their written form, ``!a1b2c3d4``."""

from __future__ import annotations

from .protocol import BROADCAST


def format_node(number: int) -> str:
    """Write a node number the way Meshtastic does."""
    return f"!{number:08x}"


def parse_node(text: str) -> int:
    """Read ``!a1b2c3d4``, ``0xa1b2c3d4`` or a decimal number.

    Raises :class:`ValueError` for anything that is not the number of one node.
    """
    text = text.strip()
    try:
        number = int(text[1:], 16) if text.startswith("!") else int(text, 0)
    except ValueError:
        raise ValueError(f"{text!r} is not a node number such as !a1b2c3d4") from None
    if not 0 < number < BROADCAST:
        raise ValueError(f"{text!r} is not the number of a single node")
    return number
