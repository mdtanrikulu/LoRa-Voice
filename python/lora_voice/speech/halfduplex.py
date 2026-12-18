"""The half-duplex rule: protocol.md, section 4.4.

A device that listens while it speaks transcribes its own loudspeaker and sends
the text back. The gate decides by the time at which audio was *captured*, not at
which it is processed, so audio that waited in a buffer is judged correctly too.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Final

TAIL_SECONDS: Final = 0.3
"""How long the gate stays closed after playback, for echo and output latency."""


class HalfDuplexGate:
    """Tells which microphone audio was recorded while the device was speaking."""

    def __init__(self, clock: Callable[[], float], tail: float = TAIL_SECONDS) -> None:
        self._clock = clock
        self._tail = tail
        self._lock = threading.Lock()
        self._playing = 0
        self._closed_at = float("-inf")
        self._reopens_at = float("-inf")
        self._opened_at = float("-inf")

    @contextmanager
    def playback(self) -> Iterator[None]:
        """Keep the gate closed while the body plays audio."""
        with self._lock:
            now = self._clock()
            if self._playing == 0 and now >= self._reopens_at:
                self._opened_at = self._reopens_at
                self._closed_at = now
            self._playing += 1
            self._reopens_at = float("inf")
        try:
            yield
        finally:
            with self._lock:
                self._playing -= 1
                if self._playing == 0:
                    self._reopens_at = self._clock() + self._tail

    def accepts(self, start: float, end: float) -> bool:
        """Whether audio captured from ``start`` to ``end`` is free of playback.

        Audio from before the second to last playback is refused, free or not.
        """
        with self._lock:
            between = self._opened_at <= start and end <= self._closed_at
            return between or start >= self._reopens_at
