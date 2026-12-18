"""Saying a message aloud in somebody's voice."""

from __future__ import annotations

import threading
from collections.abc import Callable
from itertools import chain

from ..protocol import VoiceProfile
from .halfduplex import HalfDuplexGate
from .playback import Player, SmoothStart, estimate_seconds
from .synthesis import Voice
from .text import SpeechText


class Speaker:
    """Joins text preparation, synthesis and playback, and minds the microphone."""

    def __init__(
        self,
        voice: Voice,
        player: Player,
        gate: HalfDuplexGate,
        *,
        language: str,
        neutral: VoiceProfile,
        clock: Callable[[], float],
    ) -> None:
        self._voice = voice
        self._player = player
        self._gate = gate
        self._text = SpeechText(language)
        self._neutral = neutral
        self._start = SmoothStart(clock)
        self._stopped = threading.Event()

    def say(self, text: str, profile: VoiceProfile | None) -> None:
        """Speak ``text`` and return when it has been heard.

        Without a profile the neutral voice speaks. Text with nothing to say in it,
        such as bare punctuation, is skipped, and so is everything after :meth:`stop`.
        """
        words = self._text.prepare(text)
        if not words or self._stopped.is_set():
            return
        rate = self._voice.sample_rate
        embedding = (profile or self._neutral).embedding()
        stream = self._voice.stream(words, embedding, cancel=self._stopped)
        try:
            chunks = self._start.apply(stream, rate, estimate_seconds(words))
            first = next(chunks, None)
            if first is not None:
                # Only now does sound come out; until here the user may go on talking.
                with self._gate.playback():
                    self._player.play(chain((first,), chunks), rate)
        finally:
            stream.close()

    def stop(self) -> None:
        """Interrupt what is being said or prepared, for good."""
        self._stopped.set()
        self._player.stop()
