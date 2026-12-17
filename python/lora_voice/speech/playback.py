"""Playing synthesised speech."""

from __future__ import annotations

import threading
import time
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Final, Protocol

import numpy as np

from ..audio import Samples
from ..errors import AudioError
from .devices import find_device, import_sounddevice, open_stream

_WRITE_SECONDS: Final = 0.1


class Player(Protocol):
    """Plays audio and returns when it has been heard."""

    def play(self, chunks: Iterable[Samples], sample_rate: int) -> None: ...

    def stop(self) -> None:
        """Interrupt playback, now and for good."""
        ...


class SoundCardPlayer:
    """Plays through a sound card."""

    def __init__(self, device: str = "") -> None:
        self._sounddevice = import_sounddevice()
        self._device = device
        find_device(self._sounddevice, device, "output")  # Reports a wrong name now.
        self._stopped = threading.Event()

    def play(self, chunks: Iterable[Samples], sample_rate: int) -> None:
        with open_stream():
            self._play(chunks, sample_rate)

    def _play(self, chunks: Iterable[Samples], sample_rate: int) -> None:
        # Looked up every time, because numbers change when devices come and go.
        device = find_device(self._sounddevice, self._device, "output")
        stream: Any = None
        try:
            for chunk in chunks:
                if stream is None:
                    # Opened late, so that other programs can use the device while
                    # the first audio is being generated.
                    stream = self._sounddevice.OutputStream(
                        samplerate=sample_rate, channels=1, dtype="float32", device=device
                    )
                    stream.start()
                # Written in short pieces to react to stop() quickly.
                for start in range(0, len(chunk), int(sample_rate * _WRITE_SECONDS)):
                    if self._stopped.is_set():
                        stream.abort()
                        return
                    piece = chunk[start : start + int(sample_rate * _WRITE_SECONDS)]
                    stream.write(np.ascontiguousarray(piece))
            if stream is not None:
                stream.stop()
        except self._sounddevice.PortAudioError as error:
            raise AudioError(f"playback failed: {error}") from error
        finally:
            if stream is not None:
                stream.close()

    def stop(self) -> None:
        self._stopped.set()


class SmoothStart:
    """Delays playback just long enough that it will not run dry.

    A computer that generates speech slower than it is spoken would otherwise
    pause within sentences. The speed of one message predicts that of the next.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._speed: float | None = None

    def apply(
        self, chunks: Iterable[Samples], sample_rate: int, expected_seconds: float
    ) -> Iterator[Samples]:
        """Yield ``chunks`` unchanged, holding the first ones back if necessary.

        ``chunks`` has to be produced independently of how fast it is consumed.
        """
        source = iter(chunks)
        held: list[Samples] = []
        buffered = generated = 0.0
        started = 0.0
        for chunk in source:
            now = self._clock()
            seconds = len(chunk) / sample_rate
            if held:
                # The first chunk also took the time to read the prompt.
                generated += seconds
                self._speed = generated / max(now - started, 1e-6)
            else:
                started = now
            held.append(chunk)
            buffered += seconds
            if self._speed is not None:
                remaining = max(0.0, expected_seconds - buffered)
                if buffered >= remaining * (1 / self._speed - 1):
                    break
        yield from held
        yield from source


def estimate_seconds(text: str) -> float:
    """A generous guess at how long it takes to say ``text``."""
    wide = sum(unicodedata.east_asian_width(char) in "WF" for char in text)
    return 1.0 + (len(text) - wide) / 12 + wide / 4
