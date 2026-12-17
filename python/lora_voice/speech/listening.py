"""From the microphone to the recogniser, through the half-duplex gate."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import Any, Final, Protocol

import numpy as np

from ..audio import MAX_RECORDING_SECONDS, Samples
from ..errors import AudioError
from .devices import find_device, import_sounddevice, refresh_devices
from .halfduplex import HalfDuplexGate

logger = logging.getLogger(__name__)

_SAMPLE_RATE: Final = 16_000
_BLOCK_SECONDS: Final = 0.1
_MAX_QUEUED_BLOCKS: Final = 300
_CHECK_SECONDS: Final = 1.0
_SILENT_SECONDS: Final = 3.0
"""How long blocks may be missing before the microphone counts as gone."""
_REOPEN_SECONDS: Final = 2.0
_MAX_INPUT_LATENCY: Final = 2.0
_CLOSE_TIMEOUT: Final = 2.0


class Recogniser(Protocol):
    """Turns a stream of audio into lines of text."""

    def add(self, samples: Samples, sample_rate: int) -> None:
        """Process audio that follows directly on what was added before."""
        ...

    def finish(self) -> None:
        """Complete the current line; the next audio is unrelated to it."""
        ...

    def close(self) -> None: ...


class Listener:
    """Feeds captured audio to a recogniser on a worker thread.

    Audio recorded during playback is discarded. The line that was being spoken
    when playback began is completed from what was heard until then, so the
    loudspeaker can never end up in the middle of a transcript.
    """

    def __init__(
        self,
        recogniser: Recogniser,
        gate: HalfDuplexGate,
        on_error: Callable[[Exception], None],
    ) -> None:
        self._recogniser = recogniser
        self._gate = gate
        self._on_error = on_error
        # An item is audio, None to finish the line, or False to end the thread.
        self._queue: queue.Queue[tuple[Samples, int] | bool | None] = queue.Queue(
            _MAX_QUEUED_BLOCKS
        )
        self._line_open = False
        # Set when audio is missing after the open line, which must then be finished.
        self._gap = False
        self._thread = threading.Thread(target=self._run, name="lora-voice-listen", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def capture(self, samples: Samples, sample_rate: int, start: float) -> None:
        """Accept a block recorded from time ``start`` on. Never blocks."""
        usable = self._gate.accepts(start, start + len(samples) / sample_rate)
        if not usable:
            self._gap = True
        self._finish_line()
        if usable and not self._gap:
            if self._offer((samples, sample_rate)):
                self._line_open = True
            else:
                self._gap = True
                logger.warning("speech recognition is too slow, audio was dropped")

    def interrupt(self) -> None:
        """Finish the line because recording has stopped. Not during :meth:`capture`."""
        self._gap = True
        self._finish_line()

    def _finish_line(self) -> None:
        if self._gap and (not self._line_open or self._offer(None)):
            self._gap = self._line_open = False

    def _offer(self, item: tuple[Samples, int] | None) -> bool:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            return False
        return True

    def close(self) -> None:
        """Process what has been captured, then release the recogniser."""
        if self._thread.is_alive():
            self._queue.put(False)
            self._thread.join()
        self._recogniser.close()

    def _run(self) -> None:
        try:
            while (item := self._queue.get()) is not False:
                if isinstance(item, tuple):
                    self._recogniser.add(*item)
                else:
                    self._recogniser.finish()
            self._recogniser.finish()
        except Exception as error:
            self._on_error(error)
            # Keep emptying the queue so that close() does not block.
            while self._queue.get() is not False:
                pass


class Microphone:
    """Captures from a sound card into a :class:`Listener`.

    A microphone that is unplugged or stops delivering audio is reported to
    ``on_notice`` and opened again as soon as that works.
    """

    def __init__(
        self,
        listener: Listener,
        clock: Callable[[], float],
        device: str = "",
        on_notice: Callable[[str], None] = logger.warning,
    ) -> None:
        self._listener = listener
        self._clock = clock
        self._device = device
        self._notice = on_notice
        self._sounddevice = import_sounddevice()
        self._closing = threading.Event()
        # Set when the stream ended or the microphone is being closed.
        self._wake = threading.Event()
        self._last_block = 0.0
        self._has_audio = False
        self._rate = 0
        self._stream = self._open()
        self._thread = threading.Thread(
            target=self._supervise, name="lora-voice-microphone", daemon=True
        )

    def start(self) -> None:
        self._start_stream()
        self._thread.start()

    def close(self) -> None:
        self._closing.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(_CLOSE_TIMEOUT)
        self._stream.close()

    def _open(self) -> Any:
        index = find_device(self._sounddevice, self._device, "input")
        stream, self._rate = _open_input(self._sounddevice, index, self._receive, self._wake.set)
        return stream

    def _start_stream(self) -> None:
        self._has_audio = False
        self._last_block = time.monotonic()
        try:
            self._stream.start()
        except self._sounddevice.PortAudioError as error:
            raise AudioError(f"cannot start the microphone: {error}") from error

    def _supervise(self) -> None:
        lost = False
        while not self._closing.is_set():
            ended = self._wake.wait(_CHECK_SECONDS)
            # Some drivers do not report that a device has gone, audio just stops.
            if not ended and time.monotonic() - self._last_block < _SILENT_SECONDS:
                if lost and self._has_audio:
                    lost = False
                    self._notice("The microphone works again.")
                continue
            if self._closing.is_set():
                return
            self._stream.close()
            if not lost:
                lost = True
                self._listener.interrupt()
                self._notice("The microphone stopped working, trying to open it again.")
            if not self._closing.wait(_REOPEN_SECONDS):
                self._reopen()

    def _reopen(self) -> None:
        # The stream that was closed has set this.
        self._wake.clear()
        try:
            refresh_devices(self._sounddevice)
            self._stream = self._open()
            if not self._closing.is_set():
                self._start_stream()
        except Exception as error:
            # PortAudio has no common exception type for devices that vanish.
            logger.info("cannot open the microphone yet: %s", error)
            self._wake.set()
        if self._closing.is_set():
            self._stream.close()

    def _receive(self, data: Any, frames: int, timing: Any, status: Any) -> None:
        self._last_block = time.monotonic()
        self._has_audio = True
        if status:
            logger.info("microphone: %s", status)
        # Not every driver reports when a block was recorded.
        age = timing.currentTime - timing.inputBufferAdcTime if timing.inputBufferAdcTime else 0.0
        age = max(age, frames / self._rate)
        self._listener.capture(data[:, 0].copy(), self._rate, self._clock() - age)


def record(
    seconds: float, device: str = "", *, stop: threading.Event | None = None
) -> tuple[Samples, int]:
    """Record ``seconds`` of audio, or less if ``stop`` is set."""
    sounddevice = import_sounddevice()
    index = find_device(sounddevice, device, "input")
    blocks: list[Samples] = []
    done = stop or threading.Event()

    def receive(data: Any, _frames: int, _timing: Any, _status: Any) -> None:
        blocks.append(data[:, 0].copy())

    seconds = min(seconds, MAX_RECORDING_SECONDS)
    stream, rate = _open_input(sounddevice, index, receive)
    # Blocks arrive some time after they were spoken, so a clock alone would cut the end off.
    deadline = time.monotonic() + seconds + _MAX_INPUT_LATENCY
    try:
        with stream:
            while sum(map(len, blocks)) < seconds * rate and time.monotonic() < deadline:
                if done.wait(_BLOCK_SECONDS):
                    break
    except sounddevice.PortAudioError as error:
        raise AudioError(f"recording failed: {error}") from error
    if not blocks:
        raise AudioError("the microphone delivered no audio")
    return np.concatenate(blocks), rate


def _open_input(
    sounddevice: Any, device: int, callback: Any, on_end: Callable[[], None] | None = None
) -> tuple[Any, int]:
    """Open a microphone at 16 kHz, or at its own rate if it cannot do that."""
    native = int(sounddevice.query_devices(device)["default_samplerate"])
    failure: Exception | None = None
    for rate in (_SAMPLE_RATE, native):
        try:
            stream = sounddevice.InputStream(
                samplerate=rate,
                blocksize=int(rate * _BLOCK_SECONDS),
                device=device,
                channels=1,
                dtype="float32",
                callback=callback,
                finished_callback=on_end,
            )
        except sounddevice.PortAudioError as error:
            failure = error
        else:
            return stream, rate
    raise AudioError(f"cannot open the microphone: {failure}") from failure
