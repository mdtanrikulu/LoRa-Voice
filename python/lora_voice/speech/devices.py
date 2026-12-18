"""Finding sound cards."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal, TypeAlias

from ..errors import AudioError

Direction: TypeAlias = Literal["input", "output"]


_lock = threading.Lock()
_streams = 0


@contextmanager
def open_stream() -> Iterator[None]:
    """Keep :func:`refresh_devices` from closing a stream that is open meanwhile."""
    global _streams
    with _lock:
        _streams += 1
    try:
        yield
    finally:
        with _lock:
            _streams -= 1


def refresh_devices(sounddevice: Any) -> None:
    """Find devices that were connected since the program started.

    PortAudio lists devices only when it is initialised, and ending it closes every
    stream. So this does nothing while sound is being played.
    """
    with _lock:
        if _streams == 0:
            sounddevice._terminate()
            sounddevice._initialize()


def import_sounddevice() -> Any:
    """Import sounddevice, which opens PortAudio while it is being imported."""
    try:
        import sounddevice
    except OSError as error:
        raise AudioError(
            f"audio is not available: {error}",
            "On Debian, Ubuntu and Raspberry Pi OS: sudo apt install libportaudio2",
        ) from error
    return sounddevice


def find_device(sounddevice: Any, name: str, direction: Direction) -> int:
    """Return the index of the device called ``name``, or of the default device."""
    what = "microphone" if direction == "input" else "loudspeaker"
    try:
        info = sounddevice.query_devices(name or None, direction)
    except (ValueError, sounddevice.PortAudioError) as error:
        if name:
            raise AudioError(
                f"no {what} matches {name!r}",
                "Run 'lora-voice doctor' for a list of devices.",
            ) from error
        raise AudioError(f"no {what} found", "Connect one, or check the sound settings.") from error
    return int(info["index"])


def list_devices(sounddevice: Any, direction: Direction) -> list[str]:
    """Names of all devices for one direction."""
    key = f"max_{direction}_channels"
    return [str(info["name"]) for info in sounddevice.query_devices() if info[key] > 0]
