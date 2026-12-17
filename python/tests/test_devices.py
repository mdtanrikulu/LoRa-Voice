"""Microphone and loudspeaker on a simulated sound card."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from lora_voice.audio import Samples
from lora_voice.errors import AudioError
from lora_voice.speech import listening, playback
from lora_voice.speech.devices import refresh_devices
from lora_voice.speech.listening import Microphone, record
from lora_voice.speech.playback import SoundCardPlayer


class PortAudioError(Exception):
    pass


class SoundCard:
    """Stands in for the sounddevice module. Only supports 48 kHz."""

    PortAudioError = PortAudioError

    def __init__(self) -> None:
        self.inputs: list[InputStream] = []
        self.outputs: list[OutputStream] = []
        self.broken = False
        self.initialised = 1

    def _terminate(self) -> None:
        self.initialised -= 1

    def _initialize(self) -> None:
        self.initialised += 1
        self.refreshes += 1

    refreshes = 0

    def query_devices(self, device: Any = None, kind: str | None = None) -> dict[str, Any]:
        if isinstance(device, str) and device != "Card":
            raise ValueError("No device matching")
        return {"name": "Card", "index": 7, "default_samplerate": 48_000.0}

    def InputStream(self, **options: Any) -> InputStream:  # noqa: N802
        if self.broken or options["samplerate"] != 48_000:
            raise PortAudioError("Invalid sample rate")
        self.inputs.append(InputStream(options))
        return self.inputs[-1]

    def OutputStream(self, **options: Any) -> OutputStream:  # noqa: N802
        if self.broken:
            raise PortAudioError("Device unavailable")
        self.outputs.append(OutputStream(options))
        return self.outputs[-1]


class InputStream:
    def __init__(self, options: dict[str, Any]) -> None:
        self.options = options
        self.state = "open"

    def start(self) -> None:
        self.state = "started"
        block = np.full((4800, 1), 0.5, np.float32)
        for captured_at in (9.5, 0.0):  # 0 means that the driver does not know.
            timing = SimpleNamespace(currentTime=10.0, inputBufferAdcTime=captured_at)
            self.options["callback"](block, 4800, timing, "")

    def close(self) -> None:
        self.state = "closed"

    def __enter__(self) -> None:
        self.start()

    def __exit__(self, *_: object) -> None:
        self.close()


class OutputStream:
    def __init__(self, options: dict[str, Any]) -> None:
        self.options = options
        self.calls: list[str] = []
        self.written: list[Samples] = []

    def write(self, samples: Samples) -> None:
        self.written.append(samples)

    def __getattr__(self, name: str) -> Callable[[], None]:
        return lambda: self.calls.append(name)


@pytest.fixture
def card(monkeypatch: pytest.MonkeyPatch) -> SoundCard:
    card = SoundCard()
    monkeypatch.setattr(listening, "import_sounddevice", lambda: card)
    monkeypatch.setattr(playback, "import_sounddevice", lambda: card)
    return card


def test_microphone_tells_when_audio_was_recorded(card: SoundCard) -> None:
    blocks: list[tuple[int, int, float]] = []
    listener: Any = SimpleNamespace(
        capture=lambda samples, rate, start: blocks.append((len(samples), rate, start))
    )
    microphone = Microphone(listener, lambda: 100.0)
    assert blocks == []
    microphone.start()
    assert blocks == [(4800, 48_000, 99.5), (4800, 48_000, 99.9)]
    microphone.close()
    assert card.inputs[0].state == "closed"
    assert card.inputs[0].options["device"] == 7


def test_record(card: SoundCard) -> None:
    stop = threading.Event()
    stop.set()
    samples, rate = record(30, stop=stop)
    assert (len(samples), rate) == (9600, 48_000)
    assert card.inputs[0].state == "closed"


def test_record_returns_the_full_length(card: SoundCard, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first block takes its time, and the end must not be cut off for it."""
    start = InputStream.start
    monkeypatch.setattr(
        InputStream, "start", lambda self: threading.Timer(0.3, start, [self]).start()
    )
    samples, rate = record(0.15)
    assert len(samples) >= 0.15 * rate


def test_device_errors_are_explained(card: SoundCard) -> None:
    with pytest.raises(AudioError, match="no microphone matches 'USB'"):
        record(1, "USB")
    with pytest.raises(AudioError, match="no loudspeaker matches 'USB'"):
        SoundCardPlayer("USB")
    card.broken = True
    with pytest.raises(AudioError, match="cannot open the microphone"):
        record(1)
    with pytest.raises(AudioError, match="Device unavailable"):
        SoundCardPlayer().play([np.zeros(10, np.float32)], 1000)


def test_playback_waits_for_the_end(card: SoundCard) -> None:
    audio = [np.arange(250, dtype=np.float32), np.arange(10, dtype=np.float32)]
    SoundCardPlayer().play(audio, 1000)
    (stream,) = card.outputs
    np.testing.assert_array_equal(np.concatenate(stream.written), np.concatenate(audio))
    assert max(map(len, stream.written)) == 100
    assert stream.calls == ["start", "stop", "close"]


def test_nothing_is_opened_without_audio(card: SoundCard) -> None:
    SoundCardPlayer().play([], 1000)
    assert card.outputs == []


def test_stopping_interrupts_playback(card: SoundCard) -> None:
    player = SoundCardPlayer()
    player.stop()
    player.play([np.zeros(1000, np.float32)], 1000)
    (stream,) = card.outputs
    assert stream.written == []
    assert stream.calls == ["start", "abort", "close"]


class Interruptions:
    """A listener that counts."""

    def __init__(self) -> None:
        self.blocks = self.interruptions = 0

    def capture(self, samples: Samples, rate: int, start: float) -> None:
        self.blocks += 1

    def interrupt(self) -> None:
        self.interruptions += 1


@pytest.mark.parametrize("driver_reports_it", [True, False])
def test_lost_microphone_is_reported_and_opened_again(
    card: SoundCard, monkeypatch: pytest.MonkeyPatch, driver_reports_it: bool
) -> None:
    monkeypatch.setattr(listening, "_CHECK_SECONDS", 0.02)
    monkeypatch.setattr(listening, "_REOPEN_SECONDS", 0.02)
    monkeypatch.setattr(listening, "_SILENT_SECONDS", 60 if driver_reports_it else 0.2)
    notices: queue.Queue[str] = queue.Queue()
    listener: Any = Interruptions()
    microphone = Microphone(listener, lambda: 100.0, on_notice=notices.put)
    microphone.start()
    card.broken = True
    if driver_reports_it:
        card.inputs[0].options["finished_callback"]()
    assert "stopped working" in notices.get(timeout=10)
    assert listener.interruptions == 1
    time.sleep(0.2)
    assert notices.empty(), "failed attempts are not reported"
    monkeypatch.setattr(listening, "_SILENT_SECONDS", 60)
    card.broken = False
    assert "works again" in notices.get(timeout=10)
    assert card.inputs[0].state == "closed"
    assert card.inputs[1].state == "started"
    assert listener.blocks == 4
    assert card.initialised == 1
    assert card.refreshes > 1
    microphone.close()
    assert card.inputs[-1].state == "closed"
    assert not microphone._thread.is_alive()


def test_devices_are_not_refreshed_during_playback(card: SoundCard) -> None:
    def chunks() -> Iterator[Samples]:
        refresh_devices(card)
        assert card.refreshes == 0, "this would cut off the sound"
        yield np.zeros(10, np.float32)

    SoundCardPlayer().play(chunks(), 1000)
    refresh_devices(card)
    assert card.refreshes == 1


def test_microphone_that_cannot_be_started_is_explained(
    card: SoundCard, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(stream: InputStream) -> None:
        raise PortAudioError("Device unavailable")

    monkeypatch.setattr(InputStream, "start", fail)
    listener: Any = Interruptions()
    microphone = Microphone(listener, lambda: 100.0)
    with pytest.raises(AudioError, match="cannot start the microphone"):
        microphone.start()
    microphone.close()
