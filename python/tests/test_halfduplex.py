"""Section 4.4: a device must never transcribe its own loudspeaker."""

from __future__ import annotations

import threading

import numpy as np

from lora_voice.audio import Samples
from lora_voice.speech.halfduplex import TAIL_SECONDS, HalfDuplexGate
from lora_voice.speech.listening import Listener

RATE = 10  # One sample stands for 0.1 s.


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class RecordingRecogniser:
    """Keeps the samples of each line apart."""

    def __init__(self) -> None:
        self.lines: list[list[float]] = [[]]
        self.closed = False
        self.ready = threading.Event()
        self.ready.set()

    def add(self, samples: Samples, sample_rate: int) -> None:
        self.ready.wait()
        self.lines[-1].extend(samples.tolist())

    def finish(self) -> None:
        self.lines.append([])

    def close(self) -> None:
        self.closed = True


def block(value: float, count: int = 1) -> Samples:
    return np.full(count, value, dtype=np.float32)


def test_the_recommended_tail_is_used() -> None:
    assert TAIL_SECONDS == 0.3


def test_gate_is_open_before_the_first_playback() -> None:
    assert HalfDuplexGate(Clock()).accepts(0.0, 1.0)


def test_gate_judges_by_capture_time() -> None:
    clock = Clock()
    gate = HalfDuplexGate(clock)
    with gate.playback():
        clock.now = 105.0
        assert gate.accepts(99.0, 100.0), "recorded before, delivered late"
        assert not gate.accepts(99.5, 100.1), "ends within playback"
        assert not gate.accepts(101.0, 102.0)
        assert not gate.accepts(99.0, 200.0), "spans playback"
    assert not gate.accepts(105.2, 105.5), "within the tail"
    assert gate.accepts(105.3, 105.4)
    assert gate.accepts(99.0, 100.0)


def test_gate_remembers_the_playback_before_the_last_one() -> None:
    """Audio of one message may be processed after the next one has begun."""
    clock = Clock()
    gate = HalfDuplexGate(clock)
    with gate.playback():  # 100.0 to 102.0
        clock.now = 102.0
    clock.now = 103.0
    with gate.playback():  # 103.0 to 104.0
        assert not gate.accepts(100.5, 101.0), "recorded during the first message"
        assert not gate.accepts(102.1, 102.9), "begins within the tail of the first one"
        assert gate.accepts(102.3, 103.0), "recorded between the two"
        clock.now = 104.0
    assert not gate.accepts(100.5, 101.0)
    assert gate.accepts(102.3, 103.0)
    assert gate.accepts(104.3, 104.5)


def test_gate_stays_closed_between_messages_in_quick_succession() -> None:
    clock = Clock()
    gate = HalfDuplexGate(clock)
    with gate.playback():
        clock.now = 101.0
    clock.now = 101.2
    with gate.playback():
        clock.now = 102.0
        assert not gate.accepts(101.0, 101.1)
    assert not gate.accepts(100.5, 100.6), "from the first of both playbacks"
    assert gate.accepts(102.3, 102.4)


def test_gate_reopens_after_failed_playback() -> None:
    clock = Clock()
    gate = HalfDuplexGate(clock)
    try:
        with gate.playback():
            raise OSError
    except OSError:
        pass
    assert gate.accepts(100.4, 100.5)


def listen(clock: Clock) -> tuple[Listener, HalfDuplexGate, RecordingRecogniser]:
    gate = HalfDuplexGate(clock)
    recogniser = RecordingRecogniser()
    listener = Listener(recogniser, gate, lambda error: None)
    listener.start()
    return listener, gate, recogniser


def test_line_begun_before_playback_contains_nothing_of_it() -> None:
    clock = Clock()
    listener, gate, recogniser = listen(clock)
    listener.capture(block(1, 2), RATE, 99.6)
    listener.capture(block(1, 2), RATE, 99.8)
    with gate.playback():
        # The loudspeaker, while the recogniser may still be busy with the above.
        listener.capture(block(-1, 2), RATE, 99.95)
        listener.capture(block(-1, 2), RATE, 100.5)
        clock.now = 101.0
    listener.capture(block(-1, 2), RATE, 101.1)
    listener.capture(block(2, 2), RATE, 101.4)
    listener.close()
    assert recogniser.lines == [[1, 1, 1, 1], [2, 2], []]
    assert recogniser.closed


def test_audio_waiting_for_a_busy_recogniser_is_kept() -> None:
    clock = Clock()
    listener, gate, recogniser = listen(clock)
    recogniser.ready.clear()
    listener.capture(block(1), RATE, 99.8)
    listener.capture(block(2), RATE, 99.9)
    with gate.playback():
        listener.capture(block(-1), RATE, 100.0)
        recogniser.ready.set()
        clock.now = 101.0
    listener.close()
    assert recogniser.lines == [[1, 2], [], []]


def test_silence_before_playback_completes_no_line() -> None:
    clock = Clock()
    listener, gate, recogniser = listen(clock)
    with gate.playback():
        for start in range(100, 110):
            listener.capture(block(-1), RATE, start)
    listener.close()
    assert recogniser.lines == [[], []], "only the one from closing"


def test_full_queue_drops_audio_without_joining_what_surrounds_it() -> None:
    clock = Clock()
    listener, _, recogniser = listen(clock)
    recogniser.ready.clear()
    for _ in range(400):
        listener.capture(block(1), RATE, 90.0)
    recogniser.ready.set()
    while len(recogniser.lines[0]) < 300:
        pass
    listener.capture(block(2), RATE, 99.0)
    listener.close()
    assert len(recogniser.lines[0]) in (300, 301)
    assert recogniser.lines[1:] == [[2], []]


def test_interruption_finishes_the_line_at_once() -> None:
    listener, _, recogniser = listen(Clock())
    listener.interrupt()
    listener.capture(block(1), RATE, 90.0)
    listener.interrupt()
    listener.capture(block(2), RATE, 95.0)
    listener.close()
    assert recogniser.lines == [[1], [2], []]


def test_recogniser_failure_is_reported_and_closing_still_works() -> None:
    errors: list[Exception] = []

    class Broken(RecordingRecogniser):
        def add(self, samples: Samples, sample_rate: int) -> None:
            raise OSError("broken")

    listener = Listener(Broken(), HalfDuplexGate(Clock()), errors.append)
    listener.start()
    for _ in range(400):
        listener.capture(block(1), RATE, 90.0)
    listener.close()
    assert [str(error) for error in errors] == ["broken"]
