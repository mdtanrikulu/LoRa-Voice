from __future__ import annotations

import threading
from collections.abc import Generator, Iterable, Sequence

import numpy as np
import pytest

from lora_voice.audio import Samples
from lora_voice.errors import SynthesisCancelledError
from lora_voice.protocol import VoiceProfile
from lora_voice.speech.halfduplex import HalfDuplexGate
from lora_voice.speech.playback import SmoothStart, estimate_seconds
from lora_voice.speech.speaker import Speaker

RATE = 100
NEUTRAL = VoiceProfile.from_embedding([1.0] * 192)
ANN = VoiceProfile.from_embedding([-1.0] * 192)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def generate(clock: Clock, speed: float, seconds: float, taken: list[float]) -> Iterable[Samples]:
    """One-second chunks, generated at ``speed`` times real time."""
    for _ in range(int(seconds)):
        clock.now += 1 / speed
        taken.append(clock.now)
        yield np.zeros(RATE, np.float32)


def held_back(start: SmoothStart, clock: Clock, speed: float, seconds: float) -> float:
    """Audio that was generated before playback could begin."""
    taken: list[float] = []
    chunks = iter(start.apply(generate(clock, speed, seconds, taken), RATE, seconds))
    next(chunks)
    return len(taken)


def test_fast_generation_starts_after_two_chunks_then_at_once() -> None:
    clock = Clock()
    start = SmoothStart(clock)
    assert held_back(start, clock, 3.0, 10) == 2
    assert held_back(start, clock, 3.0, 10) == 1


@pytest.mark.parametrize("speed", [0.25, 0.5, 0.8])
def test_slow_generation_never_runs_dry(speed: float) -> None:
    clock = Clock()
    held = held_back(SmoothStart(clock), clock, speed, 20)
    remaining = 20 - held
    assert held >= remaining / speed - remaining
    assert held < 20


def test_all_chunks_arrive_in_order() -> None:
    chunks = [np.full(RATE, i, np.float32) for i in range(5)]
    for expected in (0.0, 3.0, 100.0):
        assert list(SmoothStart().apply(iter(chunks), RATE, expected)) == chunks
    assert list(SmoothStart().apply(iter([]), RATE, 1.0)) == []


def test_estimates_grow_with_the_text() -> None:
    assert estimate_seconds("Yes.") < 2
    assert estimate_seconds("a" * 120) == pytest.approx(11)
    assert estimate_seconds("語" * 40) == pytest.approx(11)


class FakeVoice:
    sample_rate = RATE

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[float, ...]]] = []
        self.closed = 0

    def stream(
        self, text: str, embedding: Sequence[float], *, cancel: threading.Event | None = None
    ) -> Generator[Samples, None, None]:
        self.calls.append((text, tuple(embedding)))
        try:
            yield np.zeros(RATE, np.float32)
            yield np.ones(RATE, np.float32)
        finally:
            self.closed += 1


class FakePlayer:
    def __init__(self, gate: HalfDuplexGate, clock: Clock) -> None:
        self.gate, self.clock = gate, clock
        self.played: list[int] = []
        self.failure: Exception | None = None

    def play(self, chunks: Iterable[Samples], sample_rate: int) -> None:
        assert not self.gate.accepts(self.clock.now + 5, self.clock.now + 6)
        self.played.append(len(np.concatenate(list(chunks))))
        if self.failure:
            raise self.failure

    def stop(self) -> None:
        pass


@pytest.fixture
def setup() -> tuple[Speaker, FakeVoice, FakePlayer]:
    clock = Clock()
    gate = HalfDuplexGate(clock)
    voice, player = FakeVoice(), FakePlayer(gate, clock)
    return Speaker(voice, player, gate, language="en", neutral=NEUTRAL, clock=clock), voice, player


def test_speaker_prepares_text_and_chooses_the_voice(
    setup: tuple[Speaker, FakeVoice, FakePlayer],
) -> None:
    speaker, voice, player = setup
    speaker.say("Bring 2 <|pad|>", ANN)
    speaker.say("Hi", None)
    assert voice.calls == [("Bring two < pad >", ANN.embedding()), ("Hi", NEUTRAL.embedding())]
    assert player.played == [2 * RATE, 2 * RATE]
    assert player.gate.accepts(5.0, 6.0)


def test_speaker_skips_text_without_words(
    setup: tuple[Speaker, FakeVoice, FakePlayer],
) -> None:
    speaker, voice, _ = setup
    speaker.say("...", ANN)
    assert voice.calls == []


def test_failed_playback_stops_synthesis_and_opens_the_gate(
    setup: tuple[Speaker, FakeVoice, FakePlayer],
) -> None:
    speaker, voice, player = setup
    player.failure = OSError("unplugged")
    with pytest.raises(OSError, match="unplugged"):
        speaker.say("Hi", None)
    assert voice.closed == 1
    assert player.gate.accepts(5.0, 6.0)


def test_stopping_cancels_speech_that_is_not_audible_yet(
    setup: tuple[Speaker, FakeVoice, FakePlayer], monkeypatch: pytest.MonkeyPatch
) -> None:
    speaker, voice, player = setup
    preparing = threading.Event()

    def stream(
        text: str, embedding: Sequence[float], *, cancel: threading.Event
    ) -> Generator[Samples, None, None]:
        preparing.set()
        assert cancel.wait(10), "not cancelled"
        raise SynthesisCancelledError("cancelled")
        yield

    monkeypatch.setattr(voice, "stream", stream)

    def stop() -> None:
        preparing.wait(10)
        speaker.stop()

    threading.Thread(target=stop).start()
    with pytest.raises(SynthesisCancelledError):
        speaker.say("Hi", None)
    assert player.played == []


def test_nothing_is_said_after_stopping(
    setup: tuple[Speaker, FakeVoice, FakePlayer],
) -> None:
    speaker, voice, _ = setup
    speaker.stop()
    speaker.say("Hi", None)
    assert voice.calls == []
