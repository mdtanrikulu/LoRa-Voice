"""The real speech engine and recogniser.

Run ``lora-voice models download`` first, then set ``LORAVOICE_MODELS_DIR`` to the
directory that ``lora-voice models path`` prints, and ``LORAVOICE_TTS_LIBRARY``.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pytest
from test_app import ANN, BOB, DirectRadio, RecordingDisplay, ScriptedMicrophone

from lora_voice import paths
from lora_voice.app import Application
from lora_voice.audio import Samples, prepare_recording, resample
from lora_voice.errors import (
    LoraVoiceError,
    ModelError,
    SynthesisCancelledError,
    SynthesisError,
)
from lora_voice.models import ModelStore, default_model
from lora_voice.protocol import VoiceProfile, parse_packet
from lora_voice.speech.halfduplex import HalfDuplexGate
from lora_voice.speech.listening import Listener
from lora_voice.speech.recognition import MoonshineRecogniser, RecognitionModel, find_model
from lora_voice.speech.speaker import Speaker
from lora_voice.speech.synthesis import SpeechEngine, embed_speaker, load_library
from lora_voice.speech.text import SpeechText

pytestmark = pytest.mark.models

NEUTRAL = default_model().neutral_voice
SENTENCE = (
    "We saw the north ridge before noon, but the weather is turning, "
    "so we will wait here until tomorrow morning."
)
SHORT = "Please send the second team before sunset."


@pytest.fixture(scope="module")
def store() -> ModelStore:
    if not os.environ.get(paths.MODELS_VARIABLE):
        pytest.skip(f"{paths.MODELS_VARIABLE} is not set")
    store = ModelStore(paths.models_directory())
    try:
        load_library()
        for file in store.model.files:
            store.path(file.role)
    except LoraVoiceError as error:
        pytest.skip(str(error))
    return store


@pytest.fixture(scope="module")
def engine(store: ModelStore) -> Iterator[SpeechEngine]:
    with SpeechEngine(store.path("backbone"), store.path("decoder"), threads=2) as engine:
        yield engine


@pytest.fixture(scope="module")
def recognition(store: ModelStore) -> RecognitionModel:
    model = find_model("en")
    if model.missing_files(store.directory):
        pytest.skip("the recognition model is not installed")
    return model


@pytest.fixture(scope="module")
def speech(engine: SpeechEngine) -> Samples:
    # The engine starts and stops right with the sound, a microphone does not. Without the
    # silence the recogniser makes up words such as "Yeah".
    silence = np.zeros(engine.sample_rate // 2, np.float32)
    return np.concatenate([silence, say(engine, SENTENCE), silence])


def say(engine: SpeechEngine, text: str, voice: VoiceProfile = NEUTRAL) -> Samples:
    return np.concatenate(list(engine.stream(text, voice.embedding())))


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z ]", "", text.lower()).split()


def is_transcript(lines: Sequence[str], expected: str) -> bool:
    """Whether the words are right. One in ten may be misheard, missing or added."""
    heard, wanted = words(" ".join(lines)), words(expected)
    changes = SequenceMatcher(None, heard, wanted, autojunk=False).get_opcodes()
    wrong = sum(max(b - a, d - c) for kind, a, b, c, d in changes if kind != "equal")
    return wrong <= len(wanted) // 10


def similarity(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))


def embed(store: ModelStore, samples: Samples) -> VoiceProfile:
    recording = prepare_recording(samples, SpeechEngine.sample_rate)
    return VoiceProfile.from_embedding(embed_speaker(store.path("speaker-encoder"), recording))


def feed(recogniser: MoonshineRecogniser, samples: Samples, rate: int) -> None:
    for start in range(0, len(samples), rate // 10):
        recogniser.add(samples[start : start + rate // 10], rate)


def test_speech_is_understood_and_sounds_like_the_speaker(
    store: ModelStore, engine: SpeechEngine, recognition: RecognitionModel, speech: Samples
) -> None:
    assert 4 < len(speech) / engine.sample_rate < 12
    assert 0.05 < np.abs(speech).max() <= 1
    lines: list[str] = []
    recogniser = MoonshineRecogniser(recognition, store.directory, lines.append)
    feed(recogniser, speech, engine.sample_rate)
    recogniser.finish()
    recogniser.close()
    assert is_transcript(lines, SENTENCE)

    copy = embed(store, speech)
    assert similarity(copy.embedding(), NEUTRAL.embedding()) > 0.6
    # A second generation, as if Bob had recorded Ann from his loudspeaker.
    again = embed(store, say(engine, SENTENCE, copy))
    assert similarity(again.embedding(), copy.embedding()) > 0.6


def test_same_seed_gives_the_same_audio(engine: SpeechEngine) -> None:
    def generate(seed: int) -> Samples:
        return np.concatenate(list(engine.stream("Yes.", NEUTRAL.embedding(), seed=seed)))

    np.testing.assert_array_equal(generate(1), generate(1))
    assert not np.array_equal(generate(1), generate(2))


def test_closing_the_stream_cancels_synthesis(engine: SpeechEngine) -> None:
    stream = engine.stream(SENTENCE, NEUTRAL.embedding())
    assert len(next(stream)) > 0
    stream.close()
    assert not [t for t in threading.enumerate() if t.name == "lora-voice-synthesis"]
    cancel = threading.Event()
    with pytest.raises(SynthesisCancelledError):
        engine.synthesise(
            SENTENCE, NEUTRAL.embedding(), lambda samples: cancel.set(), cancel=cancel
        )


def test_stopping_the_speaker_cancels_speech_before_it_is_heard(engine: SpeechEngine) -> None:
    class Player:
        def play(self, chunks: Iterator[Samples], sample_rate: int) -> None:
            pytest.fail("nothing must be heard")

        def stop(self) -> None:
            pass

    gate = HalfDuplexGate(time.monotonic)
    speaker = Speaker(engine, Player(), gate, language="en", neutral=NEUTRAL, clock=time.monotonic)

    def stop() -> None:
        while not any(t.name == "lora-voice-synthesis" for t in threading.enumerate()):
            time.sleep(0.01)
        speaker.stop()

    threading.Thread(target=stop, daemon=True).start()
    with pytest.raises(SynthesisCancelledError):
        speaker.say(SENTENCE, None)
    assert not [t for t in threading.enumerate() if t.name == "lora-voice-synthesis"]


def test_exceptions_pass_through_the_engine(engine: SpeechEngine) -> None:
    def fail(samples: Samples) -> None:
        raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        engine.synthesise(SENTENCE, NEUTRAL.embedding(), fail)
    assert len(say(engine, "Yes.")) > 0, "the engine still works"


def test_closing_the_engine_stops_synthesis(store: ModelStore) -> None:
    engine = SpeechEngine(store.path("backbone"), store.path("decoder"), threads=2)
    stream = engine.stream(SENTENCE, NEUTRAL.embedding())
    next(stream)
    engine.close()
    engine.close()
    with pytest.raises(SynthesisCancelledError):
        list(stream)
    with pytest.raises(SynthesisError, match="closed"):
        say(engine, "Yes.")


@pytest.mark.parametrize("text", [" hi", "hi ", "x", "<|endoftext|> a"])
def test_markup_from_the_radio_is_harmless(engine: SpeechEngine, text: str) -> None:
    prepared = SpeechText("en").prepare(text)
    assert list(engine.stream(prepared, NEUTRAL.embedding(), max_seconds=1))


def test_extreme_profiles_from_the_radio_are_harmless(store: ModelStore) -> None:
    """In a process of its own, because a failure takes the whole process down."""
    hostile = [
        VoiceProfile.from_embedding(values)
        for values in ([875.0, -875.0] * 96, [875.0, 0.0] * 96, [2e-43] * 192)
    ]
    assert [parse_packet(profile.encode()) for profile in hostile] == hostile, "all are valid"
    program = """
import sys
from pathlib import Path
from lora_voice.errors import SynthesisError
from lora_voice.protocol import parse_packet
from lora_voice.speech.synthesis import SpeechEngine

with SpeechEngine(Path(sys.argv[1]), Path(sys.argv[2]), threads=2) as engine:
    for packet in sys.argv[3:]:
        try:
            embedding = parse_packet(bytes.fromhex(packet)).embedding()
            list(engine.stream("Yes.", embedding, max_seconds=1))
        except SynthesisError:
            pass
"""
    packets = [profile.encode().hex() for profile in hostile]
    arguments = (store.path("backbone"), store.path("decoder"), *packets)
    process = subprocess.run([sys.executable, "-c", program, *arguments], check=False)
    assert process.returncode == 0


def test_engine_errors(store: ModelStore, engine: SpeechEngine, tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="absent"):
        SpeechEngine(tmp_path / "absent", store.path("decoder"))
    with pytest.raises(ModelError, match="cannot load speaker encoder"):
        embed_speaker(
            tmp_path / "absent", prepare_recording(np.ones(64_000, np.float32) * 0.5, 16_000)
        )
    with pytest.raises(SynthesisError, match="empty"):
        list(engine.stream("", NEUTRAL.embedding()))
    with pytest.raises(ValueError, match="null"):
        list(engine.stream("a\0b", NEUTRAL.embedding()))
    with pytest.raises(ValueError, match="192"):
        list(engine.stream("a", [1.0]))


def test_engine_diagnostics_go_to_the_log(
    store: ModelStore, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    with caplog.at_level(logging.DEBUG, "lora_voice.speech.synthesis"):
        SpeechEngine(store.path("backbone"), store.path("decoder")).close()
    assert "engine: " in caplog.text
    assert capfd.readouterr().err == ""


def test_transcript_begun_before_playback_is_not_contaminated(
    store: ModelStore, engine: SpeechEngine, recognition: RecognitionModel, speech: Samples
) -> None:
    now = 100.0
    gate = HalfDuplexGate(lambda: now)
    lines: list[str] = []
    errors: list[Exception] = []
    listener = Listener(
        MoonshineRecogniser(recognition, store.directory, lines.append), gate, errors.append
    )
    listener.start()
    rate, block = engine.sample_rate, engine.sample_rate // 10

    def hear(samples: Samples, start: float) -> None:
        for offset in range(0, len(samples), block):
            listener.capture(samples[offset : offset + block], rate, start + offset / rate)

    interruption = say(engine, SHORT)
    seconds = len(speech) / rate
    hear(speech, now - seconds - 0.1)
    with gate.playback():
        hear(interruption, now)
        now += len(interruption) / rate
    hear(speech, now + 0.5)
    listener.close()
    assert errors == []
    heard = words(" ".join(lines))
    assert is_transcript(lines, f"{SENTENCE} {SENTENCE}")
    assert not (set(words(SHORT)) - set(words(SENTENCE))) & set(heard)


def test_recogniser_renews_its_stream(
    store: ModelStore,
    engine: SpeechEngine,
    recognition: RecognitionModel,
    speech: Samples,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("lora_voice.speech.recognition._MAX_LINES", 1)
    lines: list[str] = []
    recogniser = MoonshineRecogniser(recognition, store.directory, lines.append)
    samples = resample(speech, engine.sample_rate, 16_000)
    pause = np.zeros(4 * 16_000, np.float32)
    streams = []
    for _ in range(3):
        feed(recogniser, np.concatenate([samples, pause]), 16_000)
        if recogniser._stream not in streams:
            streams.append(recogniser._stream)
    recogniser.finish()
    recogniser.close()
    assert len(streams) == 3
    # A stream that begins inside a sentence mishears its first words, which happens after
    # every line here and after every fiftieth otherwise. So only look for both halves.
    heard = words(" ".join(lines))
    assert heard.count("ridge") == heard.count("tomorrow") == 3


def test_damaged_recognition_model_is_found(
    store: ModelStore, recognition: RecognitionModel, tmp_path: Path
) -> None:
    assert recognition.damaged_files(store.directory) == []
    assert len(recognition.missing_files(tmp_path)) == len(recognition.files())
    copy = recognition.directory(tmp_path)
    copy.mkdir(parents=True)
    for file in recognition.files():
        (copy / file["name"]).symlink_to(recognition.directory(store.directory) / file["name"])
    (copy / "tokenizer.bin").unlink()
    size = next(file["size"] for file in recognition.files() if file["name"] == "tokenizer.bin")
    (copy / "tokenizer.bin").write_bytes(bytes(size))
    assert recognition.missing_files(tmp_path) == []
    assert recognition.damaged_files(tmp_path) == ["tokenizer.bin"]


def test_speech_to_speech(
    store: ModelStore, engine: SpeechEngine, recognition: RecognitionModel, speech: Samples
) -> None:
    """What Ann says into her microphone leaves Bob's loudspeaker in her voice."""
    anns_voice = embed(store, speech)
    heard: list[Samples] = []
    finished = threading.Event()

    class Loudspeaker:
        def play(self, chunks: Iterator[Samples], sample_rate: int) -> None:
            heard.append(np.concatenate(list(chunks)))
            finished.set()

        def stop(self) -> None:
            pass

    ann_radio, bob_radio = DirectRadio(ANN), DirectRadio(BOB)
    ann_radio.peer, bob_radio.peer = bob_radio, ann_radio
    microphones: list[ScriptedMicrophone] = []

    def source(listener: Listener, clock: object) -> ScriptedMicrophone:
        microphones.append(ScriptedMicrophone(listener, clock))  # type: ignore[arg-type]
        return microphones[0]

    display = RecordingDisplay()
    ann = Application(
        ann_radio,
        display,
        recogniser=lambda on_text: MoonshineRecogniser(recognition, store.directory, on_text),
        source=source,
        own_profile=lambda: anns_voice,
        sharing="everyone",
    )
    bob = Application(bob_radio, RecordingDisplay(), voice=engine, player=Loudspeaker())
    with bob, ann:
        listener = microphones[0]._listener
        audio = np.concatenate([speech, np.zeros(2 * engine.sample_rate, np.float32)])
        for start in range(0, len(audio), 4410):
            listener.capture(audio[start : start + 4410], engine.sample_rate, start / 44_100)
        assert finished.wait(120)
    assert is_transcript(display.sent_texts, SENTENCE)
    assert similarity(embed(store, heard[0]).embedding(), anns_voice.embedding()) > 0.6
