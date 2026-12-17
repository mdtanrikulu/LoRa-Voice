"""Two complete nodes with their threads, without hardware or speech models."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Generator, Iterable, Sequence

import numpy as np
import pytest
from simulation import RecordingDisplay

from lora_voice.app import Application
from lora_voice.audio import Samples
from lora_voice.errors import RadioError
from lora_voice.protocol import BROADCAST, VoiceProfile
from lora_voice.radio import RadioHandler
from lora_voice.speech.listening import Listener

ANN, BOB = 0x11, 0x22
ANNS_VOICE = VoiceProfile.from_embedding([1.0] * 192)
RATE = 1000


class DirectRadio:
    """Delivers to the other radio at once, on the sender's thread."""

    def __init__(self, number: int) -> None:
        self.number = number
        self.peer: DirectRadio | None = None
        self.handler: RadioHandler | None = None
        self.fails = False

    def open(self, handler: RadioHandler) -> None:
        if self.fails:
            raise RadioError("no device")
        self.handler = handler
        handler.on_connected(self.number)

    def send_text(self, text: str, to: int = BROADCAST) -> None:
        assert self.peer
        assert self.peer.handler
        self.peer.handler.on_text(self.number, to, text)

    def send_packet(self, payload: bytes, to: int) -> None:
        assert self.peer
        assert self.peer.handler
        self.peer.handler.on_packet(self.number, to, payload)

    def node_name(self, node: int) -> str:
        return ""

    def close(self) -> None:
        pass


class ToneVoice:
    """Encodes the voice as the level of the audio."""

    sample_rate = RATE

    def stream(
        self, text: str, embedding: Sequence[float], *, cancel: threading.Event | None = None
    ) -> Generator[Samples, None, None]:
        yield np.full(len(text), embedding[0], np.float32)


class Loudspeaker:
    def __init__(self) -> None:
        self.heard: list[Samples] = []
        self.event = threading.Event()
        self.on_sound: Callable[[], None] = lambda: None

    def play(self, chunks: Iterable[Samples], sample_rate: int) -> None:
        self.on_sound()
        self.heard.append(np.concatenate(list(chunks)))
        self.event.set()

    def stop(self) -> None:
        pass


class LetterRecogniser:
    """Understands samples as character codes."""

    def __init__(self, on_text: Callable[[str], None]) -> None:
        self._on_text = on_text
        self._line = ""
        self.closed = False

    def add(self, samples: Samples, sample_rate: int) -> None:
        self._line += "".join(chr(int(code)) for code in samples)

    def finish(self) -> None:
        if self._line:
            self._on_text(self._line)
        self._line = ""

    def close(self) -> None:
        self.closed = True


class ScriptedMicrophone:
    def __init__(self, listener: Listener, clock: Callable[[], float]) -> None:
        self._listener, self._clock = listener, clock
        self.started = False

    def start(self) -> None:
        self.started = True

    def hear(self, text: str) -> None:
        samples = np.array([ord(char) for char in text], np.float32)
        self._listener.capture(samples, RATE, self._clock() - len(text) / RATE)

    def close(self) -> None:
        self.started = False


def make(
    radio: DirectRadio, **settings: object
) -> tuple[Application, RecordingDisplay, Loudspeaker, ScriptedMicrophone]:
    display, loudspeaker = RecordingDisplay(), Loudspeaker()
    microphones: list[ScriptedMicrophone] = []

    def source(listener: Listener, clock: Callable[[], float]) -> ScriptedMicrophone:
        microphones.append(ScriptedMicrophone(listener, clock))
        return microphones[0]

    application = Application(
        radio,
        display,
        voice=ToneVoice(),
        player=loudspeaker,
        recogniser=LetterRecogniser,
        source=source,
        **settings,  # type: ignore[arg-type]
    )
    return application, display, loudspeaker, microphones[0]


def test_speech_from_one_microphone_to_the_other_loudspeaker() -> None:
    ann_radio, bob_radio = DirectRadio(ANN), DirectRadio(BOB)
    ann_radio.peer, bob_radio.peer = bob_radio, ann_radio
    ann, ann_display, _, microphone = make(
        ann_radio, own_profile=lambda: ANNS_VOICE, sharing="everyone"
    )
    bob, bob_display, loudspeaker, bobs_microphone = make(bob_radio)

    # What Bob's loudspeaker plays also reaches Bob's microphone.
    def feed_back() -> None:
        bobs_microphone.hear("feedback")
        bob._listener._queue.put(None)  # type: ignore[union-attr]

    loudspeaker.on_sound = feed_back
    with bob, ann:
        microphone.hear("Hello ")
        microphone.hear("Bob.")
        # The end of a line is normally noticed by the recogniser.
        ann._listener._queue.put(None)  # type: ignore[union-attr]
        assert loudspeaker.event.wait(15)
        time.sleep(0.5)
        assert not bob_display.sent_texts, "Bob's node must not answer itself"
    assert ann_display.sent_texts == ["Hello Bob."]
    assert [message.text for message in bob_display.messages] == ["Hello Bob."]
    (audio,) = loudspeaker.heard
    assert len(audio) == len("Hello Bob.")
    assert audio[0] == pytest.approx(ANNS_VOICE.embedding()[0]), "spoken in Ann's voice"


def test_failed_start_releases_everything() -> None:
    radio = DirectRadio(ANN)
    radio.fails = True
    freed: list[bool] = []
    application, _, _, microphone = make(radio, on_stop=lambda: freed.append(True))
    with pytest.raises(RadioError), application:
        pytest.fail("not reached")
    assert not microphone.started
    recogniser = application._listener._recogniser  # type: ignore[union-attr]
    assert isinstance(recogniser, LetterRecogniser)
    assert recogniser.closed
    assert freed
    names = [thread.name for thread in threading.enumerate()]
    assert not any(name.startswith("lora-voice") for name in names)


def test_all_threads_end() -> None:
    radio = DirectRadio(ANN)
    application, *_ = make(radio)
    with application:
        assert any(thread.name == "lora-voice-loop" for thread in threading.enumerate())
    names = [thread.name for thread in threading.enumerate()]
    assert not any(name.startswith("lora-voice") for name in names)
