"""Putting a node together with its radio, voice, loudspeaker and microphone."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from typing import Final, Protocol, TypeAlias

from . import paths
from .config import Config
from .errors import ProfileError
from .loop import EventLoop, Worker
from .models import ModelStore, VoiceModel, default_model
from .node import Display, Node
from .profiles import load_profile
from .protocol import BROADCAST, Sharing, VoiceProfile
from .radio import MeshtasticRadio, Radio
from .speech.halfduplex import HalfDuplexGate
from .speech.listening import Listener, Microphone, Recogniser
from .speech.playback import Player, SoundCardPlayer
from .speech.recognition import MoonshineRecogniser, find_model
from .speech.speaker import Speaker
from .speech.synthesis import SpeechEngine, Voice

logger = logging.getLogger(__name__)

_SENDING_CAPACITY: Final = 64
_SPEAKING_CAPACITY: Final = 16
_STOP_TIMEOUT: Final = 10.0


class AudioSource(Protocol):
    """Captures audio into a :class:`Listener`, such as :class:`Microphone`."""

    def start(self) -> None: ...

    def close(self) -> None: ...


RecogniserFactory: TypeAlias = Callable[[Callable[[str], None]], Recogniser]
"""Creates a recogniser that reports each finished line to the given function."""
SourceFactory: TypeAlias = Callable[[Listener, Callable[[], float]], AudioSource]
"""Creates an audio source for a listener and a clock."""


class Application:
    """A running node with its threads.

    Pass ``voice`` and ``player`` to speak messages, and ``recogniser`` and
    ``source`` to listen. ``on_stop`` is called last, to free what was passed.
    :meth:`from_config` chooses the real ones.
    """

    def __init__(
        self,
        radio: Radio,
        display: Display,
        *,
        model: VoiceModel | None = None,
        voice: Voice | None = None,
        player: Player | None = None,
        recogniser: RecogniserFactory | None = None,
        source: SourceFactory | None = None,
        own_profile: Callable[[], VoiceProfile | None] = lambda: None,
        sharing: Sharing = "nobody",
        destination: int = BROADCAST,
        language: str = "en",
        on_stop: Callable[[], None] = lambda: None,
    ) -> None:
        model = model or default_model()
        self._radio = radio
        self._loop = EventLoop()
        gate = HalfDuplexGate(self._loop.now)
        self._speaker = (
            Speaker(
                voice,
                player,
                gate,
                language=language,
                neutral=model.neutral_voice,
                clock=self._loop.now,
            )
            if voice and player
            else None
        )
        self._sending = Worker("send", _SENDING_CAPACITY)
        self._speaking = Worker("speak", _SPEAKING_CAPACITY)
        self.node = Node(
            radio,
            display,
            model_id=model.id,
            loop=self._loop,
            sending=self._sending,
            speaking=self._speaking,
            talker=self._speaker,
            own_profile=own_profile,
            sharing=sharing,
            destination=destination,
        )
        self._on_stop = on_stop
        self._listener: Listener | None = None
        self._source: AudioSource | None = None
        if recogniser and source:
            self._listener = Listener(
                recogniser(self.node.send),
                gate,
                lambda error: display.notice(f"Speech recognition stopped: {error}."),
            )
            self._source = source(self._listener, self._loop.now)

    @classmethod
    def from_config(cls, config: Config, display: Display) -> Application:
        """Load the models and open the audio devices. This takes some seconds."""
        load_profile(paths.own_profile_file())  # Reports a damaged file now.
        store = ModelStore(config.models.directory)
        voice = player = recogniser = source = None
        # What fails quickly comes before what takes long.
        if config.listen.enabled:
            recognition = find_model(config.language, config.listen.model)
            recogniser = partial(MoonshineRecogniser, recognition, config.models.directory)
            source = partial(Microphone, device=config.listen.device, on_notice=display.notice)
        if config.speak.enabled:
            player = SoundCardPlayer(config.speak.device)
            voice = SpeechEngine(
                store.path("backbone"), store.path("decoder"), threads=config.speak.threads
            )
        free = voice.close if voice else lambda: None
        try:
            return cls(
                MeshtasticRadio(config.radio),
                display,
                model=store.model,
                voice=voice,
                player=player,
                recogniser=recogniser,
                source=source,
                own_profile=_load_own_profile,
                sharing=config.voice.sharing,
                destination=config.radio.destination,
                language=config.language,
                on_stop=free,
            )
        except BaseException:
            free()
            raise

    def start(self) -> None:
        """Connect to the radio and begin to listen."""
        self._loop.start()
        self.node.start()
        if self._listener and self._source:
            self._listener.start()
            self._source.start()

    def stop(self) -> None:
        """Stop at once, interrupting speech. Can be called in any state."""
        if self._source:
            self._source.close()
        if self._speaker:
            self._speaker.stop()
        self._radio.close()
        self._loop.stop()
        self._sending.stop(_STOP_TIMEOUT)
        self._speaking.stop(_STOP_TIMEOUT)
        if self._listener:
            self._listener.close()
        self._on_stop()

    def __enter__(self) -> Application:
        try:
            self.start()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def _load_own_profile() -> VoiceProfile | None:
    try:
        return load_profile(paths.own_profile_file())
    except ProfileError as error:
        logger.warning("%s", error)
        return None
