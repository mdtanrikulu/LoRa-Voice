"""What a LoRa-Voice node does with messages, packets and transcripts.

:class:`Node` connects the radio, the profile exchange and the loudspeaker. It
knows none of their implementations, so that all of it can run in a test.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Final, Protocol

from .errors import LoraVoiceError, RadioError, SynthesisCancelledError
from .loop import Executor, Scheduler
from .nodes import format_node
from .protocol import (
    BROADCAST,
    Effects,
    Outgoing,
    ProfileSession,
    Sharing,
    VoiceProfile,
    split_text,
)
from .protocol.session import REQUEST_JITTER
from .radio import Radio
from .speech.text import clean_text

logger = logging.getLogger(__name__)

HOLD_SECONDS: Final = 10.0
"""How long a node's first message may wait for the node's voice (section 4.4)."""
_MAX_HELD: Final = 8
_MAX_KNOWN: Final = 1024


@dataclass(frozen=True)
class Message:
    """A text message that arrived, cleaned for display."""

    sender: int
    name: str
    text: str
    direct: bool


class Display(Protocol):
    """Shows what happens. Called from several threads."""

    def received(self, message: Message) -> None: ...

    def sent(self, text: str) -> None: ...

    def notice(self, text: str) -> None: ...


class Talker(Protocol):
    """Says text aloud, such as :class:`~lora_voice.speech.speaker.Speaker`."""

    def say(self, text: str, profile: VoiceProfile | None) -> None: ...


def _random_jitter() -> float:
    return random.uniform(*REQUEST_JITTER)


class Node:
    """One participant. Its methods may be called from any thread.

    Without a ``talker`` the node only displays messages, and then it does not ask
    other nodes for their voices either. It still shares its own, if allowed.

    ``own_profile`` is called whenever a control packet arrives, so that a voice
    which was deleted meanwhile is not given away any more.
    """

    def __init__(
        self,
        radio: Radio,
        display: Display,
        *,
        model_id: int,
        loop: Scheduler,
        sending: Executor,
        speaking: Executor,
        talker: Talker | None = None,
        own_profile: Callable[[], VoiceProfile | None] = lambda: None,
        sharing: Sharing = "nobody",
        destination: int = BROADCAST,
        jitter: Callable[[], float] = _random_jitter,
    ) -> None:
        self._radio = radio
        self._display = display
        self._loop = loop
        self._sending = sending
        self._speaking = speaking
        self._talker = talker
        self._destination = destination
        self._jitter = jitter
        # The node number is known once the radio has connected.
        self._session = ProfileSession(0, model_id, sharing=sharing)
        self._own_profile = own_profile
        self._held: dict[int, list[str]] = {}
        # A dictionary for its order: the oldest are forgotten first.
        self._known: dict[int, None] = {}
        self._requests: dict[int, Outgoing] = {}

    def start(self) -> None:
        """Connect. Raises ``RadioError`` if the radio cannot be reached."""
        self._radio.open(self)

    def send(self, text: str) -> None:
        """Send what the user said, split into messages."""
        self._loop.post(partial(self._send, text))

    def on_connected(self, local_node: int) -> None:
        self._loop.post(partial(self._connected, local_node))

    def on_disconnected(self) -> None:
        self._loop.post(
            partial(self._display.notice, "Connection to the radio lost, trying again.")
        )

    def on_text(self, sender: int, to: int, text: str) -> None:
        self._loop.post(partial(self._receive_text, sender, to, text))

    def on_packet(self, sender: int, to: int, payload: bytes) -> None:
        self._loop.post(partial(self._receive_packet, sender, to, payload))

    # Everything below runs on the event loop, except where noted.

    def _connected(self, local_node: int) -> None:
        self._session.local_node = local_node
        self._display.notice(f"Connected as {format_node(local_node)}.")

    def _send(self, text: str) -> None:
        for part in split_text(text):
            if not self._sending.submit(partial(self._transmit_text, part)):
                self._display.notice("Not sent, too many messages are waiting for the radio.")
                return

    def _transmit_text(self, text: str) -> None:
        """Runs on the sending worker."""
        try:
            self._radio.send_text(text, self._destination)
        except RadioError as error:
            self._display.notice(f"Not sent: {error}.")
        else:
            self._display.sent(text)

    def _receive_text(self, sender: int, to: int, text: str) -> None:
        if not self._session.is_remote(sender):
            return
        visible = clean_text(text)
        if not visible:
            return
        name = clean_text(self._radio.node_name(sender))
        self._display.received(Message(sender, name, visible, to != BROADCAST))
        if self._talker is None:
            return

        now = self._loop.now()
        effects = self._session.on_text(sender, now, self._jitter())
        self._apply(effects)
        is_first = self._is_first_message(sender)
        if sender in self._held:
            # Later messages wait behind the first one, to keep their order.
            self._held[sender].append(text)
            if len(self._held[sender]) >= _MAX_HELD:
                self._release(sender)
        elif is_first and self._session.is_first_request_pending(sender, now):
            held = self._held[sender] = [text]
            self._loop.call_at(now + HOLD_SECONDS, partial(self._release, sender, held))
        else:
            self._speak(sender, text)

    def _is_first_message(self, sender: int) -> bool:
        if sender in self._known:
            return False
        self._known[sender] = None
        if len(self._known) > _MAX_KNOWN:
            del self._known[next(iter(self._known))]
        return True

    def _receive_packet(self, sender: int, to: int, payload: bytes) -> None:
        now = self._loop.now()
        self._session.own_profile = self._own_profile()
        self._apply(self._session.on_packet(sender, to, payload, now))
        if sender in self._held and not self._session.is_first_request_pending(sender, now):
            self._release(sender)

    def _release(self, sender: int, expected: list[str] | None = None) -> None:
        """Speak the messages that were held back for a voice."""
        if expected is not None and self._held.get(sender) is not expected:
            return  # A timer of messages that have been spoken already.
        for text in self._held.pop(sender):
            self._speak(sender, text)

    def _apply(self, effects: Effects) -> None:
        for node in effects.cancels:
            self._requests.pop(node, None)
        for packet in effects.sends:
            if packet.at <= self._loop.now():
                self._queue_packet(packet)
            else:
                self._requests[packet.to] = packet
                self._loop.call_at(packet.at, partial(self._send_request, packet))

    def _send_request(self, packet: Outgoing) -> None:
        if self._requests.get(packet.to) is packet:  # Otherwise it was cancelled.
            del self._requests[packet.to]
            self._queue_packet(packet)

    def _queue_packet(self, packet: Outgoing) -> None:
        if not self._sending.submit(partial(self._transmit_packet, packet)):
            logger.warning("dropped a control packet, too much is waiting for the radio")

    def _transmit_packet(self, packet: Outgoing) -> None:
        """Runs on the sending worker."""
        try:
            self._radio.send_packet(packet.payload, packet.to)
        except RadioError as error:
            logger.warning("control packet not sent: %s", error)

    def _speak(self, sender: int, text: str) -> None:
        profile = self._session.voice_of(sender, self._loop.now())
        if not self._speaking.submit(partial(self._say, text, profile)):
            self._display.notice("Not spoken, too many messages are waiting.")

    def _say(self, text: str, profile: VoiceProfile | None) -> None:
        """Runs on the speaking worker."""
        assert self._talker is not None
        try:
            self._talker.say(text, profile)
        except SynthesisCancelledError:
            logger.debug("speech was cancelled")
        except LoraVoiceError as error:
            self._display.notice(f"Not spoken: {error}.")
