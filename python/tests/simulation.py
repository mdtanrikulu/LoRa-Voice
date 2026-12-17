"""A mesh of nodes in one process, run by a clock that tests control."""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from lora_voice.errors import RadioError
from lora_voice.node import Message, Node
from lora_voice.protocol import BROADCAST, CONTROL_PORT, TEXT_PORT, VoiceProfile
from lora_voice.radio import RadioHandler

JITTER = 1.0
AIRTIME = 0.5


class VirtualTime:
    """A scheduler whose clock only moves in :meth:`run`."""

    def __init__(self) -> None:
        self._now = 1000.0
        self._actions: list[tuple[float, int, Callable[[], None]]] = []
        self._order = itertools.count()

    def now(self) -> float:
        return self._now

    def post(self, action: Callable[[], None]) -> None:
        self.call_at(self._now, action)

    def call_at(self, when: float, action: Callable[[], None]) -> None:
        heapq.heappush(self._actions, (when, next(self._order), action))

    def run(self, seconds: float) -> None:
        end = self._now + seconds
        while self._actions and self._actions[0][0] <= end:
            when, _, action = heapq.heappop(self._actions)
            self._now = max(self._now, when)
            action()
        self._now = end


class Immediately:
    """An executor without a queue."""

    def submit(self, action: Callable[[], None]) -> bool:
        action()
        return True


class Full:
    """An executor that is always busy."""

    def submit(self, action: Callable[[], None]) -> bool:
        return False


@dataclass
class Transmission:
    at: float
    sender: int
    to: int
    port: int
    payload: bytes


class Mesh:
    """Carries packets between radios, or loses them."""

    def __init__(self, time: VirtualTime) -> None:
        self.time = time
        self.radios: dict[int, SimulatedRadio] = {}
        self.log: list[Transmission] = []
        self.is_lost: Callable[[Transmission], bool] = lambda transmission: False

    def transmit(self, sender: int, to: int, port: int, payload: bytes) -> None:
        transmission = Transmission(self.time.now(), sender, to, port, payload)
        self.log.append(transmission)
        if self.is_lost(transmission):
            return
        for number, radio in self.radios.items():
            if number != sender and to in (BROADCAST, number):
                self.time.call_at(
                    self.time.now() + AIRTIME,
                    lambda radio=radio: radio.deliver(transmission),  # type: ignore[misc]
                )

    def control(self) -> list[Transmission]:
        return [entry for entry in self.log if entry.port == CONTROL_PORT]


class SimulatedRadio:
    def __init__(self, mesh: Mesh, number: int, name: str = "") -> None:
        self._mesh = mesh
        self._number = number
        self._name = name
        self._handler: RadioHandler | None = None
        self.is_broken = False
        mesh.radios[number] = self

    def open(self, handler: RadioHandler) -> None:
        self._handler = handler
        handler.on_connected(self._number)

    def deliver(self, transmission: Transmission) -> None:
        if self._handler is None:
            return
        if transmission.port == TEXT_PORT:
            text = transmission.payload.decode()
            self._handler.on_text(transmission.sender, transmission.to, text)
        else:
            self._handler.on_packet(transmission.sender, transmission.to, transmission.payload)

    def send_text(self, text: str, to: int = BROADCAST) -> None:
        self._send(text.encode(), to, TEXT_PORT)

    def send_packet(self, payload: bytes, to: int) -> None:
        self._send(payload, to, CONTROL_PORT)

    def _send(self, payload: bytes, to: int, port: int) -> None:
        if self.is_broken:
            raise RadioError("the radio is not connected")
        self._mesh.transmit(self._number, to, port, payload)

    def node_name(self, node: int) -> str:
        radio = self._mesh.radios.get(node)
        return radio._name if radio else ""

    def close(self) -> None:
        self._handler = None


class RecordingDisplay:
    def __init__(self) -> None:
        self.messages: list[Message] = []
        self.sent_texts: list[str] = []
        self.notices: list[str] = []

    def received(self, message: Message) -> None:
        self.messages.append(message)

    def sent(self, text: str) -> None:
        self.sent_texts.append(text)

    def notice(self, text: str) -> None:
        self.notices.append(text)


@dataclass
class RecordingTalker:
    time: VirtualTime
    said: list[tuple[float, str, VoiceProfile | None]] = field(default_factory=list)
    failure: Exception | None = None

    def say(self, text: str, profile: VoiceProfile | None) -> None:
        if self.failure:
            raise self.failure
        self.said.append((self.time.now(), text, profile))


class Participant:
    """A node with everything around it simulated."""

    def __init__(self, mesh: Mesh, number: int, name: str = "", **settings: Any) -> None:
        self.number = number
        self.radio = SimulatedRadio(mesh, number, name)
        self.display = RecordingDisplay()
        self.talker = RecordingTalker(mesh.time)
        settings.setdefault("talker", self.talker)
        profile = settings.pop("own_profile", None)
        self.own_profile: VoiceProfile | None = profile
        settings.setdefault("sending", Immediately())
        settings.setdefault("speaking", Immediately())
        self.node = Node(
            self.radio,
            self.display,
            model_id=1,
            loop=mesh.time,
            jitter=lambda: JITTER,
            own_profile=lambda: self.own_profile,
            **settings,
        )
        self.node.start()

    def voices(self) -> list[VoiceProfile | None]:
        return [profile for _, _, profile in self.talker.said]
