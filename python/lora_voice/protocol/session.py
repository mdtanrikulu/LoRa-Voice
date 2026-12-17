"""Profile exchange: protocol.md, section 4.

:class:`ProfileSession` is a pure state machine. Events and the current time go
in, packets to send come out. It has no clock, no threads and no radio, which is
why the caller passes ``now`` and the jitter. ``now`` is in seconds, from a clock
that never goes back and keeps running while the computer sleeps.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

from .packets import (
    Packet,
    ProfileRequest,
    ProfileStatus,
    Status,
    VoiceProfile,
    parse_packet,
)

BROADCAST: Final = 0xFFFFFFFF
TEXT_PORT: Final = 1
"""Meshtastic's ``TEXT_MESSAGE_APP``."""
CONTROL_PORT: Final = 256
"""Meshtastic's ``PRIVATE_APP``."""

REQUEST_JITTER: Final = (0.5, 3.0)
REPLY_WINDOW: Final = 900.0
RETRY_DELAYS: Final = (300.0, 900.0, 86_400.0)
UNAVAILABLE_HOLD: Final = 3_600.0
PROFILE_FRESH: Final = 86_400.0
PROFILE_MAX_AGE: Final = 604_800.0
REPLY_INTERVAL: Final = 240.0
BUDGET: Final = 60
"""Requests, and separately replies, allowed within ``BUDGET_PERIOD``."""
BUDGET_PERIOD: Final = 3_600.0

Sharing: TypeAlias = Literal["nobody", "everyone"] | Collection[int]
"""Who may have the local user's voice: nobody, everyone, or these nodes."""


@dataclass(frozen=True)
class Outgoing:
    """A control packet to send to one node at a given time."""

    to: int
    payload: bytes
    at: float


@dataclass(frozen=True)
class Effects:
    """What the caller has to do after an event."""

    sends: tuple[Outgoing, ...] = ()
    cancels: tuple[int, ...] = ()
    """Nodes whose scheduled request is no longer needed and must not be sent."""


_NOTHING: Final = Effects()


@dataclass
class _Peer:
    """What is known about one remote node."""

    profile: VoiceProfile | None = None
    confirmed_at: float = 0.0
    last_use: int = 0
    unanswered: int = 0
    requested_at: float = 0.0
    window_ends: float | None = None
    hold_ends: float | None = None
    replied_at: float | None = None

    def is_window_open(self, now: float) -> bool:
        return self.window_ends is not None and now <= self.window_ends

    def is_held(self, now: float) -> bool:
        return self.hold_ends is not None and now < self.hold_ends

    def is_retry_delayed(self, now: float) -> bool:
        return self.unanswered > 0 and (now - self.requested_at < RETRY_DELAYS[self.unanswered - 1])

    def has_recent_reply(self, now: float) -> bool:
        return self.replied_at is not None and now - self.replied_at < REPLY_INTERVAL

    def is_idle(self, now: float) -> bool:
        """Whether forgetting this node changes nothing that matters."""
        return self.profile is None and not (
            self.is_window_open(now)
            or self.is_held(now)
            or self.is_retry_delayed(now)
            or self.has_recent_reply(now)
        )


class _Budget:
    """Limits how many packets are sent to all nodes together."""

    def __init__(self) -> None:
        self._times: list[float] = []

    def is_used_up(self, now: float) -> bool:
        # Not sorted, because requests have a random delay.
        self._times = [at for at in self._times if now - at < BUDGET_PERIOD]
        return len(self._times) >= BUDGET

    def spend(self, at: float) -> None:
        self._times.append(at)

    def refund(self, at: float) -> None:
        self._times.remove(at)


class ProfileSession:
    """Requests the voices this node hears and answers requests for its own.

    Peer profiles live in memory only. ``max_profiles`` bounds how many are kept,
    evicting the one that was not spoken with for the longest time. ``max_peers``
    bounds how many nodes are tracked at all: node numbers come from the radio and
    cost an attacker nothing.
    """

    def __init__(
        self,
        local_node: int,
        model_id: int,
        *,
        own_profile: VoiceProfile | None = None,
        sharing: Sharing = "nobody",
        max_profiles: int = 64,
        max_peers: int = 1024,
    ) -> None:
        if not 1 <= max_profiles < max_peers:
            raise ValueError("need 1 <= max_profiles < max_peers")
        self.local_node = local_node
        self.model_id = model_id
        self.own_profile = own_profile
        self.sharing = sharing
        self._max_profiles = max_profiles
        self._max_peers = max_peers
        self._peers: OrderedDict[int, _Peer] = OrderedDict()
        self._uses = 0
        self._request_budget = _Budget()
        self._reply_budget = _Budget()

    @property
    def sharing(self) -> Sharing:
        return self._sharing

    @sharing.setter
    def sharing(self, sharing: Sharing) -> None:
        if isinstance(sharing, str):
            if sharing not in ("nobody", "everyone"):
                raise ValueError(f"unknown sharing setting: {sharing!r}")
            self._sharing: Sharing = sharing
        else:
            self._sharing = frozenset(sharing)

    def is_remote(self, node: int) -> bool:
        """Whether this is the number of another node. Messages from others are ignored."""
        return node not in (0, BROADCAST, self.local_node)

    def voice_of(self, node: int, now: float) -> VoiceProfile | None:
        """The profile to speak a message from ``node`` with, or ``None`` for neutral."""
        self._expire_profiles(now)
        peer = self._peers.get(node)
        if peer is None or peer.profile is None:
            return None
        self._use(peer)
        return peer.profile

    def is_first_request_pending(self, node: int, now: float) -> bool:
        """Whether a voice for ``node`` may still arrive in reply to its first request.

        Section 4.4 lets a receiver hold back a message while this is true.
        """
        peer = self._peers.get(node)
        return (
            peer is not None
            and peer.profile is None
            and peer.unanswered == 1
            and peer.is_window_open(now)
        )

    def on_text(self, sender: int, now: float, jitter: float) -> Effects:
        """Handle a text message. ``jitter`` delays the request, if there is one."""
        if not self.is_remote(sender):
            return _NOTHING
        self._expire_profiles(now)
        peer = self._track(sender, now)
        if peer.profile is not None and now - peer.confirmed_at < PROFILE_FRESH:
            return _NOTHING
        if peer.is_held(now) or peer.is_retry_delayed(now):
            return _NOTHING
        if peer.unanswered == len(RETRY_DELAYS):
            peer.unanswered = 0
        if self._request_budget.is_used_up(now):
            return _NOTHING

        peer.unanswered += 1
        peer.requested_at = now + jitter
        peer.window_ends = peer.requested_at + REPLY_WINDOW
        self._request_budget.spend(peer.requested_at)
        known = peer.profile.profile_id if peer.profile is not None else 0
        request = ProfileRequest(self.model_id, known)
        return Effects(sends=(Outgoing(sender, request.encode(), peer.requested_at),))

    def on_packet(self, sender: int, to: int, payload: bytes, now: float) -> Effects:
        """Handle a payload from the control port, addressed to node ``to``."""
        if to != self.local_node or not self.is_remote(sender):
            return _NOTHING
        packet = parse_packet(payload)
        if packet is None:
            return _NOTHING
        self._expire_profiles(now)
        if isinstance(packet, ProfileRequest):
            return self._answer(sender, packet, now)
        return self._accept(sender, packet, now)

    def _accept(self, sender: int, packet: VoiceProfile | ProfileStatus, now: float) -> Effects:
        peer = self._peers.get(sender)
        if peer is None or not peer.is_window_open(now):
            return _NOTHING
        if isinstance(packet, VoiceProfile):
            if packet.model_id != self.model_id:
                return _NOTHING
            peer.profile = packet
            peer.confirmed_at = now
            self._use(peer)
            self._evict_profiles()
        elif packet.status is Status.UNCHANGED:
            if peer.profile is None:
                return _NOTHING
            peer.confirmed_at = now
        else:
            peer.profile = None
            peer.hold_ends = now + UNAVAILABLE_HOLD
        peer.window_ends = None
        peer.unanswered = 0
        if now >= peer.requested_at:
            return _NOTHING
        self._request_budget.refund(peer.requested_at)
        return Effects(cancels=(sender,))

    def _answer(self, sender: int, request: ProfileRequest, now: float) -> Effects:
        peer = self._track(sender, now)
        if peer.has_recent_reply(now) or self._reply_budget.is_used_up(now):
            return _NOTHING
        peer.replied_at = now
        self._reply_budget.spend(now)
        own = self.own_profile
        reply: Packet
        if own is None or own.model_id != request.model_id or not self._shares_with(sender):
            reply = ProfileStatus(Status.UNAVAILABLE)
        elif own.profile_id == request.known_profile_id:
            reply = ProfileStatus(Status.UNCHANGED)
        else:
            reply = own
        return Effects(sends=(Outgoing(sender, reply.encode(), now),))

    def _shares_with(self, node: int) -> bool:
        if isinstance(self._sharing, str):
            return self._sharing == "everyone"
        return node in self._sharing

    def _track(self, node: int, now: float) -> _Peer:
        """The state of a node, which is created if necessary and moved to the end."""
        if node not in self._peers:
            if len(self._peers) >= self._max_peers:
                del self._peers[self._least_important(now)]
            self._peers[node] = _Peer()
        self._peers.move_to_end(node)
        return self._peers[node]

    def _least_important(self, now: float) -> int:
        """The node to forget: the oldest idle one, else the oldest without a voice.

        A flood of invented node numbers must not push out real voices.
        """
        peers = self._peers.items()
        idle = (node for node, peer in peers if peer.is_idle(now))
        voiceless = (node for node, peer in peers if peer.profile is None)
        return next(idle, None) or next(voiceless)

    def _use(self, peer: _Peer) -> None:
        self._uses += 1
        peer.last_use = self._uses

    def _expire_profiles(self, now: float) -> None:
        for peer in self._peers.values():
            if peer.profile is not None and now - peer.confirmed_at >= PROFILE_MAX_AGE:
                peer.profile = None

    def _evict_profiles(self) -> None:
        holders = [peer for peer in self._peers.values() if peer.profile is not None]
        if len(holders) > self._max_profiles:
            min(holders, key=lambda peer: peer.last_use).profile = None
