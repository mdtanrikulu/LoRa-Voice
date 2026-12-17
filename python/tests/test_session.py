from __future__ import annotations

from typing import Any

import pytest
from conftest import load_core

from lora_voice.protocol import (
    Effects,
    ProfileRequest,
    ProfileSession,
    ProfileStatus,
    Status,
    VoiceProfile,
    parse_packet,
)
from lora_voice.protocol.session import BUDGET, PROFILE_MAX_AGE, REPLY_INTERVAL

SCENARIOS = load_core("session-scenarios.json")["scenarios"]
ME, ANN = 1, 2
UNAVAILABLE = ProfileStatus(Status.UNAVAILABLE).encode()


def profile(seed: int) -> VoiceProfile:
    return VoiceProfile.from_embedding([float(seed)] + [0.25] * 191)


def node(**settings: Any) -> ProfileSession:
    return ProfileSession(ME, 1, **settings)


def learn(session: ProfileSession, sender: int, now: float = 0.0) -> None:
    session.on_text(sender, now, 0.0)
    session.on_packet(sender, ME, profile(sender).encode(), now)


def parse_profile(text: str | None) -> VoiceProfile | None:
    if text is None:
        return None
    packet = parse_packet(bytes.fromhex(text))
    assert isinstance(packet, VoiceProfile)
    return packet


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda scenario: scenario["name"])
def test_scenarios(scenario: dict[str, Any]) -> None:
    session = ProfileSession(
        scenario["local_node"],
        scenario["model_id"],
        own_profile=parse_profile(scenario["own_profile_hex"]),
        sharing=scenario["sharing"],
    )
    for step in scenario["steps"]:
        now = step["at"]
        effects = Effects()
        if step["event"] == "text":
            effects = session.on_text(step["from"], now, step["jitter"])
        elif step["event"] == "packet":
            payload = bytes.fromhex(step["payload_hex"])
            effects = session.on_packet(step["from"], step["to"], payload, now)
        elif step["event"] == "share":
            session.sharing = step["sharing"]
        elif step["event"] == "record":
            session.own_profile = parse_profile(step["own_profile_hex"])
        else:
            pytest.fail(f"unknown event {step['event']}")
        expected = step["expect"]
        assert [
            {"at": send.at, "to": send.to, "payload_hex": send.payload.hex()}
            for send in effects.sends
        ] == expected["sends"], f"at {now}"
        assert list(effects.cancels) == expected.get("cancels", []), f"at {now}"
        if "voice" in expected:
            voice = session.voice_of(step["from"], now)
            assert (voice and voice.profile_id) == expected["voice"], f"at {now}"


def test_first_request_is_pending_until_the_reply() -> None:
    session = node()
    assert not session.is_first_request_pending(ANN, 0.0)
    session.on_text(ANN, 0.0, 1.0)
    assert session.is_first_request_pending(ANN, 901.0)
    assert not session.is_first_request_pending(ANN, 901.1)
    session.on_packet(ANN, ME, UNAVAILABLE, 2.0)
    assert not session.is_first_request_pending(ANN, 2.0)


def test_repeated_request_is_not_the_first() -> None:
    session = node()
    session.on_text(ANN, 0.0, 0.0)
    assert session.on_text(ANN, 300.0, 0.0).sends
    assert not session.is_first_request_pending(ANN, 300.0)


def test_voice_not_spoken_with_for_the_longest_time_is_evicted() -> None:
    session = node(max_profiles=2)
    learn(session, 10)
    learn(session, 11)
    session.voice_of(10, 0.0)
    session.on_packet(11, ME, ProfileRequest(1).encode(), 0.0)  # Not a use of the voice.
    learn(session, 12)
    assert session.voice_of(10, 0.0) == profile(10)
    assert session.voice_of(11, 0.0) is None
    assert session.voice_of(12, 0.0) == profile(12)


def test_evicted_voice_is_requested_again() -> None:
    session = node(max_profiles=1)
    learn(session, 10)
    learn(session, 11)
    (request,) = session.on_text(10, 1.0, 0.0).sends
    assert parse_packet(request.payload) == ProfileRequest(1, 0)


def test_flood_of_senders_does_not_grow_memory_or_push_out_voices() -> None:
    session = node(max_profiles=2, max_peers=4)
    learn(session, ANN)
    for sender in range(3, 1000):
        session.on_text(sender, 0.0, 0.0)
        session.on_packet(sender, ME, ProfileRequest(1).encode(), 0.0)
        assert len(session._peers) <= 4
    assert session.voice_of(ANN, 0.0) == profile(ANN)


def test_nodes_with_nothing_pending_are_forgotten_first() -> None:
    session = node(max_profiles=1, max_peers=3)
    assert session.on_packet(ANN, ME, ProfileRequest(1).encode(), 0.0).sends
    session.on_text(50, 0.0, 0.0)
    session.on_text(51, 0.0, 0.0)
    session.on_packet(51, ME, ProfileStatus(Status.UNAVAILABLE).encode(), 1.0)
    # Ann's reply interval ends first, although she was seen before the others.
    session.on_text(52, REPLY_INTERVAL, 0.0)
    assert set(session._peers) == {50, 51, 52}


def test_flood_does_not_reset_the_reply_interval() -> None:
    session = node(max_profiles=1, max_peers=3)
    for sender in range(100, 100 + BUDGET):
        session.on_text(sender, 0.0, 0.0)
    session.on_packet(ANN, ME, ProfileRequest(1).encode(), 1.0)
    for sender in range(1000, 1100):
        session.on_text(sender, 2.0, 0.0)
    assert not session.on_packet(ANN, ME, ProfileRequest(1).encode(), 3.0).sends


def test_request_for_the_reserved_model_is_answered() -> None:
    session = node(own_profile=profile(1), sharing="everyone")
    (reply,) = session.on_packet(ANN, ME, ProfileRequest(0).encode(), 0.0).sends
    assert parse_packet(reply.payload) == ProfileStatus(Status.UNAVAILABLE)


def test_expired_voices_do_not_linger_in_memory() -> None:
    session = node()
    learn(session, ANN)
    session.on_text(99, PROFILE_MAX_AGE, 0.0)
    assert session._peers[ANN].profile is None


def test_unknown_sharing_is_rejected() -> None:
    with pytest.raises(ValueError, match="sharing"):
        node(sharing="anyone")


def test_sharing_list_is_copied() -> None:
    nodes = {ANN}
    session = node(own_profile=profile(1), sharing=nodes)
    nodes.clear()
    (reply,) = session.on_packet(ANN, ME, ProfileRequest(1).encode(), 0.0).sends
    assert reply.payload == profile(1).encode()
