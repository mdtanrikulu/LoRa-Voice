"""Nodes talking to each other over a simulated mesh."""

from __future__ import annotations

import pytest
from simulation import Full, Mesh, Participant, Transmission, VirtualTime

from lora_voice.errors import SynthesisError
from lora_voice.node import HOLD_SECONDS
from lora_voice.protocol import (
    BROADCAST,
    CONTROL_PORT,
    ProfileRequest,
    ProfileStatus,
    VoiceProfile,
    parse_packet,
)

ANN, BOB, CARL = 0x11, 0x22, 0x33
ANNS_VOICE = VoiceProfile.from_embedding([1.0] * 192)
BOBS_VOICE = VoiceProfile.from_embedding([-1.0] * 192)


@pytest.fixture
def mesh() -> Mesh:
    return Mesh(VirtualTime())


def pair(mesh: Mesh) -> tuple[Participant, Participant]:
    ann = Participant(mesh, ANN, "Ann", own_profile=ANNS_VOICE, sharing="everyone")
    bob = Participant(mesh, BOB, "Bob", own_profile=BOBS_VOICE, sharing="everyone")
    return ann, bob


def lose(mesh: Mesh, *numbers: int) -> None:
    """Lose the control packets with these positions, counted from 0."""
    seen = 0

    def is_lost(transmission: Transmission) -> bool:
        nonlocal seen
        if transmission.port != CONTROL_PORT:
            return False
        seen += 1
        return seen - 1 in numbers

    mesh.is_lost = is_lost


def test_request_profile_speech(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    ann.node.send("Hello Bob.")
    mesh.time.run(30)
    # 0.5 s text + 1 s jitter + 0.5 s request + 0.5 s profile
    assert bob.talker.said == [(1002.5, "Hello Bob.", ANNS_VOICE)]
    request, reply = mesh.control()
    assert (request.sender, request.to) == (BOB, ANN)
    assert parse_packet(request.payload) == ProfileRequest(1, 0)
    assert (reply.sender, reply.to) == (ANN, BOB)
    assert len(reply.payload) == 112

    ann.node.send("Another one.")
    mesh.time.run(30)
    assert bob.voices() == [ANNS_VOICE, ANNS_VOICE]
    assert len(mesh.control()) == 2, "the voice is asked for only once"


def test_both_directions(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    ann.node.send("Hello Bob.")
    bob.node.send("Hello Ann.")
    mesh.time.run(30)
    assert bob.voices() == [ANNS_VOICE]
    assert ann.voices() == [BOBS_VOICE]


def test_message_waits_ten_seconds_at_most_for_a_lost_voice(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    lose(mesh, 1)
    ann.node.send("Hello Bob.")
    mesh.time.run(20)
    assert bob.talker.said == [(1000.5 + HOLD_SECONDS, "Hello Bob.", None)]

    ann.node.send("Still there?")
    mesh.time.run(5)
    assert bob.talker.said[1][0] == 1020.5, "only the first message waits"

    mesh.time.run(300)
    ann.node.send("Third.")
    mesh.time.run(1)
    assert bob.voices() == [None, None, None], "a repeated request delays nothing"
    mesh.time.run(5)
    ann.node.send("Fourth.")
    mesh.time.run(1)
    assert bob.voices()[-1] == ANNS_VOICE, "the request was repeated after 300 s"


def test_only_the_first_message_ever_waits(mesh: Mesh) -> None:
    """Ordinary nodes never answer. They are asked again from time to time."""
    ann, bob = pair(mesh)
    mesh.is_lost = lambda transmission: transmission.port == CONTROL_PORT
    sent = []
    for _ in range(5):
        sent.append(mesh.time.now())
        ann.node.send("Hello.")
        mesh.time.run(90_000)
    waits = [said[0] - at for said, at in zip(bob.talker.said, sent, strict=True)]
    assert waits == [0.5 + HOLD_SECONDS, 0.5, 0.5, 0.5, 0.5]
    assert len(mesh.control()) == 5


def test_lost_request(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    lose(mesh, 0)
    for _ in range(6):
        ann.node.send("Hello.")
        mesh.time.run(100)
    assert bob.voices() == [None, None, None, None, None, ANNS_VOICE]


def test_voice_survives_heavy_loss(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    lose(mesh, 0, 2)
    for _ in range(16):
        ann.node.send("Hello.")
        mesh.time.run(100)
    assert bob.voices()[-1] == ANNS_VOICE
    assert len(bob.talker.said) == 16


def test_messages_behind_the_first_keep_their_order(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    lose(mesh, 1)
    for text in ("One.", "Two.", "Three."):
        ann.node.send(text)
        mesh.time.run(1)
    mesh.time.run(20)
    assert [text for _, text, _ in bob.talker.said] == ["One.", "Two.", "Three."]


def test_many_messages_do_not_wait(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    lose(mesh, 1)
    for number in range(8):
        ann.node.send(f"{number}")
    mesh.time.run(1)
    assert len(bob.talker.said) == 8
    mesh.time.run(30)
    assert len(bob.talker.said) == 8, "the timer does not speak them again"


def test_others_do_not_wait_for_a_silent_node(mesh: Mesh) -> None:
    _, bob = pair(mesh)
    carl = Participant(mesh, CARL, own_profile=ANNS_VOICE, sharing="everyone")
    lose(mesh, 0)
    mesh.radios[ANN].send_text("Hello.")
    mesh.time.run(1.6)
    carl.node.send("Hi.")
    mesh.time.run(30)
    assert [text for _, text, _ in bob.talker.said] == ["Hi.", "Hello."]


def test_unshared_voice_is_replaced_at_once(mesh: Mesh) -> None:
    ann = Participant(mesh, ANN, own_profile=ANNS_VOICE)
    bob = Participant(mesh, BOB)
    ann.node.send("Hello Bob.")
    mesh.time.run(30)
    assert bob.talker.said == [(1002.5, "Hello Bob.", None)]
    (status,) = (parse_packet(entry.payload) for entry in mesh.control() if entry.sender == ANN)
    assert isinstance(status, ProfileStatus)


def test_voice_is_shared_with_chosen_nodes_only(mesh: Mesh) -> None:
    ann = Participant(mesh, ANN, own_profile=ANNS_VOICE, sharing=[BOB])
    bob, carl = Participant(mesh, BOB), Participant(mesh, CARL)
    ann.node.send("Hello.")
    mesh.time.run(30)
    assert bob.voices() == [ANNS_VOICE]
    assert carl.voices() == [None]


def test_deleted_voice_is_not_given_away(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    ann.own_profile = None
    ann.node.send("Hello.")
    mesh.time.run(30)
    assert bob.voices() == [None]


def test_display_only_node_asks_for_nothing_but_shares(mesh: Mesh) -> None:
    ann = Participant(mesh, ANN, own_profile=ANNS_VOICE, sharing="everyone", talker=None)
    bob = Participant(mesh, BOB, own_profile=BOBS_VOICE, sharing="everyone")
    bob.node.send("Hello Ann.")
    ann.node.send("Hello Bob.")
    mesh.time.run(30)
    assert [message.text for message in ann.display.messages] == ["Hello Ann."]
    assert {entry.sender for entry in mesh.control()} == {ANN, BOB}
    assert len(mesh.control()) == 2
    assert bob.voices() == [ANNS_VOICE]


def test_long_speech_is_split_and_sent_in_order(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    sentences = [f"This is sentence number {number} of a long speech." for number in range(20)]
    ann.node.send(" ".join(sentences))
    mesh.time.run(60)
    assert len(ann.display.sent_texts) > 3
    assert all(len(text.encode()) <= 200 for text in ann.display.sent_texts)
    assert " ".join(text for _, text, _ in bob.talker.said) == " ".join(sentences)


def test_message_to_one_node(mesh: Mesh) -> None:
    ann = Participant(mesh, ANN, destination=BOB)
    bob, carl = Participant(mesh, BOB), Participant(mesh, CARL)
    ann.node.send("Only for you.")
    mesh.time.run(30)
    assert [message.direct for message in bob.display.messages] == [True]
    assert carl.display.messages == []


def test_own_messages_are_not_spoken(mesh: Mesh) -> None:
    ann = Participant(mesh, ANN)
    ann.node.on_text(ANN, BROADCAST, "An echo.")
    mesh.time.run(30)
    assert ann.talker.said == []
    assert ann.display.messages == []


def test_untrusted_text_is_cleaned_for_display(mesh: Mesh) -> None:
    Participant(mesh, ANN, "An\x1b[31mn‮")
    bob = Participant(mesh, BOB)
    mesh.radios[ANN].send_text("\x1b]0;title\x07 hello")
    mesh.radios[ANN].send_text("\x00\x07")
    mesh.time.run(1)
    (message,) = bob.display.messages
    assert (message.name, message.text, message.direct) == ("An[31mn", "]0;title hello", False)


def test_request_is_not_sent_when_a_late_reply_made_it_unnecessary(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    lose(mesh, 1)
    ann.node.send("Hello.")
    mesh.time.run(400)
    ann.node.send("Hello again.")
    mesh.time.run(0.6)
    ann.radio.send_packet(ANNS_VOICE.encode(), BOB)
    mesh.time.run(30)
    assert len([entry for entry in mesh.control() if entry.sender == BOB]) == 1
    ann.node.send("And again.")
    mesh.time.run(1)
    assert bob.voices()[-1] == ANNS_VOICE


def test_impossible_senders_are_ignored(mesh: Mesh) -> None:
    bob = Participant(mesh, BOB)
    for sender in (0, BROADCAST):
        bob.node.on_text(sender, BROADCAST, "Boo.")
    mesh.time.run(30)
    assert bob.display.messages == []
    assert bob.talker.said == []


def test_failure_to_send_is_shown(mesh: Mesh) -> None:
    ann, _ = pair(mesh)
    ann.radio.is_broken = True
    ann.node.send("Hello.")
    mesh.time.run(1)
    assert ann.display.notices[-1] == "Not sent: the radio is not connected."
    assert ann.display.sent_texts == []


def test_failure_to_send_a_control_packet_is_harmless(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    ann.node.send("Hello.")
    bob.radio.is_broken = True
    mesh.time.run(30)
    assert bob.voices() == [None]


def test_failure_to_speak_is_shown(mesh: Mesh) -> None:
    ann, bob = pair(mesh)
    bob.talker.failure = SynthesisError("out of memory")
    ann.node.send("Hello.")
    mesh.time.run(30)
    assert bob.display.notices[-1] == "Not spoken: out of memory."


def test_overload_is_shown(mesh: Mesh) -> None:
    ann = Participant(mesh, ANN, sending=Full())
    bob = Participant(mesh, BOB, speaking=Full())
    ann.node.send("Hello.")
    ann.radio.send_text("Hello.")
    mesh.time.run(30)
    assert "too many messages" in ann.display.notices[-1]
    assert "too many messages" in bob.display.notices[-1]


def test_connection_changes_are_shown(mesh: Mesh) -> None:
    ann = Participant(mesh, ANN)
    ann.node.on_disconnected()
    ann.node.on_connected(CARL)
    mesh.time.run(1)
    assert ann.display.notices == [
        "Connected as !00000011.",
        "Connection to the radio lost, trying again.",
        "Connected as !00000033.",
    ]
