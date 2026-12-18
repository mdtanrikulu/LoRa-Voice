from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from meshtastic.protobuf import mesh_pb2
from meshtastic_device import (
    ANN,
    ANN_KEY,
    BOB,
    ME,
    SECOND_CHANNEL,
    SimulatedDevice,
    mesh_packet,
)

from lora_voice.config import RadioConfig
from lora_voice.errors import RadioError
from lora_voice.protocol import BROADCAST, CONTROL_PORT, TEXT_PORT
from lora_voice.radio import MeshtasticRadio, open_interface

WAIT = 20
CARL = 0x33333333
NODE_INFO_PORT = 4


class Handler:
    def __init__(self) -> None:
        self.events: queue.Queue[tuple[Any, ...]] = queue.Queue()

    def on_connected(self, local_node: int) -> None:
        self.events.put(("connected", local_node))

    def on_disconnected(self) -> None:
        self.events.put(("disconnected",))

    def on_text(self, sender: int, to: int, text: str) -> None:
        self.events.put(("text", sender, to, text))

    def on_packet(self, sender: int, to: int, payload: bytes) -> None:
        self.events.put(("packet", sender, to, payload))

    def next(self) -> tuple[Any, ...]:
        return self.events.get(timeout=WAIT)


@pytest.fixture
def device() -> Iterator[SimulatedDevice]:
    device = SimulatedDevice()
    yield device
    device.close()


@pytest.fixture
def handler() -> Handler:
    return Handler()


@pytest.fixture
def radio(
    device: SimulatedDevice, handler: Handler, request: pytest.FixtureRequest
) -> Iterator[MeshtasticRadio]:
    radio = MeshtasticRadio(
        RadioConfig("tcp", device.address, channel=getattr(request, "param", 0))
    )
    radio.open(handler)
    assert handler.next() == ("connected", ME)
    yield radio
    radio.close()


def test_text_is_broadcast_with_acknowledgement(
    radio: MeshtasticRadio, device: SimulatedDevice
) -> None:
    radio.send_text("Grüße")
    packet = device.sent.get(timeout=WAIT)
    assert packet.to == BROADCAST
    assert packet.decoded.portnum == TEXT_PORT
    assert packet.decoded.payload == "Grüße".encode()
    assert packet.want_ack
    assert not packet.pki_encrypted


def test_encryption_is_left_to_the_device(radio: MeshtasticRadio, device: SimulatedDevice) -> None:
    radio.send_packet(b"LV", ANN)
    packet = device.sent.get(timeout=WAIT)
    assert (packet.to, packet.decoded.portnum, packet.want_ack) == (ANN, CONTROL_PORT, True)
    assert (packet.pki_encrypted, packet.public_key) == (False, b"")


def test_control_packets_must_be_authentic_if_the_key_is_known(
    radio: MeshtasticRadio, device: SimulatedDevice, handler: Handler
) -> None:
    device.deliver(mesh_packet(ANN, b"LV forged", CONTROL_PORT))
    device.deliver(mesh_packet(ANN, b"LV real", CONTROL_PORT, encrypted=True))
    device.deliver(mesh_packet(BOB, b"LV no key", CONTROL_PORT))
    # Broadcasts cannot be encrypted with public keys, and texts need not be.
    device.deliver(mesh_packet(ANN, b"text", TEXT_PORT, to=BROADCAST))
    assert handler.next() == ("packet", ANN, ME, b"LV real")
    assert handler.next() == ("packet", BOB, ME, b"LV no key")
    assert handler.next() == ("text", ANN, BROADCAST, "text")


def test_invalid_packets_are_not_sent(radio: MeshtasticRadio) -> None:
    with pytest.raises(ValueError, match="never broadcast"):
        radio.send_packet(b"LV", BROADCAST)
    with pytest.raises(ValueError, match="201"):
        radio.send_text("a" * 201)
    with pytest.raises(ValueError, match="220"):
        radio.send_packet(bytes(220), ANN)
    with pytest.raises(ValueError, match="got 0"):
        radio.send_text("")


@pytest.mark.parametrize("radio", [SECOND_CHANNEL], indirect=True)
def test_only_the_configured_channel_is_used(
    radio: MeshtasticRadio, device: SimulatedDevice, handler: Handler
) -> None:
    radio.send_text("hi")
    assert device.sent.get(timeout=WAIT).channel == SECOND_CHANNEL
    device.deliver(mesh_packet(ANN, b"wrong channel", TEXT_PORT, channel=0))
    device.deliver(mesh_packet(ANN, b"LV wrong", CONTROL_PORT, channel=0))
    device.deliver(mesh_packet(ANN, b"right", TEXT_PORT, to=BROADCAST, channel=SECOND_CHANNEL))
    device.deliver(mesh_packet(ANN, b"LV direct", CONTROL_PORT, channel=0, encrypted=True))
    assert handler.next() == ("text", ANN, BROADCAST, "right")
    assert handler.next() == ("packet", ANN, ME, b"LV direct")


def test_texts_that_are_not_utf8_are_ignored(
    radio: MeshtasticRadio, device: SimulatedDevice, handler: Handler
) -> None:
    device.deliver(mesh_packet(ANN, b"\xff\xfe", TEXT_PORT))
    device.deliver(mesh_packet(ANN, b"fine", TEXT_PORT))
    assert handler.next() == ("text", ANN, ME, "fine")


def test_reactions_are_ignored(
    radio: MeshtasticRadio, device: SimulatedDevice, handler: Handler
) -> None:
    reaction = mesh_packet(ANN, "\N{THUMBS UP SIGN}".encode(), TEXT_PORT)
    reaction.decoded.emoji = 1
    device.deliver(reaction)
    device.deliver(mesh_packet(ANN, b"fine", TEXT_PORT))
    assert handler.next() == ("text", ANN, ME, "fine")


def test_names_of_nodes(radio: MeshtasticRadio) -> None:
    assert radio.node_name(ANN) == "Ann"
    assert radio.node_name(12345) == ""


def test_lost_connection_is_opened_again(
    radio: MeshtasticRadio, device: SimulatedDevice, handler: Handler
) -> None:
    device.accepting = False
    device.disconnect()
    assert handler.next() == ("disconnected",)
    with pytest.raises(RadioError, match="not connected"):
        radio.send_text("lost")
    device.accepting = True
    assert handler.next() == ("connected", ME)
    radio.send_text("back")
    assert device.sent.get(timeout=WAIT).decoded.payload == b"back"
    device.deliver(mesh_packet(ANN, b"hello again", TEXT_PORT))
    assert handler.next() == ("text", ANN, ME, "hello again")


def test_sending_fails_as_long_as_the_connection_is_lost(
    radio: MeshtasticRadio, device: SimulatedDevice
) -> None:
    """The library on its own would discard what is sent meanwhile, without an error."""
    device.accepting = False
    device.disconnect()
    time.sleep(0.5)
    with pytest.raises(RadioError):
        radio.send_text("Is anybody there?")
    started = time.monotonic()
    radio.close()
    assert time.monotonic() - started < 5
    assert device.sent.empty()


def test_texts_keep_the_distance_the_firmware_demands(
    radio: MeshtasticRadio, device: SimulatedDevice
) -> None:
    for text in ("one", "two"):
        radio.send_text(text)
        radio.send_packet(b"LV", BOB)  # Control packets need no distance.
    received = [device.sent.get(timeout=WAIT).decoded.payload for _ in range(4)]
    assert received == [b"one", b"LV", b"two", b"LV"]
    assert device.refused.empty()


def test_closing_does_not_wait_for_the_next_text(radio: MeshtasticRadio) -> None:
    radio.send_text("one")
    errors: list[RadioError] = []

    def send() -> None:
        try:
            radio.send_text("two")
        except RadioError as error:
            errors.append(error)

    thread = threading.Thread(target=send)
    started = time.monotonic()
    thread.start()
    radio.close()
    thread.join(WAIT)
    assert time.monotonic() - started < 2
    assert errors


def test_packets_that_arrive_while_connecting_are_kept(
    device: SimulatedDevice, handler: Handler
) -> None:
    """The device hands over what it received while the computer was away."""
    device.early = [mesh_packet(BOB, b"%d" % i, TEXT_PORT, to=BROADCAST) for i in range(20)]

    def connect(config: RadioConfig) -> Any:
        interface = open_interface(config)
        time.sleep(0.5)
        return interface

    radio = MeshtasticRadio(RadioConfig("tcp", device.address), connect)
    radio.open(handler)
    try:
        assert handler.next() == ("connected", ME)
        assert [handler.next()[3] for _ in range(20)] == [str(i) for i in range(20)]
    finally:
        radio.close()


def test_nothing_arrives_after_closing(device: SimulatedDevice, handler: Handler) -> None:
    from pubsub import pub

    radio = MeshtasticRadio(RadioConfig("tcp", device.address))
    radio.open(handler)
    interface = radio._interface
    radio.close()
    assert handler.next() == ("connected", ME)
    for topic in ("meshtastic.receive.text", "meshtastic.receive.data.PRIVATE_APP"):
        assert not pub.getDefaultTopicMgr().getTopic(topic).getListeners()
    pub.sendMessage(
        "meshtastic.receive.text",
        packet={"from": ANN, "to": ME, "decoded": {"payload": b"late"}},
        interface=interface,
    )
    assert handler.events.empty()
    radio.close()


def test_channel_must_exist(device: SimulatedDevice, handler: Handler) -> None:
    radio = MeshtasticRadio(RadioConfig("tcp", device.address, channel=5))
    with pytest.raises(RadioError, match="channel 5 is not set up") as caught:
        radio.open(handler)
    assert caught.value.hint
    radio.close()


def test_attempts_to_reconnect_slow_down(handler: Handler, monkeypatch: pytest.MonkeyPatch) -> None:
    """One second, then twice as long each time, up to a minute."""
    interface = SimpleNamespace(
        myInfo=SimpleNamespace(my_node_num=ME),
        isConnected=threading.Event(),
        localNode=SimpleNamespace(getChannelByChannelIndex=lambda index: SimpleNamespace(role=1)),
        close=lambda: None,
    )
    interface.isConnected.set()
    attempts = 0

    def connect(config: RadioConfig) -> Any:
        nonlocal attempts
        attempts += 1
        if 1 < attempts < 10:
            raise RadioError("not there")
        return interface

    radio = MeshtasticRadio(RadioConfig(), connect)
    delays: list[float] = []
    original = radio._closing.wait

    def wait(delay: float) -> bool:
        delays.append(delay)
        return original(0)

    monkeypatch.setattr(radio._closing, "wait", wait)
    radio.open(handler)
    radio._on_lost(object())
    assert not radio._lost.is_set(), "another program's interface"
    radio._on_lost(interface)
    assert [handler.next()[0] for _ in range(3)] == ["connected", "disconnected", "connected"]
    assert delays == [1, 2, 4, 8, 16, 32, 60, 60, 60]
    radio.close()


def refused(config: RadioConfig) -> RadioError:
    with pytest.raises(RadioError) as caught:
        open_interface(config)
    assert caught.value.hint
    return caught.value


def test_connection_errors_are_explained(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    import meshtastic.util

    assert "needs an address" in str(refused(RadioConfig("tcp")))
    assert "not a valid address" in str(refused(RadioConfig("tcp", "host:x")))
    assert "cannot connect to 127.0.0.1:1" in str(refused(RadioConfig("tcp", "127.0.0.1:1")))
    assert "cannot connect to /dev/absent" in str(refused(RadioConfig("serial", "/dev/absent")))

    monkeypatch.setattr(meshtastic.util, "findPorts", lambda _: [])
    assert "no Meshtastic device" in str(refused(RadioConfig("serial")))
    monkeypatch.setattr(meshtastic.util, "findPorts", lambda _: ["/dev/a", "/dev/b"])
    assert "/dev/a, /dev/b" in str(refused(RadioConfig("serial")))
    monkeypatch.setattr(meshtastic.util, "findPorts", lambda _: ["/dev/absent"])
    assert "cannot connect" in str(refused(RadioConfig("serial")))


def test_missing_permission_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    from meshtastic import serial_interface

    def deny(*_: object, **__: object) -> None:
        raise PermissionError(13, "Permission denied", "/dev/ttyUSB0")

    monkeypatch.setattr(serial_interface, "SerialInterface", deny)
    error = refused(RadioConfig("serial", "/dev/ttyUSB0"))
    assert "no permission to open /dev/ttyUSB0" in str(error)


@pytest.mark.parametrize(
    ("address", "expected"),
    [("radio.local", ("radio.local", 4403)), ("10.0.0.2:99", ("10.0.0.2", 99)),
     ("fe80::1", ("fe80::1", 4403))],
)  # fmt: skip
def test_tcp_addresses(
    address: str, expected: tuple[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    from meshtastic import tcp_interface

    class Interface:
        def __init__(self, host: str, portNumber: int, timeout: int) -> None:  # noqa: N803
            self.target = host, portNumber

    monkeypatch.setattr(tcp_interface, "TCPInterface", Interface)
    assert open_interface(RadioConfig("tcp", address)).target == expected


def test_bluetooth_gets_the_address(monkeypatch: pytest.MonkeyPatch) -> None:
    from meshtastic import ble_interface

    monkeypatch.setattr(ble_interface, "BLEInterface", lambda address, timeout: address)
    assert open_interface(RadioConfig("ble", "Mesh_1234")) == "Mesh_1234"
    assert open_interface(RadioConfig("ble")) is None


def fake_interface(**changes: Any) -> Any:
    interface = SimpleNamespace(
        myInfo=SimpleNamespace(my_node_num=ME),
        isConnected=threading.Event(),
        localNode=SimpleNamespace(getChannelByChannelIndex=lambda index: SimpleNamespace(role=1)),
        closed=threading.Event(),
    )
    interface.close = interface.closed.set
    interface.isConnected.set()
    vars(interface).update(changes)
    return interface


@pytest.mark.parametrize("answers_in_time", [True, False])
def test_closing_while_connecting(
    handler: Handler, monkeypatch: pytest.MonkeyPatch, answers_in_time: bool
) -> None:
    """The connection that is made after close() began must not stay open."""
    monkeypatch.setattr("lora_voice.radio._CLOSE_TIMEOUT", 5.0 if answers_in_time else 0.1)
    first, second = fake_interface(), fake_interface()
    connecting, answer = threading.Event(), threading.Event()

    def connect(config: RadioConfig) -> Any:
        if not first.closed.is_set():
            return first
        connecting.set()
        answer.wait(WAIT)
        return second

    radio = MeshtasticRadio(RadioConfig(), connect)
    radio.open(handler)
    radio._on_lost(first)
    assert connecting.wait(WAIT)
    closing = threading.Thread(target=radio.close, daemon=True)
    closing.start()
    if answers_in_time:
        assert radio._closing.wait(WAIT)
        answer.set()
    closing.join(WAIT)
    assert not closing.is_alive()
    answer.set()
    assert second.closed.wait(WAIT)
    radio._thread.join(WAIT)
    assert not radio._thread.is_alive()
    assert [handler.next()[0] for _ in range(2)] == ["connected", "disconnected"]
    assert handler.events.empty()


def test_unexpected_errors_do_not_end_reconnecting(
    handler: Handler, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, broken, last = fake_interface(), fake_interface(myInfo=None), fake_interface()
    interfaces: list[Any] = [first, ValueError("a library error"), broken, last]

    def connect(config: RadioConfig) -> Any:
        result = interfaces.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    radio = MeshtasticRadio(RadioConfig(), connect)
    original = radio._closing.wait
    monkeypatch.setattr(radio._closing, "wait", lambda delay: original(0))
    radio.open(handler)
    radio._on_lost(first)
    assert [handler.next()[0] for _ in range(3)] == ["connected", "disconnected", "connected"]
    assert broken.closed.is_set()
    radio.close()
    assert last.closed.is_set()


def node_info(sender: int, key: bytes = b"") -> Any:
    user = mesh_pb2.User(id=f"!{sender:08x}", long_name="X", short_name="X", public_key=key)
    return mesh_packet(sender, user.SerializeToString(), NODE_INFO_PORT, to=BROADCAST)


def test_forged_node_info_does_not_lift_the_need_for_encryption(
    radio: MeshtasticRadio, device: SimulatedDevice, handler: Handler
) -> None:
    device.deliver(node_info(ANN))
    device.deliver(mesh_packet(ANN, b"LV forged", CONTROL_PORT))
    device.deliver(mesh_packet(ANN, b"LV real", CONTROL_PORT, encrypted=True))
    assert handler.next() == ("packet", ANN, ME, b"LV real")
    assert not radio._user(ANN).get("publicKey"), "the library has forgotten the key"


def test_keys_are_learned_from_node_info_and_encrypted_packets(
    radio: MeshtasticRadio, device: SimulatedDevice, handler: Handler
) -> None:
    device.deliver(node_info(BOB, ANN_KEY))
    device.deliver(node_info(BOB))
    device.deliver(mesh_packet(BOB, b"LV forged", CONTROL_PORT))
    device.deliver(mesh_packet(CARL, b"LV real", CONTROL_PORT, encrypted=True))
    device.deliver(mesh_packet(CARL, b"LV forged", CONTROL_PORT))
    device.deliver(mesh_packet(ANN, b"end", TEXT_PORT))
    assert handler.next() == ("packet", CARL, ME, b"LV real")
    assert handler.next() == ("text", ANN, ME, "end")


def test_keys_are_learned_from_the_device_while_connected(
    radio: MeshtasticRadio, device: SimulatedDevice, handler: Handler
) -> None:
    user = mesh_pb2.User(id=f"!{CARL:08x}", public_key=ANN_KEY)
    device._send(mesh_pb2.FromRadio(node_info=mesh_pb2.NodeInfo(num=CARL, user=user)))
    device.deliver(mesh_packet(CARL, b"LV forged", CONTROL_PORT))
    device.deliver(mesh_packet(ANN, b"end", TEXT_PORT))
    assert handler.next() == ("text", ANN, ME, "end")


def test_keys_are_remembered_when_the_connection_was_lost(handler: Handler) -> None:
    first = fake_interface(nodesByNum={ANN: {"num": ANN, "user": {"publicKey": "AAAA"}}, BOB: {}})
    second = fake_interface(nodesByNum={})
    interfaces = [first, second]
    radio = MeshtasticRadio(RadioConfig(), lambda config: interfaces.pop(0))
    radio.open(handler)
    radio._on_lost(first)
    assert [handler.next()[0] for _ in range(3)] == ["connected", "disconnected", "connected"]
    for sender in (ANN, BOB):
        packet = {"from": sender, "to": ME, "decoded": {"payload": b"LV"}}
        radio._on_control(packet, second)
    assert handler.next() == ("packet", BOB, ME, b"LV")
    radio.close()


def test_failed_opening_leaves_no_listeners(handler: Handler) -> None:
    from pubsub import pub

    def connect(config: RadioConfig) -> Any:
        raise RadioError("not there")

    with pytest.raises(RadioError):
        MeshtasticRadio(RadioConfig(), connect).open(handler)
    assert not pub.getDefaultTopicMgr().getTopic("meshtastic.receive.text").getListeners()
