#!/usr/bin/env python3
"""Writes Tests/LoRaVoiceRadioTests/Fixtures/meshtastic.json.

The messages between a phone and a Meshtastic radio are encoded here with Meshtastic's own
Python library, so that the Swift code is tested against bytes that it did not make itself.
Run it again when a message is added to Sources/LoRaVoiceRadio/MeshWire.swift:

    pip install meshtastic
    python3 ios/core/tools/make_radio_fixtures.py
"""

import importlib.metadata
import json
import pathlib

from meshtastic.protobuf import channel_pb2, config_pb2, mesh_pb2, module_config_pb2, portnums_pb2

ANN = 0x0A0A0A0A
BOB = 0x11111111
CAROL = 0x22222222
BROADCAST = 0xFFFFFFFF
KEY = bytes(range(1, 33))
OTHER_KEY = bytes(range(101, 133))

# A profile request of LoRa-Voice (core/protocol.md, section 3.2): model 1, no profile known.
REQUEST = bytes.fromhex("4c5602020100000000000000")


def from_radio(**fields):
    return mesh_pb2.FromRadio(**fields)


def packet(sender, to, port, payload, **fields):
    data = {key[5:]: fields.pop(key) for key in list(fields) if key.startswith("data_")}
    return mesh_pb2.MeshPacket(
        to=to,
        decoded=mesh_pb2.Data(portnum=port, payload=payload, **data),
        **({"from": sender} if sender else {}),
        **fields,
    )


def routing(error):
    return mesh_pb2.Routing(error_reason=error).SerializeToString(deterministic=True)


def user(name, short, **fields):
    return mesh_pb2.User(long_name=name, short_name=short, **fields)


FROM_RADIO = {
    "my-info": from_radio(id=1, my_info=mesh_pb2.MyNodeInfo(my_node_num=ANN, reboot_count=7, min_app_version=30200)),
    "own-node": from_radio(
        id=2,
        node_info=mesh_pb2.NodeInfo(
            num=ANN,
            user=user("Ann's radio", "ANN", id="!0a0a0a0a", hw_model=mesh_pb2.HELTEC_V3, public_key=KEY),
            last_heard=1_800_000_000,
            snr=6.25,
        ),
    ),
    "licensed-node": from_radio(
        node_info=mesh_pb2.NodeInfo(num=ANN, user=user("DL1ANN", "ANN", is_licensed=True)),
    ),
    "other-node": from_radio(
        node_info=mesh_pb2.NodeInfo(
            num=BOB,
            user=user("Bob", "BOB", public_key=OTHER_KEY, role=config_pb2.Config.DeviceConfig.CLIENT_MUTE),
            last_heard=1_800_000_123,
            hops_away=0,
            channel=1,
            via_mqtt=True,
        ),
    ),
    "repeater-node": from_radio(
        node_info=mesh_pb2.NodeInfo(
            num=CAROL,
            user=user("  ", "RPT", is_unmessagable=True),
            hops_away=3,
        ),
    ),
    "ignored-node": from_radio(node_info=mesh_pb2.NodeInfo(num=0x33333333, user=user("Mallory", "MAL"), is_ignored=True)),
    "bare-node": from_radio(node_info=mesh_pb2.NodeInfo(num=0x44444444)),
    "metadata": from_radio(
        metadata=mesh_pb2.DeviceMetadata(firmware_version="2.7.11.ee68575", device_state_version=24, hasPKC=True),
    ),
    "old-metadata": from_radio(metadata=mesh_pb2.DeviceMetadata(firmware_version="2.3.14.64531fa")),
    "channel-primary": from_radio(
        channel=channel_pb2.Channel(
            index=0,
            settings=channel_pb2.ChannelSettings(psk=b"\x01"),
            role=channel_pb2.Channel.PRIMARY,
        ),
    ),
    "channel-secondary": from_radio(
        channel=channel_pb2.Channel(
            index=1,
            settings=channel_pb2.ChannelSettings(psk=bytes(16), name="friends", id=77),
            role=channel_pb2.Channel.SECONDARY,
        ),
    ),
    "channel-disabled": from_radio(channel=channel_pb2.Channel(index=2)),
    "config-lora": from_radio(
        config=config_pb2.Config(
            lora=config_pb2.Config.LoRaConfig(
                use_preset=True,
                region=config_pb2.Config.LoRaConfig.EU_868,
                hop_limit=5,
                tx_enabled=True,
            ),
        ),
    ),
    "config-device": from_radio(
        config=config_pb2.Config(device=config_pb2.Config.DeviceConfig(role=config_pb2.Config.DeviceConfig.CLIENT)),
    ),
    "module-config": from_radio(
        moduleConfig=module_config_pb2.ModuleConfig(mqtt=module_config_pb2.ModuleConfig.MQTTConfig(enabled=False)),
    ),
    "config-complete": from_radio(config_complete_id=69420),
    "nodes-complete": from_radio(config_complete_id=69421),
    "rebooted": from_radio(rebooted=True),
    "queue-accepted": from_radio(
        queueStatus=mesh_pb2.QueueStatus(res=0, free=15, maxlen=16, mesh_packet_id=0x12345678),
    ),
    "queue-refused": from_radio(queueStatus=mesh_pb2.QueueStatus(res=39, free=16, maxlen=16, mesh_packet_id=0x12345678)),
    "queue-negative": from_radio(queueStatus=mesh_pb2.QueueStatus(res=-1, mesh_packet_id=5)),
    "heartbeat-answer": from_radio(queueStatus=mesh_pb2.QueueStatus(free=16, maxlen=16)),
    "text-broadcast": from_radio(
        id=40,
        packet=packet(
            BOB,
            BROADCAST,
            portnums_pb2.TEXT_MESSAGE_APP,
            "hello über die Berge".encode(),
            id=0xCAFE0001,
            rx_time=1_800_000_200,
            rx_snr=-7.5,
            rx_rssi=-101,
            hop_limit=2,
            hop_start=3,
            relay_node=0x22,
            data_bitfield=1,
        ),
    ),
    "text-heard-directly": from_radio(
        packet=packet(
            BOB,
            BROADCAST,
            portnums_pb2.TEXT_MESSAGE_APP,
            b"near",
            id=0xCAFE0010,
            rx_time=1_800_000_400,
            data_bitfield=0,
        ),
    ),
    "text-direct": from_radio(
        packet=packet(
            BOB,
            ANN,
            portnums_pb2.TEXT_MESSAGE_APP,
            b"psst",
            id=0xCAFE0002,
            pki_encrypted=True,
            public_key=OTHER_KEY,
            hop_limit=3,
            hop_start=3,
            want_ack=True,
        ),
    ),
    "text-on-channel-1": from_radio(
        packet=packet(BOB, BROADCAST, portnums_pb2.TEXT_MESSAGE_APP, b"friends only", id=0xCAFE0003, channel=1),
    ),
    "reaction": from_radio(
        packet=packet(BOB, BROADCAST, portnums_pb2.TEXT_MESSAGE_APP, "👍".encode(), id=0xCAFE0004, data_emoji=1, data_reply_id=0xCAFE0001),
    ),
    "control": from_radio(
        packet=packet(BOB, ANN, portnums_pb2.PRIVATE_APP, REQUEST, id=0xCAFE0005, pki_encrypted=True, public_key=OTHER_KEY),
    ),
    "control-in-the-open": from_radio(
        packet=packet(BOB, ANN, portnums_pb2.PRIVATE_APP, REQUEST, id=0xCAFE0006),
    ),
    "ack-by-receiver": from_radio(
        packet=packet(
            BOB,
            ANN,
            portnums_pb2.ROUTING_APP,
            routing(mesh_pb2.Routing.NONE),
            id=0xCAFE0007,
            data_request_id=0x12345678,
            priority=mesh_pb2.MeshPacket.ACK,
        ),
    ),
    "ack-by-own-radio": from_radio(
        packet=packet(ANN, ANN, portnums_pb2.ROUTING_APP, routing(mesh_pb2.Routing.NONE), id=0xCAFE0008, data_request_id=0x12345678),
    ),
    "ack-without-sender": from_radio(
        packet=packet(0, ANN, portnums_pb2.ROUTING_APP, routing(mesh_pb2.Routing.NONE), id=0xCAFE0009, data_request_id=0x12345678),
    ),
    "nak-nobody-heard": from_radio(
        packet=packet(
            ANN,
            ANN,
            portnums_pb2.ROUTING_APP,
            routing(mesh_pb2.Routing.MAX_RETRANSMIT),
            id=0xCAFE000A,
            data_request_id=0x12345678,
        ),
    ),
    "nak-unknown-key": from_radio(
        packet=packet(
            BOB,
            ANN,
            portnums_pb2.ROUTING_APP,
            routing(mesh_pb2.Routing.PKI_UNKNOWN_PUBKEY),
            id=0xCAFE000B,
            data_request_id=0x12345678,
        ),
    ),
    "route-reply": from_radio(
        packet=packet(
            BOB,
            ANN,
            portnums_pb2.ROUTING_APP,
            mesh_pb2.Routing(route_reply=mesh_pb2.RouteDiscovery(route=[CAROL])).SerializeToString(deterministic=True),
            id=0xCAFE000C,
            data_request_id=0x12345678,
        ),
    ),
    "node-info-packet": from_radio(
        packet=packet(
            CAROL,
            BROADCAST,
            portnums_pb2.NODEINFO_APP,
            user("Carol", "CAR", id="!22222222", public_key=KEY).SerializeToString(deterministic=True),
            id=0xCAFE000D,
            rx_time=1_800_000_300,
            hop_limit=1,
            hop_start=3,
        ),
    ),
    "undecrypted": from_radio(
        packet=mesh_pb2.MeshPacket(**{"from": BOB}, to=BROADCAST, channel=9, encrypted=b"\x01\x02\x03", id=0xCAFE000E),
    ),
    "log": from_radio(log_record=mesh_pb2.LogRecord(message="boot", time=5)),
}

TO_RADIO = {
    "want-config": mesh_pb2.ToRadio(want_config_id=69420),
    "want-nodes": mesh_pb2.ToRadio(want_config_id=69421),
    "heartbeat": mesh_pb2.ToRadio(heartbeat=mesh_pb2.Heartbeat(nonce=2)),
    "disconnect": mesh_pb2.ToRadio(disconnect=True),
    "text-to-everyone": mesh_pb2.ToRadio(
        packet=packet(0, BROADCAST, portnums_pb2.TEXT_MESSAGE_APP, b"hello", id=0x12345678, want_ack=True, hop_limit=3),
    ),
    "text-to-one": mesh_pb2.ToRadio(
        packet=packet(0, BOB, portnums_pb2.TEXT_MESSAGE_APP, "nur für dich".encode(), id=0x12345679, want_ack=True, hop_limit=5, channel=1),
    ),
    "control": mesh_pb2.ToRadio(
        packet=packet(0, BOB, portnums_pb2.PRIVATE_APP, REQUEST, id=0x1234567A, want_ack=True, hop_limit=3),
    ),
}


def encode(messages):
    return {name: message.SerializeToString(deterministic=True).hex() for name, message in messages.items()}


def main():
    versions = {name: importlib.metadata.version(name) for name in ("meshtastic", "protobuf")}
    fixtures = {
        "made_with": f"meshtastic {versions['meshtastic']} for Python, protobuf {versions['protobuf']}",
        "from_radio": encode(FROM_RADIO),
        "to_radio": encode(TO_RADIO),
    }
    target = pathlib.Path(__file__).resolve().parent.parent / "Tests/LoRaVoiceRadioTests/Fixtures/meshtastic.json"
    target.write_text(json.dumps(fixtures, indent=2) + "\n")
    print(f"{len(FROM_RADIO)} messages from the radio and {len(TO_RADIO)} to it, in {target}")


if __name__ == "__main__":
    main()
