"""A Meshtastic device simulated on a TCP port.

It speaks the device's stream protocol, so tests exercise the real Meshtastic
library and not a stand-in for it.
"""

from __future__ import annotations

import contextlib
import queue
import socket
import threading
import time

from meshtastic.protobuf import channel_pb2, mesh_pb2, portnums_pb2

ME, ANN, BOB = 0x0A0A0A0A, 0x11111111, 0x22222222
ANN_KEY = bytes(range(32))
PRIVATE_KEY = b"a private key of thirty-two byte"
SECOND_CHANNEL = 2
TEXT_INTERVAL = 2.0
"""As in firmware since 2.7: a text that follows sooner is refused."""


class SimulatedDevice:
    """Channels 0 and 2 exist. Ann's public key is known, Bob's is not."""

    def __init__(self) -> None:
        self.sent: queue.Queue[mesh_pb2.MeshPacket] = queue.Queue()
        """Packets the computer gave to the device."""
        self.refused: queue.Queue[mesh_pb2.MeshPacket] = queue.Queue()
        self.accepting = True
        self.early: list[mesh_pb2.MeshPacket] = []
        """Packets that are handed over together with the configuration."""
        self._last_text = float("-inf")
        self.connections = 0
        self._server = socket.create_server(("127.0.0.1", 0))
        self._client: socket.socket | None = None
        threading.Thread(target=self._serve, daemon=True).start()

    @property
    def address(self) -> str:
        return f"127.0.0.1:{self._server.getsockname()[1]}"

    def deliver(self, packet: mesh_pb2.MeshPacket) -> None:
        """Hand a packet from the mesh to the computer."""
        self._send(mesh_pb2.FromRadio(packet=packet))

    def disconnect(self) -> None:
        if self._client:
            with contextlib.suppress(OSError):
                self._client.shutdown(socket.SHUT_RDWR)

    def close(self) -> None:
        self.disconnect()
        self._server.close()

    def _serve(self) -> None:
        while True:
            try:
                client, _ = self._server.accept()
            except OSError:
                return
            if not self.accepting:
                client.close()
                continue
            self.connections += 1
            self._client = client
            with client, contextlib.suppress(OSError):
                self._talk(client)

    def _talk(self, client: socket.socket) -> None:
        buffer = b""
        while received := client.recv(4096):
            buffer += received
            while (start := buffer.find(b"\x94\xc3")) >= 0 and len(buffer) >= start + 4:
                end = start + 4 + int.from_bytes(buffer[start + 2 : start + 4], "big")
                if len(buffer) < end:
                    break
                self._handle(mesh_pb2.ToRadio.FromString(buffer[start + 4 : end]))
                buffer = buffer[end:]

    def _handle(self, message: mesh_pb2.ToRadio) -> None:
        if message.want_config_id:
            self._send_configuration(message.want_config_id)
            for packet in self.early:
                self.deliver(packet)
            self.early.clear()
        elif message.HasField("packet"):
            if message.packet.decoded.portnum == portnums_pb2.TEXT_MESSAGE_APP:
                now = time.monotonic()
                if now - self._last_text < TEXT_INTERVAL:
                    self.refused.put(message.packet)
                    return
                self._last_text = now
            self.sent.put(message.packet)
            status = mesh_pb2.QueueStatus(free=16, maxlen=16, mesh_packet_id=message.packet.id)
            self._send(mesh_pb2.FromRadio(queueStatus=status))

    def _send_configuration(self, config_id: int) -> None:
        self._send(mesh_pb2.FromRadio(my_info=mesh_pb2.MyNodeInfo(my_node_num=ME)))
        for number, name, key in ((ME, "Me", b""), (ANN, "Ann", ANN_KEY), (BOB, "Bob", b"")):
            user = mesh_pb2.User(
                id=f"!{number:08x}", long_name=name, short_name=name, public_key=key
            )
            self._send(mesh_pb2.FromRadio(node_info=mesh_pb2.NodeInfo(num=number, user=user)))
        configuration = mesh_pb2.FromRadio()
        configuration.config.lora.hop_limit = 3
        self._send(configuration)
        security = mesh_pb2.FromRadio()
        security.config.security.private_key = PRIVATE_KEY
        self._send(security)
        roles = channel_pb2.Channel.Role
        for index in range(8):
            role = {0: roles.PRIMARY, SECOND_CHANNEL: roles.SECONDARY}.get(index, roles.DISABLED)
            self._send(mesh_pb2.FromRadio(channel=channel_pb2.Channel(index=index, role=role)))
        self._send(mesh_pb2.FromRadio(config_complete_id=config_id))

    def _send(self, message: mesh_pb2.FromRadio) -> None:
        assert self._client
        data = message.SerializeToString()
        self._client.sendall(b"\x94\xc3" + len(data).to_bytes(2, "big") + data)


def mesh_packet(
    sender: int,
    payload: bytes,
    port: int,
    *,
    to: int = ME,
    channel: int = 0,
    encrypted: bool = False,
) -> mesh_pb2.MeshPacket:
    packet = mesh_pb2.MeshPacket(to=to, channel=channel, pki_encrypted=encrypted, id=1)
    setattr(packet, "from", sender)
    packet.decoded.portnum = port
    packet.decoded.payload = payload
    return packet
