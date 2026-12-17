"""Meshtastic transport layer for text messages and binary latent data."""

import collections
import logging
from typing import Callable, Optional

import numpy as np
from pubsub import pub

import meshtastic.serial_interface
import meshtastic.tcp_interface
from meshtastic import portnums_pb2

from lora_voice.protocol import LatentReceiver, LatentSender

logger = logging.getLogger(__name__)

MAX_LATENT_CACHE = 10


class LoRaTransport:
    """Meshtastic transport for text and binary (latent) messages."""

    def __init__(
        self,
        connection_type: str = "serial",
        tcp_host: Optional[str] = None,
        on_text_received: Optional[Callable[[str, int], None]] = None,
        on_latents_received: Optional[Callable[[np.ndarray, dict, int], None]] = None,
    ):
        self.connection_type = connection_type
        self.tcp_host = tcp_host
        self.on_text_received = on_text_received
        self.on_latents_received = on_latents_received
        self._interface = None
        self._latent_cache: collections.OrderedDict[int, tuple[np.ndarray, dict]] = (
            collections.OrderedDict()
        )
        self._latent_receiver = LatentReceiver(on_complete=self._on_latent_complete)
        self._current_sender_id: Optional[int] = None

    def connect(self) -> None:
        if self.connection_type == "tcp":
            self._interface = meshtastic.tcp_interface.TcpInterface(self.tcp_host)
        else:
            self._interface = meshtastic.serial_interface.SerialInterface()

        pub.subscribe(self._on_receive, "meshtastic.receive")

    def disconnect(self) -> None:
        if self._interface is not None:
            self._interface.close()
            self._interface = None

    def send_text(self, text: str) -> None:
        self._interface.sendText(text, wantAck=True)

    def send_latents(
        self,
        tokens: np.ndarray,
        metadata: Optional[dict] = None,
        inter_packet_delay: float = 0.5,
    ) -> None:
        metadata = metadata or {}
        sender = LatentSender(
            tokens=tokens,
            send_func=self._send_data,
            num_codebooks=metadata.get("num_codebooks", tokens.shape[0]),
            vocab_size=metadata.get("vocab_size", 160),
            frame_rate_hz=metadata.get("frame_rate_hz", 21),
        )
        sender.prepare_packets()
        sender.send_all(inter_packet_delay=inter_packet_delay)

    def get_cached_latents(self, node_id: int) -> Optional[tuple[np.ndarray, dict]]:
        return self._latent_cache.get(node_id)

    def _send_data(self, data: bytes) -> None:
        self._interface.sendData(
            data,
            portNum=portnums_pb2.PortNum.PRIVATE_APP,
            wantAck=True,
        )

    def _on_receive(self, packet, interface) -> None:
        decoded = packet.get("decoded")
        if not decoded:
            return

        from_id = packet.get("from", 0)
        portnum = decoded.get("portnum")

        if portnum == "TEXT_MESSAGE_APP":
            text = decoded.get("text", "")
            if text and self.on_text_received:
                self.on_text_received(text, from_id)

        elif portnum == "PRIVATE_APP":
            payload = decoded.get("payload", b"")
            if not payload:
                return

            self._current_sender_id = from_id
            response = self._latent_receiver.handle_packet(payload)
            self._current_sender_id = None

            if response:
                self._send_data(response)

    def _on_latent_complete(self, tokens: np.ndarray, metadata: dict) -> None:
        sender_id = self._current_sender_id or 0

        # LRU eviction
        if len(self._latent_cache) >= MAX_LATENT_CACHE:
            self._latent_cache.popitem(last=False)

        self._latent_cache[sender_id] = (tokens, metadata)
        logger.info(
            "Cached latents from node %d: %d codebooks x %d frames",
            sender_id,
            tokens.shape[0],
            tokens.shape[1],
        )

        if self.on_latents_received:
            self.on_latents_received(tokens, metadata, sender_id)
