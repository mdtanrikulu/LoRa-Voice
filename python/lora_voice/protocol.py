"""Chunked binary transfer protocol for voice latents over LoRa.

Packet format (13-byte header + up to 220 bytes payload):
  Byte 0:       Protocol version (uint8) - 0x01
  Byte 1:       Message type (uint8)
  Bytes 2-5:    Transfer ID (uint32)
  Byte 6:       Sequence number (uint8)
  Byte 7:       Total chunks (uint8)
  Bytes 8-9:    Payload length (uint16)
  Bytes 10-11:  CRC-16 of payload
  Byte 12:      Reserved (0x00)
  Bytes 13-232: Payload (up to 220 bytes)

Max Meshtastic payload = 233 bytes. Header = 13 bytes. Usable = 220 bytes/packet.
"""

import random
import struct
import time
from binascii import crc_hqx
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable, Optional

import numpy as np

PROTOCOL_VERSION = 0x01
HEADER_SIZE = 13
MAX_MESHTASTIC_PAYLOAD = 233
MAX_PAYLOAD_SIZE = MAX_MESHTASTIC_PAYLOAD - HEADER_SIZE  # 220 bytes
MAX_RETRIES = 3


class MessageType(IntEnum):
    LATENT_START = 0x01
    LATENT_CHUNK = 0x02
    LATENT_END = 0x03
    LATENT_ACK = 0x04
    LATENT_NACK = 0x05
    TEXT_MESSAGE = 0x10


# LATENT_START payload metadata: num_codebooks(u16), num_frames(u16),
# vocab_size(u16), frame_rate_hz(u16) = 8 bytes
START_METADATA_SIZE = 8


@dataclass
class LatentPacket:
    """A single packet in the chunked latent transfer protocol."""

    version: int = PROTOCOL_VERSION
    msg_type: MessageType = MessageType.LATENT_CHUNK
    transfer_id: int = 0
    seq_num: int = 0
    total_chunks: int = 0
    payload: bytes = b""

    def to_bytes(self) -> bytes:
        crc = crc_hqx(self.payload, 0) if self.payload else 0
        header = struct.pack(
            "<BBIBBHHB",
            self.version,
            self.msg_type,
            self.transfer_id,
            self.seq_num,
            self.total_chunks,
            len(self.payload),
            crc,
            0x00,  # reserved
        )
        return header + self.payload

    @classmethod
    def from_bytes(cls, data: bytes) -> "LatentPacket":
        if len(data) < HEADER_SIZE:
            raise ValueError(f"Packet too short: {len(data)} < {HEADER_SIZE}")

        version, msg_type, transfer_id, seq_num, total_chunks, payload_len, crc, _ = (
            struct.unpack("<BBIBBHHB", data[:HEADER_SIZE])
        )

        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unknown protocol version: {version}")

        payload = data[HEADER_SIZE : HEADER_SIZE + payload_len]
        if len(payload) != payload_len:
            raise ValueError(
                f"Payload length mismatch: expected {payload_len}, got {len(payload)}"
            )

        actual_crc = crc_hqx(payload, 0) if payload else 0
        if actual_crc != crc:
            raise ValueError(
                f"CRC mismatch: expected 0x{crc:04x}, got 0x{actual_crc:04x}"
            )

        return cls(
            version=version,
            msg_type=MessageType(msg_type),
            transfer_id=transfer_id,
            seq_num=seq_num,
            total_chunks=total_chunks,
            payload=payload,
        )


def _encode_start_metadata(
    num_codebooks: int, num_frames: int, vocab_size: int, frame_rate_hz: int
) -> bytes:
    return struct.pack("<HHHH", num_codebooks, num_frames, vocab_size, frame_rate_hz)


def _decode_start_metadata(data: bytes) -> dict:
    num_codebooks, num_frames, vocab_size, frame_rate_hz = struct.unpack(
        "<HHHH", data[:START_METADATA_SIZE]
    )
    return {
        "num_codebooks": num_codebooks,
        "num_frames": num_frames,
        "vocab_size": vocab_size,
        "frame_rate_hz": frame_rate_hz,
    }


class LatentSender:
    """Chunks a token array into packets and sends them sequentially."""

    def __init__(
        self,
        tokens: np.ndarray,
        send_func: Callable[[bytes], None],
        num_codebooks: int = 10,
        vocab_size: int = 160,
        frame_rate_hz: int = 21,
    ):
        self.tokens = tokens
        self.send_func = send_func
        self.num_codebooks = num_codebooks
        self.vocab_size = vocab_size
        self.frame_rate_hz = frame_rate_hz
        self.transfer_id = random.getrandbits(32)
        self.packets: list[LatentPacket] = []
        self._retry_counts: dict[int, int] = {}

    def prepare_packets(self) -> list[LatentPacket]:
        flat = self.tokens.flatten().astype(np.uint8).tobytes()
        num_frames = self.tokens.shape[1] if self.tokens.ndim > 1 else len(self.tokens)

        metadata = _encode_start_metadata(
            self.num_codebooks, num_frames, self.vocab_size, self.frame_rate_hz
        )

        # First chunk payload = metadata + data bytes
        all_data = metadata + flat
        chunks = []
        offset = 0
        while offset < len(all_data):
            chunks.append(all_data[offset : offset + MAX_PAYLOAD_SIZE])
            offset += MAX_PAYLOAD_SIZE

        total = len(chunks)
        self.packets = []
        for i, chunk in enumerate(chunks):
            if i == total - 1:
                msg_type = MessageType.LATENT_END
            elif i == 0:
                msg_type = MessageType.LATENT_START
            else:
                msg_type = MessageType.LATENT_CHUNK

            self.packets.append(
                LatentPacket(
                    msg_type=msg_type,
                    transfer_id=self.transfer_id,
                    seq_num=i,
                    total_chunks=total,
                    payload=chunk,
                )
            )

        return self.packets

    def send_all(self, inter_packet_delay: float = 0.5) -> None:
        if not self.packets:
            self.prepare_packets()

        for pkt in self.packets:
            self.send_func(pkt.to_bytes())
            time.sleep(inter_packet_delay)

    def handle_nack(self, seq_num: int) -> bool:
        """Retransmit a specific packet. Returns False if max retries exceeded."""
        count = self._retry_counts.get(seq_num, 0)
        if count >= MAX_RETRIES:
            return False
        self._retry_counts[seq_num] = count + 1

        for pkt in self.packets:
            if pkt.seq_num == seq_num:
                self.send_func(pkt.to_bytes())
                return True
        return False


@dataclass
class _LatentReassembly:
    """Tracks an in-progress latent transfer reassembly."""

    transfer_id: int
    total_chunks: int = 0
    chunks: dict[int, bytes] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


class LatentReceiver:
    """Receives chunked latent packets and reassembles token arrays."""

    def __init__(
        self,
        on_complete: Callable[[np.ndarray, dict], None],
        timeout: float = 60.0,
    ):
        self.on_complete = on_complete
        self.timeout = timeout
        self._transfers: dict[int, _LatentReassembly] = {}
        self._completed: set[int] = set()  # track completed transfer IDs

    def handle_packet(self, data: bytes) -> Optional[bytes]:
        """Process a received packet. Returns ACK/NACK bytes or None."""
        self._cleanup_stale()

        try:
            pkt = LatentPacket.from_bytes(data)
        except ValueError:
            return None  # Can't even parse — nothing to NACK

        tid = pkt.transfer_id

        # Handle ACK/NACK packets (sender-side, not receiver)
        if pkt.msg_type in (MessageType.LATENT_ACK, MessageType.LATENT_NACK):
            return None

        # Ignore packets from already-completed transfers
        if tid in self._completed:
            return self._make_ack(tid, pkt.seq_num)

        # Get or create reassembly
        if tid not in self._transfers:
            self._transfers[tid] = _LatentReassembly(
                transfer_id=tid, total_chunks=pkt.total_chunks
            )

        reassembly = self._transfers[tid]
        reassembly.total_chunks = pkt.total_chunks

        # Duplicate — silently ignore
        if pkt.seq_num in reassembly.chunks:
            return self._make_ack(tid, pkt.seq_num)

        reassembly.chunks[pkt.seq_num] = pkt.payload

        # On LATENT_END, check for missing chunks
        if pkt.msg_type == MessageType.LATENT_END:
            missing = [
                i for i in range(reassembly.total_chunks) if i not in reassembly.chunks
            ]
            if missing:
                # NACK for each missing chunk
                nacks = []
                for seq in missing:
                    nacks.append(self._make_nack(tid, seq))
                return nacks[0]  # Send first NACK; others follow on retry

            # All chunks received — reassemble
            self._reassemble(reassembly)
            return self._make_ack(tid, pkt.seq_num)

        return self._make_ack(tid, pkt.seq_num)

    def _reassemble(self, reassembly: _LatentReassembly) -> None:
        ordered = b"".join(
            reassembly.chunks[i] for i in range(reassembly.total_chunks)
        )

        metadata = _decode_start_metadata(ordered[:START_METADATA_SIZE])
        token_data = ordered[START_METADATA_SIZE:]

        num_codebooks = metadata["num_codebooks"]
        num_frames = metadata["num_frames"]

        tokens = np.frombuffer(token_data, dtype=np.uint8)
        expected_size = num_codebooks * num_frames
        tokens = tokens[:expected_size].reshape(num_codebooks, num_frames)

        del self._transfers[reassembly.transfer_id]
        self._completed.add(reassembly.transfer_id)
        self.on_complete(tokens, metadata)

    def _make_ack(self, transfer_id: int, seq_num: int) -> bytes:
        return LatentPacket(
            msg_type=MessageType.LATENT_ACK,
            transfer_id=transfer_id,
            seq_num=seq_num,
            total_chunks=0,
        ).to_bytes()

    def _make_nack(self, transfer_id: int, seq_num: int) -> bytes:
        return LatentPacket(
            msg_type=MessageType.LATENT_NACK,
            transfer_id=transfer_id,
            seq_num=seq_num,
            total_chunks=0,
        ).to_bytes()

    def _cleanup_stale(self) -> None:
        now = time.time()
        stale = [
            tid
            for tid, r in self._transfers.items()
            if now - r.created_at > self.timeout
        ]
        for tid in stale:
            del self._transfers[tid]
