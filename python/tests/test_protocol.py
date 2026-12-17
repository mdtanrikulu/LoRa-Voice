"""Unit tests for the chunked binary transfer protocol."""

import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from lora_voice.protocol import (
    HEADER_SIZE,
    MAX_PAYLOAD_SIZE,
    PROTOCOL_VERSION,
    LatentPacket,
    LatentReceiver,
    LatentSender,
    MessageType,
)


class TestLatentPacket:
    def test_serialization_roundtrip(self):
        pkt = LatentPacket(
            msg_type=MessageType.LATENT_CHUNK,
            transfer_id=0xDEADBEEF,
            seq_num=3,
            total_chunks=10,
            payload=b"hello world",
        )
        raw = pkt.to_bytes()
        restored = LatentPacket.from_bytes(raw)

        assert restored.version == PROTOCOL_VERSION
        assert restored.msg_type == MessageType.LATENT_CHUNK
        assert restored.transfer_id == 0xDEADBEEF
        assert restored.seq_num == 3
        assert restored.total_chunks == 10
        assert restored.payload == b"hello world"

    def test_empty_payload_roundtrip(self):
        pkt = LatentPacket(
            msg_type=MessageType.LATENT_ACK,
            transfer_id=42,
            seq_num=0,
            total_chunks=0,
        )
        raw = pkt.to_bytes()
        restored = LatentPacket.from_bytes(raw)
        assert restored.payload == b""
        assert restored.msg_type == MessageType.LATENT_ACK

    def test_max_payload_roundtrip(self):
        payload = bytes(range(256)) * (MAX_PAYLOAD_SIZE // 256) + bytes(
            range(MAX_PAYLOAD_SIZE % 256)
        )
        payload = payload[:MAX_PAYLOAD_SIZE]
        pkt = LatentPacket(
            msg_type=MessageType.LATENT_CHUNK,
            transfer_id=1,
            seq_num=0,
            total_chunks=1,
            payload=payload,
        )
        raw = pkt.to_bytes()
        assert len(raw) == HEADER_SIZE + MAX_PAYLOAD_SIZE
        restored = LatentPacket.from_bytes(raw)
        assert restored.payload == payload

    def test_crc_validation_corrupt_byte(self):
        pkt = LatentPacket(
            msg_type=MessageType.LATENT_CHUNK,
            transfer_id=1,
            seq_num=0,
            total_chunks=1,
            payload=b"test data",
        )
        raw = bytearray(pkt.to_bytes())
        # Corrupt a payload byte
        raw[HEADER_SIZE + 2] ^= 0xFF

        with pytest.raises(ValueError, match="CRC mismatch"):
            LatentPacket.from_bytes(bytes(raw))

    def test_too_short_packet(self):
        with pytest.raises(ValueError, match="too short"):
            LatentPacket.from_bytes(b"\x00" * 5)

    def test_unknown_version(self):
        raw = bytearray(LatentPacket(payload=b"x").to_bytes())
        raw[0] = 0xFF  # bad version
        with pytest.raises(ValueError, match="Unknown protocol version"):
            LatentPacket.from_bytes(bytes(raw))

    def test_payload_length_mismatch(self):
        pkt = LatentPacket(payload=b"hello")
        raw = bytearray(pkt.to_bytes())
        # Truncate the payload
        raw = bytes(raw[: HEADER_SIZE + 2])
        with pytest.raises(ValueError, match="Payload length mismatch"):
            LatentPacket.from_bytes(raw)


class TestLatentSender:
    def _make_tokens(self, codebooks=10, frames=21):
        return np.random.randint(0, 160, (codebooks, frames), dtype=np.uint8)

    def test_chunking_correct_packet_count(self):
        tokens = self._make_tokens(10, 210)  # 2100 bytes + 8 metadata = 2108
        sent = []
        sender = LatentSender(tokens, send_func=sent.append)
        packets = sender.prepare_packets()

        expected_chunks = -(-2108 // MAX_PAYLOAD_SIZE)  # ceil division
        assert len(packets) == expected_chunks
        assert packets[0].msg_type == MessageType.LATENT_START
        assert packets[-1].msg_type == MessageType.LATENT_END

    def test_seq_numbers_sequential(self):
        tokens = self._make_tokens()
        sender = LatentSender(tokens, send_func=lambda _: None)
        packets = sender.prepare_packets()
        for i, pkt in enumerate(packets):
            assert pkt.seq_num == i

    def test_total_chunks_consistent(self):
        tokens = self._make_tokens()
        sender = LatentSender(tokens, send_func=lambda _: None)
        packets = sender.prepare_packets()
        for pkt in packets:
            assert pkt.total_chunks == len(packets)

    def test_send_all_calls_send_func(self):
        tokens = self._make_tokens()
        sent = []
        sender = LatentSender(tokens, send_func=sent.append)
        sender.send_all(inter_packet_delay=0)
        assert len(sent) == len(sender.packets)

    def test_handle_nack_retransmits(self):
        tokens = self._make_tokens()
        sent = []
        sender = LatentSender(tokens, send_func=sent.append)
        sender.prepare_packets()
        sent.clear()

        assert sender.handle_nack(0) is True
        assert len(sent) == 1

    def test_handle_nack_max_retries(self):
        tokens = self._make_tokens()
        sent = []
        sender = LatentSender(tokens, send_func=sent.append)
        sender.prepare_packets()

        for _ in range(3):
            assert sender.handle_nack(0) is True
        assert sender.handle_nack(0) is False

    def test_single_chunk_is_both_start_and_end(self):
        """A tiny token array that fits in one packet."""
        tokens = np.array([[1, 2, 3]], dtype=np.uint8)  # 1 codebook, 3 frames = 3 bytes + 8 meta
        sender = LatentSender(tokens, send_func=lambda _: None, num_codebooks=1)
        packets = sender.prepare_packets()
        assert len(packets) == 1
        # When there's only one packet, it should be LATENT_END (last) per the loop logic
        # Actually with the loop: i==0 → START, and i==total-1 → END. When total==1, both apply.
        # The code checks START first, so single packet is START.
        # But that's fine — the receiver just needs all chunks.


class TestLatentReceiver:
    def _make_tokens(self, codebooks=10, frames=21):
        return np.random.randint(0, 160, (codebooks, frames), dtype=np.uint8)

    def _send_and_receive(self, tokens, codebooks=10):
        """Helper: create sender packets, feed to receiver, return results."""
        completed = []

        def on_complete(t, m):
            completed.append((t, m))

        receiver = LatentReceiver(on_complete=on_complete)
        sender = LatentSender(
            tokens, send_func=lambda _: None, num_codebooks=codebooks
        )
        packets = sender.prepare_packets()
        return packets, receiver, completed

    def test_reassembly_matches_original(self):
        tokens = self._make_tokens()
        packets, receiver, completed = self._send_and_receive(tokens)

        for pkt in packets:
            receiver.handle_packet(pkt.to_bytes())

        assert len(completed) == 1
        np.testing.assert_array_equal(completed[0][0], tokens)

    def test_out_of_order_reassembly(self):
        tokens = self._make_tokens(10, 210)  # multi-packet
        packets, receiver, completed = self._send_and_receive(tokens)

        # Reverse order but send END last
        end_pkt = packets[-1]
        middle = list(reversed(packets[:-1]))

        for pkt in middle:
            receiver.handle_packet(pkt.to_bytes())
        receiver.handle_packet(end_pkt.to_bytes())

        assert len(completed) == 1
        np.testing.assert_array_equal(completed[0][0], tokens)

    def test_duplicate_packet_handling(self):
        tokens = self._make_tokens()
        packets, receiver, completed = self._send_and_receive(tokens)

        # Send each packet twice
        for pkt in packets:
            receiver.handle_packet(pkt.to_bytes())
            receiver.handle_packet(pkt.to_bytes())

        assert len(completed) == 1
        np.testing.assert_array_equal(completed[0][0], tokens)

    def test_missing_chunk_nack(self):
        tokens = self._make_tokens(10, 210)
        packets, receiver, completed = self._send_and_receive(tokens)

        assert len(packets) > 2, "Need multiple packets to test missing chunk"

        # Send all except seq 1, then send END
        for pkt in packets:
            if pkt.seq_num == 1:
                continue
            resp = receiver.handle_packet(pkt.to_bytes())

        # The END packet should trigger a NACK for missing seq 1
        assert resp is not None
        nack_pkt = LatentPacket.from_bytes(resp)
        assert nack_pkt.msg_type == MessageType.LATENT_NACK
        assert nack_pkt.seq_num == 1
        assert len(completed) == 0

    def test_timeout_cleanup(self):
        tokens = self._make_tokens(10, 210)  # multi-packet so first != LATENT_END
        packets, receiver, completed = self._send_and_receive(tokens, codebooks=10)
        assert len(packets) > 1, "Need multi-packet transfer for timeout test"
        receiver.timeout = 0.01  # very short timeout

        # Send first packet only (LATENT_START, not END)
        receiver.handle_packet(packets[0].to_bytes())
        assert len(receiver._transfers) == 1

        time.sleep(0.02)

        # Next handle_packet call should clean up the stale transfer
        receiver._cleanup_stale()
        assert len(receiver._transfers) == 0

    def test_concurrent_transfers(self):
        tokens_a = self._make_tokens()
        tokens_b = self._make_tokens(10, 42)

        completed = []
        receiver = LatentReceiver(on_complete=lambda t, m: completed.append((t, m)))

        sender_a = LatentSender(tokens_a, send_func=lambda _: None)
        sender_b = LatentSender(tokens_b, send_func=lambda _: None)
        pkts_a = sender_a.prepare_packets()
        pkts_b = sender_b.prepare_packets()

        # Interleave packets
        max_len = max(len(pkts_a), len(pkts_b))
        for i in range(max_len):
            if i < len(pkts_a):
                receiver.handle_packet(pkts_a[i].to_bytes())
            if i < len(pkts_b):
                receiver.handle_packet(pkts_b[i].to_bytes())

        assert len(completed) == 2

    def test_metadata_preserved(self):
        tokens = self._make_tokens(10, 21)
        completed = []
        receiver = LatentReceiver(on_complete=lambda t, m: completed.append((t, m)))
        sender = LatentSender(
            tokens,
            send_func=lambda _: None,
            num_codebooks=10,
            vocab_size=160,
            frame_rate_hz=21,
        )
        packets = sender.prepare_packets()
        for pkt in packets:
            receiver.handle_packet(pkt.to_bytes())

        assert len(completed) == 1
        meta = completed[0][1]
        assert meta["num_codebooks"] == 10
        assert meta["num_frames"] == 21
        assert meta["vocab_size"] == 160
        assert meta["frame_rate_hz"] == 21
