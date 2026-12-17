"""Validate Python protocol implementation against canonical test vectors.

Every platform implementation must pass these same vectors.
Source of truth: core/test-vectors.json
"""

import json
from binascii import crc_hqx
from pathlib import Path

import numpy as np
import pytest

from lora_voice.protocol import (
    HEADER_SIZE,
    MAX_PAYLOAD_SIZE,
    LatentPacket,
    LatentSender,
    LatentReceiver,
    MessageType,
    _encode_start_metadata,
    _decode_start_metadata,
)

VECTORS_PATH = Path(__file__).resolve().parent.parent.parent / "core" / "test-vectors.json"


@pytest.fixture(scope="module")
def vectors():
    with open(VECTORS_PATH) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def vector_map(vectors):
    return {v["name"]: v for v in vectors["vectors"]}


class TestPacketSerialization:
    def test_empty_ack(self, vector_map):
        v = vector_map["empty_ack"]
        inp = v["input"]
        pkt = LatentPacket(
            version=inp["version"],
            msg_type=MessageType(inp["msg_type"]),
            transfer_id=inp["transfer_id"],
            seq_num=inp["seq_num"],
            total_chunks=inp["total_chunks"],
            payload=bytes.fromhex(inp["payload_hex"]),
        )
        raw = pkt.to_bytes()
        assert raw.hex() == v["expected_bytes_hex"]
        assert len(raw) == v["expected_length"]

        restored = LatentPacket.from_bytes(raw)
        assert restored.transfer_id == inp["transfer_id"]
        assert restored.msg_type == MessageType(inp["msg_type"])

    def test_chunk_hello(self, vector_map):
        v = vector_map["chunk_hello"]
        inp = v["input"]
        payload = bytes.fromhex(inp["payload_hex"])
        pkt = LatentPacket(
            version=inp["version"],
            msg_type=MessageType(inp["msg_type"]),
            transfer_id=inp["transfer_id"],
            seq_num=inp["seq_num"],
            total_chunks=inp["total_chunks"],
            payload=payload,
        )
        raw = pkt.to_bytes()
        assert raw.hex() == v["expected_bytes_hex"]
        assert len(raw) == v["expected_length"]
        assert crc_hqx(payload, 0) == v["expected_crc16"]

    def test_nack_seq5(self, vector_map):
        v = vector_map["nack_seq5"]
        inp = v["input"]
        pkt = LatentPacket(
            version=inp["version"],
            msg_type=MessageType(inp["msg_type"]),
            transfer_id=inp["transfer_id"],
            seq_num=inp["seq_num"],
            total_chunks=inp["total_chunks"],
            payload=bytes.fromhex(inp["payload_hex"]),
        )
        raw = pkt.to_bytes()
        assert raw.hex() == v["expected_bytes_hex"]
        assert len(raw) == v["expected_length"]

    def test_max_payload(self, vector_map):
        v = vector_map["max_payload"]
        inp = v["input"]
        payload = bytes.fromhex(inp["payload_hex"])
        assert len(payload) == MAX_PAYLOAD_SIZE

        pkt = LatentPacket(
            version=inp["version"],
            msg_type=MessageType(inp["msg_type"]),
            transfer_id=inp["transfer_id"],
            seq_num=inp["seq_num"],
            total_chunks=inp["total_chunks"],
            payload=payload,
        )
        raw = pkt.to_bytes()
        assert raw.hex() == v["expected_bytes_hex"]
        assert len(raw) == v["expected_length"]
        assert crc_hqx(payload, 0) == v["expected_crc16"]


class TestMetadata:
    def test_start_metadata_encode(self, vector_map):
        v = vector_map["start_metadata"]
        inp = v["input"]
        encoded = _encode_start_metadata(
            inp["num_codebooks"], inp["num_frames"],
            inp["vocab_size"], inp["frame_rate_hz"],
        )
        assert encoded.hex() == v["expected_bytes_hex"]

    def test_start_metadata_decode(self, vector_map):
        v = vector_map["start_metadata"]
        raw = bytes.fromhex(v["expected_bytes_hex"])
        decoded = _decode_start_metadata(raw)
        assert decoded == v["decoded"]


class TestCRC:
    def test_crc_valid(self, vector_map):
        v = vector_map["crc_valid"]
        payload = bytes.fromhex(v["input"]["payload_hex"])
        assert crc_hqx(payload, 0) == v["expected_crc16"]

    def test_crc_corrupted_differs(self, vector_map):
        valid = vector_map["crc_valid"]
        corrupted = vector_map["crc_corrupted"]

        payload = bytes.fromhex(corrupted["input"]["payload_hex"])
        assert crc_hqx(payload, 0) == corrupted["expected_crc16"]
        assert corrupted["expected_crc16"] != valid["expected_crc16"]


class TestFullTransfer:
    def test_chunked_transfer_10x21(self, vector_map):
        v = vector_map["full_transfer_10x21"]
        inp = v["input"]

        tokens_flat = bytes.fromhex(inp["tokens_flat_hex"])
        tokens = np.frombuffer(tokens_flat, dtype=np.uint8).reshape(inp["shape"])

        sender = LatentSender(
            tokens, send_func=lambda _: None,
            num_codebooks=inp["num_codebooks"],
            vocab_size=inp["vocab_size"],
            frame_rate_hz=inp["frame_rate_hz"],
        )
        sender.transfer_id = inp["transfer_id"]
        packets = sender.prepare_packets()

        assert len(packets) == v["expected_packet_count"]

        for i, expected in enumerate(v["packets"]):
            pkt = packets[i]
            assert pkt.seq_num == expected["seq_num"]
            assert int(pkt.msg_type) == expected["msg_type"]
            assert len(pkt.payload) == expected["payload_length"]
            assert pkt.to_bytes().hex() == expected["bytes_hex"]

    def test_reassembly_from_vectors(self, vector_map):
        v = vector_map["full_transfer_10x21"]
        inp = v["input"]

        completed = []
        receiver = LatentReceiver(on_complete=lambda t, m: completed.append((t, m)))

        for pkt_data in v["packets"]:
            raw = bytes.fromhex(pkt_data["bytes_hex"])
            receiver.handle_packet(raw)

        assert len(completed) == 1
        tokens, meta = completed[0]

        expected_tokens = np.frombuffer(
            bytes.fromhex(inp["tokens_flat_hex"]), dtype=np.uint8
        ).reshape(inp["shape"])
        np.testing.assert_array_equal(tokens, expected_tokens)

        assert meta["num_codebooks"] == inp["num_codebooks"]
        assert meta["num_frames"] == inp["shape"][1]
        assert meta["vocab_size"] == inp["vocab_size"]
        assert meta["frame_rate_hz"] == inp["frame_rate_hz"]
