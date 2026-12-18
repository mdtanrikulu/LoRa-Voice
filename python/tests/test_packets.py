from __future__ import annotations

import math
import struct
from typing import Any

import pytest
from conftest import load_core
from hypothesis import given
from hypothesis import strategies as st

from lora_voice.protocol import (
    MAX_CONTROL_BYTES,
    MODEL_DIMENSIONS,
    ProfileRequest,
    ProfileStatus,
    Status,
    UnencodableEmbeddingError,
    VoiceProfile,
    parse_packet,
)

VECTORS = load_core("test-vectors.json")

float32 = st.floats(width=32, allow_nan=False, allow_infinity=False)


def named(section: str) -> Any:
    return pytest.mark.parametrize("vector", VECTORS[section], ids=lambda vector: vector["name"])


def floats(text: str) -> tuple[float, ...]:
    data = bytes.fromhex(text)
    return struct.unpack(f"<{len(data) // 4}f", data)


@named("profiles")
def test_profile_vectors(vector: dict[str, Any]) -> None:
    packet = bytes.fromhex(vector["packet_hex"])
    profile = VoiceProfile.from_embedding(floats(vector["embedding_f32le_hex"]), vector["model_id"])
    assert struct.pack("<f", profile.scale).hex() == vector["scale_f32le_hex"]
    assert list(profile.values) == vector["quantised"]
    assert profile.profile_id == vector["profile_id"]
    assert profile.encode() == packet
    assert parse_packet(packet) == profile
    assert profile.embedding() == floats(vector["decoded_f32le_hex"])


@named("unencodable_embeddings")
def test_unencodable_embeddings(vector: dict[str, Any]) -> None:
    with pytest.raises(UnencodableEmbeddingError):
        VoiceProfile.from_embedding(floats(vector["embedding_f32le_hex"]))


@named("foreign_profiles")
def test_profiles_of_unknown_models(vector: dict[str, Any]) -> None:
    packet = bytes.fromhex(vector["packet_hex"])
    profile = parse_packet(packet)
    assert isinstance(profile, VoiceProfile)
    assert profile.model_id == vector["model_id"]
    assert profile.profile_id == vector["profile_id"]
    assert profile.embedding() == floats(vector["decoded_f32le_hex"])
    assert profile.encode() == packet


@named("requests")
def test_request_vectors(vector: dict[str, Any]) -> None:
    request = ProfileRequest(vector["model_id"], vector["known_profile_id"])
    packet = bytes.fromhex(vector["packet_hex"])
    assert request.encode() == packet
    assert parse_packet(packet) == request


@named("statuses")
def test_status_vectors(vector: dict[str, Any]) -> None:
    status = ProfileStatus(Status(vector["status"]))
    packet = bytes.fromhex(vector["packet_hex"])
    assert status.encode() == packet
    assert parse_packet(packet) == status


@named("lenient")
def test_reserved_bytes_are_ignored(vector: dict[str, Any]) -> None:
    expected = (
        ProfileRequest(vector["model_id"], vector["known_profile_id"])
        if vector["type"] == "PROFILE_REQUEST"
        else ProfileStatus(Status(vector["status"]))
    )
    assert parse_packet(bytes.fromhex(vector["packet_hex"])) == expected


@named("invalid_packets")
def test_invalid_packets(vector: dict[str, Any]) -> None:
    assert parse_packet(bytes.fromhex(vector["packet_hex"])) is None


def test_every_vector_section_is_covered() -> None:
    assert set(VECTORS) == {
        "$schema", "protocol_version", "profiles", "foreign_profiles",
        "unencodable_embeddings", "requests", "statuses", "lenient", "invalid_packets", "splits",
    }  # fmt: skip


@given(st.binary(max_size=MAX_CONTROL_BYTES + 5))
def test_arbitrary_bytes_never_raise(payload: bytes) -> None:
    parse_packet(payload)


@given(st.sampled_from([1, 2, 3]), st.binary(max_size=MAX_CONTROL_BYTES))
def test_whatever_parses_survives_a_round_trip(packet_type: int, body: bytes) -> None:
    packet = parse_packet(b"LV\x02" + bytes([packet_type]) + body)
    if packet is not None:
        assert parse_packet(packet.encode()) == packet


@given(st.data())
def test_any_damaged_bit_is_noticed(data: st.DataObject) -> None:
    packet = bytearray(bytes.fromhex(VECTORS["profiles"][0]["packet_hex"]))
    bit = data.draw(st.integers(0, len(packet) * 8 - 1))
    packet[bit // 8] ^= 1 << bit % 8
    assert parse_packet(bytes(packet)) is None


@given(st.lists(float32, min_size=192, max_size=192))
def test_quantisation_error_is_at_most_half_a_step(embedding: list[float]) -> None:
    peak = max(map(abs, embedding))
    if not 1e-30 < peak < 874:  # Below this binary32 is less precise, above it is not allowed.
        return
    profile = VoiceProfile.from_embedding(embedding)
    for original, decoded in zip(embedding, profile.embedding(), strict=True):
        nearest = max(-8 * profile.scale, min(8 * profile.scale, original))
        assert abs(nearest - decoded) <= profile.scale * 0.5001
    again = parse_packet(profile.encode())
    assert again == profile


def test_models_have_registered_dimensions() -> None:
    models = load_core("models.json")["models"]
    assert dict(MODEL_DIMENSIONS) == {model["id"]: model["dimension"] for model in models}


def test_profiles_of_unknown_models_parse_with_any_dimension() -> None:
    for count in (1, 2, 3, 254, 255):
        profile = VoiceProfile.from_embedding([1.0] * count, model_id=0x8000)
        assert parse_packet(profile.encode()) == profile


@pytest.mark.parametrize("count", [0, 256])
def test_dimensions_that_do_not_fit_are_rejected(count: int) -> None:
    with pytest.raises(UnencodableEmbeddingError):
        VoiceProfile.from_embedding([1.0] * count, model_id=0x8000)


def test_wrong_dimension_is_rejected() -> None:
    with pytest.raises(UnencodableEmbeddingError, match="191 values"):
        VoiceProfile.from_embedding([1.0] * 191)


@pytest.mark.parametrize("value", [1e39, math.inf, math.nan])
def test_values_beyond_binary32_are_rejected(value: float) -> None:
    with pytest.raises(UnencodableEmbeddingError):
        VoiceProfile.from_embedding([value] + [1.0] * 191)


def test_biometric_values_stay_out_of_logs() -> None:
    assert repr(VoiceProfile(1, 0.5, (42,) * 192)) == "VoiceProfile(model_id=1)"
