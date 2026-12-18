"""Control packets: protocol.md, section 3."""

from __future__ import annotations

import math
import struct
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from functools import cached_property
from types import MappingProxyType
from typing import Final, TypeAlias

PROTOCOL_VERSION: Final = 2
MAX_CONTROL_BYTES: Final = 219
"""The longest control packet that fits into an encrypted direct message."""

ZONOS3_MINI: Final = 0x0001
MODEL_DIMENSIONS: Final[Mapping[int, int]] = MappingProxyType({ZONOS3_MINI: 192})
"""Embedding length of every registered voice model (section 5)."""

MAX_SCALE: Final = 100.0
"""Widest step between two values. Real embeddings stay near 0.1."""

_MAGIC: Final = b"LV"
_COMMON: Final = struct.Struct("<2sBB")
_PROFILE: Final = struct.Struct("<HBBf")
_PROFILE_ID: Final = struct.Struct("<I")
_REQUEST: Final = struct.Struct("<HHI")
_STATUS: Final = struct.Struct("<B3x")
_FLOAT32: Final = struct.Struct("<f")

_FOUR_BIT_LINEAR: Final = 0x02
_STEPS_TO_PEAK: Final = 8.75
_VALUES_OFFSET: Final = _COMMON.size + _PROFILE.size
_PROFILE_OVERHEAD: Final = _VALUES_OFFSET + _PROFILE_ID.size
_MAX_DIMENSION: Final = 0xFF


class _Type(IntEnum):
    VOICE_PROFILE = 0x01
    PROFILE_REQUEST = 0x02
    PROFILE_STATUS = 0x03


class Status(IntEnum):
    """Answers to a request that carry no profile."""

    UNCHANGED = 0x01
    UNAVAILABLE = 0x02


class UnencodableEmbeddingError(ValueError):
    """The embedding has no valid representation as a voice profile."""


def _header(packet_type: _Type) -> bytes:
    return _COMMON.pack(_MAGIC, PROTOCOL_VERSION, packet_type)


def _binary32(value: float) -> float:
    """Round to binary32. Values beyond its range become infinite, as in IEEE 754."""
    try:
        result: float = _FLOAT32.unpack(_FLOAT32.pack(value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)
    return result


def _is_valid_dimension(model_id: int, count: int) -> bool:
    if model_id == 0 or not 1 <= count <= _MAX_DIMENSION:
        return False
    return MODEL_DIMENSIONS.get(model_id, count) == count


def _is_valid_scale(scale: float) -> bool:
    # Written so that NaN fails too.
    return 0 < scale <= MAX_SCALE


@dataclass(frozen=True)
class VoiceProfile:
    """A speaker embedding, quantised to whole numbers from 0 to 15.

    Equality and hashing use all fields, which is the same as comparing packets.
    The values are biometric data and therefore left out of the representation.
    """

    model_id: int
    scale: float = field(repr=False)
    values: tuple[int, ...] = field(repr=False)

    @classmethod
    def from_embedding(
        cls, embedding: Iterable[float], model_id: int = ZONOS3_MINI
    ) -> VoiceProfile:
        """Quantise an embedding.

        Raises :class:`UnencodableEmbeddingError` if it is all zero, not finite,
        of the wrong length for the model, or if its scale is out of range.
        """
        vector = [_binary32(value) for value in embedding]
        if not _is_valid_dimension(model_id, len(vector)):
            raise UnencodableEmbeddingError(
                f"{len(vector)} values do not fit voice model {model_id:#06x}"
            )
        if not all(map(math.isfinite, vector)):
            raise UnencodableEmbeddingError("the embedding contains a non-finite value")

        # Python floats are binary64, so both divisions have the precision the
        # specification asks for.
        scale = _binary32(max(map(abs, vector)) / _STEPS_TO_PEAK)
        if not _is_valid_scale(scale):
            raise UnencodableEmbeddingError("the embedding is zero, too small or too large")
        values = tuple(max(0, min(15, math.floor(value / scale) + 8)) for value in vector)
        profile = cls(model_id, scale, values)
        if profile.profile_id == 0:
            raise UnencodableEmbeddingError("the profile id is 0, which is reserved")
        return profile

    @cached_property
    def _body(self) -> bytes:
        count = len(self.values)
        # Each value is one hexadecimal digit, and 0 fills up the last byte.
        digits = "".join(f"{value:x}" for value in self.values) + "0" * (count % 2)
        return (
            _header(_Type.VOICE_PROFILE)
            + _PROFILE.pack(self.model_id, _FOUR_BIT_LINEAR, count, self.scale)
            + bytes.fromhex(digits)
        )

    @cached_property
    def profile_id(self) -> int:
        """CRC-32 of the packet, which is also the name of the profile."""
        return zlib.crc32(self._body)

    def encode(self) -> bytes:
        """The packet, 112 bytes for a ZONOS3-Mini profile."""
        return self._body + _PROFILE_ID.pack(self.profile_id)

    def embedding(self) -> tuple[float, ...]:
        """The dequantised embedding, to be given to the synthesiser unchanged."""
        return tuple(_binary32((value - 7.5) * self.scale) for value in self.values)

    @classmethod
    def _parse(cls, payload: bytes) -> VoiceProfile | None:
        if len(payload) < _PROFILE_OVERHEAD:
            return None
        model_id, encoding, count, scale = _PROFILE.unpack_from(payload, _COMMON.size)
        if encoding != _FOUR_BIT_LINEAR or len(payload) != _PROFILE_OVERHEAD + (count + 1) // 2:
            return None
        if not _is_valid_dimension(model_id, count) or not _is_valid_scale(scale):
            return None
        digits = [int(digit, 16) for digit in payload[_VALUES_OFFSET : -_PROFILE_ID.size].hex()]
        if any(digits[count:]):
            return None
        (profile_id,) = _PROFILE_ID.unpack_from(payload, len(payload) - _PROFILE_ID.size)
        if profile_id == 0 or profile_id != zlib.crc32(payload[: -_PROFILE_ID.size]):
            return None
        return cls(model_id, scale, tuple(digits[:count]))


@dataclass(frozen=True)
class ProfileRequest:
    """Asks a node for its voice, naming the profile already held (0 for none)."""

    model_id: int
    known_profile_id: int = 0

    def encode(self) -> bytes:
        return _header(_Type.PROFILE_REQUEST) + _REQUEST.pack(
            self.model_id, 0, self.known_profile_id
        )

    @classmethod
    def _parse(cls, payload: bytes) -> ProfileRequest | None:
        if len(payload) != _COMMON.size + _REQUEST.size:
            return None
        model_id, _reserved, known_profile_id = _REQUEST.unpack_from(payload, _COMMON.size)
        return cls(model_id, known_profile_id)


@dataclass(frozen=True)
class ProfileStatus:
    """Answers a request without sending a profile."""

    status: Status

    def encode(self) -> bytes:
        return _header(_Type.PROFILE_STATUS) + _STATUS.pack(self.status)

    @classmethod
    def _parse(cls, payload: bytes) -> ProfileStatus | None:
        if len(payload) != _COMMON.size + _STATUS.size:
            return None
        (status,) = _STATUS.unpack_from(payload, _COMMON.size)
        return cls(Status(status)) if status in Status._value2member_map_ else None


Packet: TypeAlias = VoiceProfile | ProfileRequest | ProfileStatus


def parse_packet(payload: bytes) -> Packet | None:
    """Parse a control packet, or return ``None`` if it has to be ignored.

    The port is shared with unrelated applications, so a payload that does not
    parse is normal and not an error.
    """
    if len(payload) < _COMMON.size:
        return None
    magic, version, packet_type = _COMMON.unpack_from(payload)
    if magic != _MAGIC or version != PROTOCOL_VERSION:
        return None
    if packet_type == _Type.VOICE_PROFILE:
        return VoiceProfile._parse(payload)
    if packet_type == _Type.PROFILE_REQUEST:
        return ProfileRequest._parse(payload)
    if packet_type == _Type.PROFILE_STATUS:
        return ProfileStatus._parse(payload)
    return None
