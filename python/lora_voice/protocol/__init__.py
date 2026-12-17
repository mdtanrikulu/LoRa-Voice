"""The LoRa-Voice wire protocol, version 2.

This package implements ``core/protocol.md`` and nothing else. It uses only the
standard library and performs no input or output, so it can be read next to the
specification or copied into another project.

* :mod:`~lora_voice.protocol.packets`: control packets (section 3)
* :mod:`~lora_voice.protocol.session`: profile exchange (section 4)
* :mod:`~lora_voice.protocol.splitter`: splitting text (section 6)
"""

from .packets import (
    MAX_CONTROL_BYTES,
    MODEL_DIMENSIONS,
    PROTOCOL_VERSION,
    ZONOS3_MINI,
    Packet,
    ProfileRequest,
    ProfileStatus,
    Status,
    UnencodableEmbeddingError,
    VoiceProfile,
    parse_packet,
)
from .session import (
    BROADCAST,
    CONTROL_PORT,
    TEXT_PORT,
    Effects,
    Outgoing,
    ProfileSession,
    Sharing,
)
from .splitter import MAX_TEXT_BYTES, split_text

__all__ = [
    "BROADCAST",
    "CONTROL_PORT",
    "MAX_CONTROL_BYTES",
    "MAX_TEXT_BYTES",
    "MODEL_DIMENSIONS",
    "PROTOCOL_VERSION",
    "TEXT_PORT",
    "ZONOS3_MINI",
    "Effects",
    "Outgoing",
    "Packet",
    "ProfileRequest",
    "ProfileSession",
    "ProfileStatus",
    "Sharing",
    "Status",
    "UnencodableEmbeddingError",
    "VoiceProfile",
    "parse_packet",
    "split_text",
]
