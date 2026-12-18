"""Exceptions raised by LoRa-Voice.

Every exception carries a message written for the person running the program,
and optionally a hint that says what to do about it.
"""

from __future__ import annotations


class LoraVoiceError(Exception):
    """Base class of all errors this package raises on purpose."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint


class ConfigError(LoraVoiceError):
    """The configuration file or a command line option is invalid."""


class ModelError(LoraVoiceError):
    """A model file is missing, damaged or could not be downloaded."""


class AudioError(LoraVoiceError):
    """A recording is unusable or an audio device failed."""


class RecognitionError(LoraVoiceError):
    """Speech recognition could not start or failed."""


class RadioError(LoraVoiceError):
    """The Meshtastic device is not reachable or refused a packet."""


class ProfileError(LoraVoiceError):
    """The user's own voice profile is missing or damaged."""


class SynthesisError(LoraVoiceError):
    """The speech engine failed."""


class NativeLibraryError(SynthesisError):
    """The native speech library is missing or incompatible."""


class SynthesisCancelledError(SynthesisError):
    """Synthesis stopped because the caller asked for it."""
