"""Recordings: reading, checking, resampling and writing them.

Audio is mono, in NumPy arrays of 32-bit floats between -1 and 1.
"""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, TypeAlias

import numpy as np
import numpy.typing as npt

from .errors import AudioError

Samples: TypeAlias = npt.NDArray[np.float32]

MIN_RECORDING_SECONDS: Final = 3.0
GOOD_RECORDING_SECONDS: Final = 10.0
MAX_RECORDING_SECONDS: Final = 60.0
"""The speaker encoder ignores everything after this."""

_ENCODER_RATES: Final = (16_000, 44_100)
_MIN_PEAK: Final = 0.01
_CLIPPED_FRACTION: Final = 0.001


@dataclass(frozen=True)
class Recording:
    """A recording that is ready for the speaker encoder."""

    samples: Samples
    sample_rate: int
    warnings: tuple[str, ...] = field(default=())

    @property
    def seconds(self) -> float:
        return len(self.samples) / self.sample_rate


def read_audio(path: Path) -> tuple[Samples, int]:
    """Read an audio file and mix it down to one channel."""
    import soundfile

    try:
        channels, rate = soundfile.read(path, dtype="float32", always_2d=True)
    except OSError as error:
        raise AudioError(f"cannot read {path}: {error.strerror or error}") from error
    except soundfile.LibsndfileError as error:
        raise AudioError(
            f"cannot read {path}: {error.error_string}",
            "WAV, FLAC, OGG and MP3 files work.",
        ) from error
    return channels.mean(axis=1, dtype=np.float32), int(rate)


def write_wav(path: Path, samples: Samples, sample_rate: int) -> None:
    """Write a 16-bit WAV file."""
    pcm = np.rint(np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    try:
        with path.open("wb") as output, wave.open(output, "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(sample_rate)
            file.writeframes(pcm.tobytes())
    except OSError as error:
        raise AudioError(f"cannot write {path}: {error.strerror or error}") from error


def prepare_recording(samples: Samples, sample_rate: int) -> Recording:
    """Check a voice recording and convert it to a rate the encoder accepts."""
    if not np.isfinite(samples).all():
        raise AudioError("the recording contains invalid samples")
    seconds = len(samples) / sample_rate
    if seconds < MIN_RECORDING_SECONDS:
        raise AudioError(
            f"the recording is {seconds:.1f} s long, at least {MIN_RECORDING_SECONDS:.0f} s "
            "are needed",
            f"{GOOD_RECORDING_SECONDS:.0f} to {MAX_RECORDING_SECONDS:.0f} seconds of natural "
            "speech work best.",
        )
    samples = samples[: int(MAX_RECORDING_SECONDS * sample_rate)]
    peak = float(np.abs(samples).max())
    if peak < _MIN_PEAK:
        raise AudioError(
            "the recording is silent", "Check that the right microphone is selected and not muted."
        )

    warnings = []
    if seconds < GOOD_RECORDING_SECONDS:
        warnings.append(
            f"only {seconds:.1f} s of audio; {GOOD_RECORDING_SECONDS:.0f} s or more "
            "resemble the speaker better"
        )
    if seconds > MAX_RECORDING_SECONDS:
        warnings.append(f"only the first {MAX_RECORDING_SECONDS:.0f} s are used")
    if np.mean(np.abs(samples) >= 0.999) > _CLIPPED_FRACTION:
        warnings.append("the recording is distorted; record again at a lower level")

    target = sample_rate if sample_rate in _ENCODER_RATES else _ENCODER_RATES[0]
    return Recording(resample(samples, sample_rate, target), target, tuple(warnings))


def resample(samples: Samples, source_rate: int, target_rate: int) -> Samples:
    """Convert the sample rate with a Kaiser-windowed sinc filter.

    The filter cuts off just below the lower of both Nyquist frequencies, so
    downsampling does not fold high frequencies back into the speech band.
    """
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if source_rate == target_rate or len(samples) == 0:
        return samples.astype(np.float32, copy=False)

    zero_crossings, rolloff, beta = 32, 0.94, 9.0
    cutoff = rolloff * min(1.0, target_rate / source_rate)
    half_width = math.ceil(zero_crossings / cutoff)
    offsets = np.arange(-half_width + 1, half_width + 1)
    padded = np.pad(samples.astype(np.float64), half_width)

    divisor = math.gcd(source_rate, target_rate)
    step, phases = source_rate // divisor, target_rate // divisor
    count = math.ceil(len(samples) * target_rate / source_rate)
    output = np.empty(count, dtype=np.float32)
    # Output samples with the same phase share filter coefficients, but common
    # rate pairs have up to 441 phases, so computing them per block is as fast.
    for start in range(0, count, 8192):
        position = np.arange(start, min(start + 8192, count), dtype=np.int64) * step
        whole, phase = np.divmod(position, phases)
        distance = offsets - (phase / phases)[:, None]
        window = np.i0(beta * np.sqrt(np.clip(1 - (distance / half_width) ** 2, 0, None)))
        taps = cutoff * np.sinc(cutoff * distance) * window / np.i0(beta)
        output[start : start + len(position)] = np.einsum(
            "ij,ij->i", padded[whole[:, None] + offsets + half_width], taps
        )
    return output
