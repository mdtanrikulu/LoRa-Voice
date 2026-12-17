from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile

from lora_voice.audio import Samples, prepare_recording, read_audio, resample, write_wav
from lora_voice.errors import AudioError


def tone(frequency: float, rate: int, seconds: float = 1.0, level: float = 0.5) -> Samples:
    time = np.arange(int(rate * seconds)) / rate
    return (level * np.sin(2 * np.pi * frequency * time)).astype(np.float32)


def level(samples: Samples) -> float:
    """Root mean square without the edges, where the filter sees silence."""
    middle = samples[len(samples) // 10 : -len(samples) // 10]
    return float(np.sqrt(np.mean(middle**2)))


@pytest.mark.parametrize("source", [8_000, 22_050, 44_100, 48_000, 96_000])
def test_resampling_preserves_speech(source: int) -> None:
    result = resample(tone(1_000, source), source, 16_000)
    assert result.dtype == np.float32
    expected = tone(1_000, 16_000)
    assert len(result) == len(expected)
    np.testing.assert_allclose(result[1000:-1000], expected[1000:-1000], atol=2e-3)


@pytest.mark.parametrize(
    ("source", "frequency"), [(44_100, 9_000), (48_000, 8_500), (48_000, 15_000)]
)
def test_resampling_does_not_alias(source: int, frequency: int) -> None:
    result = resample(tone(frequency, source), source, 16_000)
    assert 20 * np.log10(level(result) / level(tone(frequency, source))) < -60


def test_resampling_keeps_constants_and_unusual_rates() -> None:
    result = resample(np.ones(11_025, np.float32), 11_025, 16_001)
    assert len(result) == 16_001
    np.testing.assert_allclose(result[500:-500], 1.0, atol=1e-3)


def test_resampling_to_the_same_rate_changes_nothing() -> None:
    samples = tone(100, 16_000)
    assert resample(samples, 16_000, 16_000) is samples


def test_stereo_files_are_mixed_down(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    left = tone(440, 48_000)
    soundfile.write(path, np.stack([left, np.zeros_like(left)], axis=1), 48_000, subtype="FLOAT")
    samples, rate = read_audio(path)
    assert rate == 48_000
    np.testing.assert_allclose(samples, left / 2, atol=1e-6)


def test_wav_round_trip_clips(tmp_path: Path) -> None:
    path = tmp_path / "out.wav"
    write_wav(path, np.array([0.0, 0.5, 2.0, -2.0], np.float32), 44_100)
    samples, rate = read_audio(path)
    assert rate == 44_100
    np.testing.assert_allclose(samples, [0, 0.5, 1, -1], atol=1e-4)


def test_unreadable_files(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="cannot read"):
        read_audio(tmp_path / "absent.wav")
    text = tmp_path / "text.wav"
    text.write_text("not audio")
    with pytest.raises(AudioError, match="cannot read") as caught:
        read_audio(text)
    assert caught.value.hint


def test_unwritable_file(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="cannot write"):
        write_wav(tmp_path / "absent" / "out.wav", tone(1, 8_000), 8_000)


@pytest.mark.parametrize(("rate", "target"), [(16_000, 16_000), (44_100, 44_100), (48_000, 16_000)])
def test_recordings_get_a_rate_the_encoder_accepts(rate: int, target: int) -> None:
    recording = prepare_recording(tone(300, rate, 12), rate)
    assert recording.sample_rate == target
    assert recording.seconds == pytest.approx(12)
    assert recording.warnings == ()


def test_short_recordings_are_refused_or_warned_about() -> None:
    with pytest.raises(AudioError, match=r"2\.9 s long"):
        prepare_recording(tone(300, 16_000, 2.9), 16_000)
    recording = prepare_recording(tone(300, 16_000, 3), 16_000)
    assert "only 3.0 s" in recording.warnings[0]


def test_long_recordings_are_cut() -> None:
    recording = prepare_recording(tone(300, 16_000, 70), 16_000)
    assert recording.seconds == 60
    assert "first 60 s" in recording.warnings[0]


def test_silent_and_invalid_recordings_are_refused() -> None:
    with pytest.raises(AudioError, match="silent"):
        prepare_recording(tone(300, 16_000, 5, level=0.001), 16_000)
    broken = tone(300, 16_000, 5)
    broken[7] = np.nan
    with pytest.raises(AudioError, match="invalid"):
        prepare_recording(broken, 16_000)


def test_distorted_recordings_cause_a_warning() -> None:
    samples = np.clip(tone(300, 16_000, 12, level=3.0), -1, 1)
    assert "distorted" in prepare_recording(samples, 16_000).warnings[0]
