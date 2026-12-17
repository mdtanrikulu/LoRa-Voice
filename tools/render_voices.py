#!/usr/bin/env python3
"""Create the audio and the voice packets of the demo with the real speech engine.

Every voice takes the same path as on a radio: recording, speaker encoder, 112-byte
packet, and then speech from nothing but the text and that packet.

    pip install ./python
    export LORAVOICE_TTS_LIBRARY=/path/to/libloravoice_tts.so
    export LORAVOICE_MODELS_DIR=/path/to/models
    python demo/tools/render_voices.py /path/to/ZONOS3-Mini/assets/default_voices

Needs ffmpeg. Replaces demo/audio/ and demo/voices.json.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from lora_voice import paths
from lora_voice.audio import prepare_recording, read_audio, write_wav
from lora_voice.models import ModelStore
from lora_voice.protocol import VoiceProfile, parse_packet
from lora_voice.speech.synthesis import SpeechEngine, embed_speaker
from lora_voice.speech.text import SpeechText

DEMO = Path(__file__).resolve().parent.parent
PEAKS = 56
RECORDING_SECONDS = 7.0

# Only voices that their publisher offers for this purpose, never real users.
VOICES = [
    ("imogen", "Imogen", "British", "English/Imogen_*"),
    ("cillian", "Cillian", "Irish", "English/Cillian_*"),
    ("wyatt", "Wyatt", "American", "English/Wyatt_*"),
    ("morgana", "Morgana", "Witch", "English/Morgana_*"),
    ("thaddeus", "Thaddeus", "Announcer", "English/Thaddeus_*"),
    ("sakura", "Sakura", "Anime", "English/Sakura_*"),
]
LINES = [
    "Good morning! The sky is clear, and I can see the whole valley from up here.",
    "Great to hear you. Let's meet at the cabin before sunset.",
    "The bridge is open again, so take the short way down.",
    "Could you bring some coffee? It is freezing up here.",
]


def peaks(samples: np.ndarray) -> list[int]:
    """The loudness over time as whole numbers up to 100, to draw a waveform."""
    loudness = [float(np.sqrt(np.mean(part**2))) for part in np.array_split(samples, PEAKS)]
    return [round(100 * value / max(loudness)) for value in loudness]


def save(name: str, samples: np.ndarray, rate: int) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as directory:
        wav = Path(directory) / "clip.wav"
        write_wav(wav, samples, rate)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", wav, "-af", "loudnorm=I=-18:TP=-2:LRA=11",
             "-ar", "44100", "-ac", "1", "-b:a", "64k", "-map_metadata", "-1",
             DEMO / "audio" / f"{name}.mp3"],
            check=True,
        )  # fmt: skip
    return {
        "file": f"audio/{name}.mp3",
        "seconds": round(len(samples) / rate, 2),
        "peaks": peaks(samples),
    }


def main(source: Path) -> None:
    store = ModelStore(paths.models_directory())
    text = SpeechText("en")
    (DEMO / "audio").mkdir(exist_ok=True)
    for old in (DEMO / "audio").glob("*.mp3"):
        old.unlink()

    voices = []
    with SpeechEngine(store.path("backbone"), store.path("decoder")) as engine:

        def speak(name: str, packet: bytes) -> list[dict[str, object]]:
            profile = parse_packet(packet)
            assert isinstance(profile, VoiceProfile)
            clips = []
            for number, line in enumerate(LINES):
                audio = np.concatenate(list(engine.stream(text.prepare(line), profile.embedding())))
                clips.append(save(f"{name}-{number}", audio, engine.sample_rate))
            print(name, "done")
            return clips

        for key, name, style, pattern in VOICES:
            clip = next(p for p in sorted(source.glob(pattern)) if p.suffix != ".npy")
            samples, rate = read_audio(clip)
            embedding = embed_speaker(
                store.path("speaker-encoder"), prepare_recording(samples, rate)
            )
            packet = VoiceProfile.from_embedding(embedding).encode()
            excerpt = samples[: int(RECORDING_SECONDS * rate)].copy()
            fade = int(0.4 * rate)
            excerpt[-fade:] *= np.linspace(1, 0, fade, dtype=excerpt.dtype)
            voices.append(
                {
                    "key": key,
                    "name": name,
                    "style": style,
                    "packet_hex": packet.hex(),
                    "recording": save(f"{key}-recording", excerpt, rate),
                    "recording_seconds": round(len(samples) / rate, 1),
                    "clips": speak(key, packet),
                }
            )
        neutral = store.model.neutral_voice.encode()
        result = {
            "lines": LINES,
            "neutral": {"packet_hex": neutral.hex(), "clips": speak("neutral", neutral)},
            "voices": voices,
        }
    (DEMO / "voices.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
