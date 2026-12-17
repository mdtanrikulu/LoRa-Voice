"""Speech-to-text module using Moonshine (edge-optimized streaming STT)."""

from typing import Callable

from moonshine.transcribe import MicTranscriber


class _LineListener:
    """Listens for completed transcript lines from Moonshine."""

    def __init__(self, on_sentence: Callable[[str], None]):
        self._on_sentence = on_sentence

    def on_line_completed(self, event) -> None:
        text = event.line.text.strip()
        if text:
            self._on_sentence(text)


class SpeechToText:
    """Moonshine-based speech-to-text with built-in VAD and endpoint detection.

    Replaces the manual audio pipeline (SpeechRecognition + Queue + temp WAV +
    faster-whisper + NLTK sentence tokenization) with Moonshine's MicTranscriber.
    """

    def __init__(self, model: str = "tiny", on_sentence: Callable[[str], None] = None):
        if model not in ("tiny", "base"):
            raise ValueError(f"Moonshine model must be 'tiny' or 'base', got '{model}'")
        self.model = model
        self.on_sentence = on_sentence
        self._transcriber = None
        self._listener = None

    def start(self) -> None:
        if self._transcriber is not None:
            return

        self._listener = _LineListener(self.on_sentence)
        self._transcriber = MicTranscriber(
            model_arch=f"moonshine/{self.model}",
        )
        self._transcriber.add_listener(self._listener)
        self._transcriber.start()

    def stop(self) -> None:
        if self._transcriber is not None:
            self._transcriber.stop()
            self._transcriber = None
            self._listener = None
