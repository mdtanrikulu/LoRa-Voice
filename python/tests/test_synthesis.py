"""Finding and loading the native library. test_speech_models.py covers the engine."""

from __future__ import annotations

import ctypes
from collections.abc import Iterator
from pathlib import Path

import pytest

from lora_voice.errors import NativeLibraryError
from lora_voice.speech import synthesis


@pytest.fixture(autouse=True)
def not_loaded() -> Iterator[None]:
    synthesis.load_library.cache_clear()
    yield
    synthesis.load_library.cache_clear()


def test_missing_library_is_explained(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(synthesis.LIBRARY_VARIABLE, str(tmp_path / "absent.so"))
    with pytest.raises(NativeLibraryError, match=r"absent\.so") as caught:
        synthesis.load_library()
    assert synthesis.LIBRARY_VARIABLE in str(caught.value.hint)


def test_places_are_searched_in_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    package = tmp_path / "lora_voice"
    (package / "speech").mkdir(parents=True)
    bundled = package / "libloravoice_tts.so"
    bundled.touch()
    tried: list[str] = []

    def load(name: str) -> None:
        tried.append(name)
        raise OSError("not found")

    monkeypatch.delenv(synthesis.LIBRARY_VARIABLE, raising=False)
    monkeypatch.setattr(synthesis, "__file__", str(package / "speech" / "synthesis.py"))
    monkeypatch.setattr(synthesis.sys, "platform", "linux")
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: "libloravoice_tts.so.1")
    monkeypatch.setattr(synthesis.ctypes, "CDLL", load)
    with pytest.raises(NativeLibraryError):
        synthesis.load_library()
    assert tried == [str(bundled), "libloravoice_tts.so.1", "libloravoice_tts.so"]
