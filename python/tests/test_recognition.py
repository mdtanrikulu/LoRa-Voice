"""Choosing recognition models. test_speech_models.py covers recognition itself."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from lora_voice.errors import LoraVoiceError, ModelError
from lora_voice.speech.recognition import MoonshineRecogniser, available_models, find_model


def test_english_streams_with_the_small_model_by_default() -> None:
    model = find_model("en")
    assert model.name == "small-streaming"
    assert not model.is_non_commercial


def test_every_available_model_can_be_found() -> None:
    models = available_models()
    assert {"en", "es", "ja"} <= models.keys()
    for language, choices in models.items():
        assert find_model(language) in choices
        for model in choices:
            assert find_model(language, model.name) == model


def test_unknown_choices_name_the_alternatives() -> None:
    with pytest.raises(LoraVoiceError) as caught:
        find_model("sw")
    assert "en" in f"{caught.value} {caught.value.hint}"
    with pytest.raises(LoraVoiceError) as caught:
        find_model("en", "huge")
    assert "small-streaming" in f"{caught.value} {caught.value.hint}"


def test_damaged_files_are_downloaded_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Moonshine itself only looks at their size."""
    import google_crc32c
    from moonshine_voice import download

    model = find_model("en")
    directory = model.directory(tmp_path)
    directory.mkdir(parents=True)
    good = b"good"
    checksum = base64.b64encode(google_crc32c.Checksum(good).digest()).decode()
    monkeypatch.setattr(
        type(model), "files", lambda self: [
            {"name": name, "size": 4, "checksum": checksum, "checksum_type": "crc32c"}
            for name in ("good", "damaged", "missing")
        ],
    )  # fmt: skip
    (directory / "good").write_bytes(good)
    (directory / "damaged").write_bytes(b"evil")

    def fetch(_model: object, cache_root: Path, on_progress: object) -> None:
        assert [path.name for path in directory.iterdir()] == ["good"]
        for name in ("damaged", "missing"):
            (directory / name).write_bytes(good)

    monkeypatch.setattr(download, "download_model_from_info", fetch)
    model.download(tmp_path, lambda name, fraction: None)
    assert model.damaged_files(tmp_path) == []


def test_missing_model_is_not_downloaded(tmp_path: Path) -> None:
    with pytest.raises(ModelError) as caught:
        MoonshineRecogniser(find_model("en"), tmp_path, lambda text: None)
    assert "models download" in str(caught.value.hint)
    assert list(tmp_path.iterdir()) == []
