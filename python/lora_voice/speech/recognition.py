"""Speech recognition with Moonshine."""

from __future__ import annotations

import base64
import contextlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from ..audio import Samples
from ..errors import ConfigError, ModelError, RecognitionError

if TYPE_CHECKING:
    from moonshine_voice import ModelArch

logger = logging.getLogger(__name__)

PREFERRED_MODEL: Final = "small-streaming"
_MAX_LINES: Final = 50


@dataclass(frozen=True)
class RecognitionModel:
    """One of the models Moonshine publishes."""

    language: str
    name: str
    arch: ModelArch
    url: str

    @property
    def is_non_commercial(self) -> bool:
        """Whether the Moonshine Community License applies instead of MIT."""
        return self.language != "en" and not self.name.endswith("-streaming")

    def directory(self, models: Path) -> Path:
        """Where Moonshine keeps the files of this model below ``models``."""
        return _cache_root(models) / self.url.removeprefix("https://")

    def files(self) -> list[dict[str, Any]]:
        """Name, size and checksum of every file, as listed by the library."""
        from moonshine_voice.moonshine_api import moonshine_get_stt_dependencies_string

        manifest = json.loads(
            moonshine_get_stt_dependencies_string(self.language, {"model_arch": int(self.arch)})
        )
        files: list[dict[str, Any]] = manifest["groups"][0]["files"]
        return files

    def missing_files(self, models: Path) -> list[str]:
        """Files that are absent or have the wrong size."""
        directory = self.directory(models)
        return [
            file["name"]
            for file in self.files()
            if not (path := directory / file["name"]).is_file()
            or path.stat().st_size != file["size"]
        ]

    def damaged_files(self, models: Path) -> list[str]:
        """Like :meth:`missing_files`, but reads the files and checks the contents."""
        import google_crc32c

        damaged = self.missing_files(models)
        for file in self.files():
            if file["name"] in damaged or file.get("checksum_type") != "crc32c":
                continue
            checksum = google_crc32c.Checksum()
            with (self.directory(models) / file["name"]).open("rb") as stream:
                for _ in checksum.consume(stream, 1 << 20):
                    pass
            if base64.b64encode(checksum.digest()).decode() != file["checksum"]:
                damaged.append(file["name"])
        return damaged

    def download(self, models: Path, progress: Callable[[str, float], None]) -> None:
        """Fetch what is missing or damaged. Moonshine resumes and verifies downloads.

        It takes every file of the right size for a good one, though.
        """
        from moonshine_voice.download import download_model_from_info, find_model_info

        try:
            for name in self.damaged_files(models):
                (self.directory(models) / name).unlink(missing_ok=True)
            download_model_from_info(
                find_model_info(self.language, self.arch),
                cache_root=_cache_root(models),
                on_progress=lambda fraction, name: progress(name, fraction),
            )
        except (OSError, ValueError) as error:
            raise ModelError(
                f"cannot download the speech recognition model: {error}",
                "Check the network connection and run the command again; it resumes.",
            ) from error


def available_models() -> dict[str, list[RecognitionModel]]:
    """Every model the installed Moonshine version offers, by language code.

    The default of a language comes first.
    """
    from moonshine_voice.download import find_model_info, supported_languages
    from moonshine_voice.moonshine_api import ModelArch, model_arch_to_string

    models: dict[str, list[RecognitionModel]] = {}
    for language in supported_languages():
        default = find_model_info(language)["model_arch"]
        found = []
        for arch in sorted(ModelArch, key=lambda arch: arch != default):
            with contextlib.suppress(ValueError):
                info = find_model_info(language, arch)
                name = model_arch_to_string(arch)
                found.append(RecognitionModel(language, name, arch, info["download_url"]))
        models[language] = found
    return models


def find_model(language: str, name: str = "") -> RecognitionModel:
    """Look up a model. Without a name, prefer a small streaming one."""
    catalogue = available_models()
    if language not in catalogue:
        raise ConfigError(
            f"speech recognition does not support the language {language!r}",
            f"Supported: {', '.join(sorted(catalogue))}. To only receive, use --no-listen.",
        )
    models = {model.name: model for model in catalogue[language]}
    if not name:
        return models.get(PREFERRED_MODEL) or catalogue[language][0]
    if name not in models:
        raise ConfigError(
            f"there is no speech recognition model {name!r} for the language {language!r}",
            f"Available: {', '.join(models)}.",
        )
    return models[name]


class MoonshineRecogniser:
    """Streaming recognition that reports each finished line once."""

    def __init__(
        self, model: RecognitionModel, models: Path, on_text: Callable[[str], None]
    ) -> None:
        if model.missing_files(models):
            raise ModelError(
                f"the speech recognition model {model.name} ({model.language}) is not installed",
                "Run 'lora-voice models download'.",
            )
        from moonshine_voice import MoonshineError, Transcriber

        self._on_text = on_text
        self._lines = 0
        try:
            # Moonshine keeps every line of a stream and converts all of them on each
            # update, so the recorded audio is left out and streams are renewed.
            self._transcriber: Any = Transcriber(
                model.directory(models), model.arch, options={"return_audio_data": False}
            )
            self._stream = self._open_stream()
        except MoonshineError as error:
            raise RecognitionError(f"cannot start speech recognition: {error}") from error

    def add(self, samples: Samples, sample_rate: int) -> None:
        from moonshine_voice import MoonshineError

        try:
            self._stream.add_audio(samples, sample_rate)
        except MoonshineError as error:
            raise RecognitionError(f"speech recognition failed: {error}") from error
        if self._lines >= _MAX_LINES:
            self.finish()

    def finish(self) -> None:
        self._stream.stop()
        self._stream.close()
        self._stream = self._open_stream()

    def close(self) -> None:
        self._stream.close()
        self._transcriber.close()

    def _open_stream(self) -> Any:
        self._lines = 0
        stream = self._transcriber.create_stream()
        stream.add_listener(self._on_event)
        stream.start()
        return stream

    def _on_event(self, event: Any) -> None:
        from moonshine_voice.transcriber import Error, LineCompleted

        if isinstance(event, Error):
            logger.warning("speech recognition: %s", event.error)
        elif isinstance(event, LineCompleted):
            self._lines += 1
            if text := event.line.text.strip():
                self._on_text(text)


def _cache_root(models: Path) -> Path:
    # Moonshine resolves the path too; doing it here keeps both in agreement.
    return (models / "moonshine").resolve()
