"""Voice model files: where they are, downloading and verifying them.

Only :meth:`ModelStore.download` uses the network, and only the ``models
download`` command calls it.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Final

from .errors import ModelError
from .protocol import ZONOS3_MINI, VoiceProfile, parse_packet

_CHUNK: Final = 1 << 20
_ATTEMPTS: Final = 4
_TIMEOUT: Final = 30.0
_NETWORK_ERRORS: Final = (
    urllib.error.URLError,
    http.client.HTTPException,
    ConnectionError,
    TimeoutError,
    ssl.SSLError,
)

Progress = Callable[[str, int, int], None]
"""Called with a file name, the bytes present so far and the total."""


@dataclass(frozen=True)
class ModelFile:
    role: str
    name: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class VoiceModel:
    """An entry of the registry in ``core/models.json``."""

    id: int
    name: str
    description: str
    license: str
    neutral_voice: VoiceProfile
    files: tuple[ModelFile, ...]

    def file(self, role: str) -> ModelFile:
        return next(file for file in self.files if file.role == role)


@lru_cache(maxsize=1)
def registry() -> dict[int, VoiceModel]:
    """The registered voice models, by id."""
    text = resources.files(__package__).joinpath("data/models.json").read_text("utf-8")
    return {entry["id"]: _parse_model(entry) for entry in json.loads(text)["models"]}


def default_model() -> VoiceModel:
    """The voice model this implementation speaks with."""
    return registry()[ZONOS3_MINI]


def _parse_model(entry: dict[str, Any]) -> VoiceModel:
    neutral = parse_packet(bytes.fromhex(entry["neutral_voice"]["packet_hex"]))
    if not isinstance(neutral, VoiceProfile):
        raise ValueError(f"model {entry['id']} has no valid neutral voice")
    return VoiceModel(
        id=entry["id"],
        name=entry["name"],
        description=entry["description"],
        license=entry["license"],
        neutral_voice=neutral,
        files=tuple(
            ModelFile(**{key: file[key] for key in ("role", "name", "url", "size", "sha256")})
            for file in entry["files"]
        ),
    )


class ModelStore:
    """The files of one voice model in a directory."""

    def __init__(self, directory: Path, model: VoiceModel | None = None) -> None:
        self.directory = directory
        self.model = model or default_model()

    def path(self, role: str) -> Path:
        """Path of an installed file. Checks its size, but does not read it."""
        file = self.model.file(role)
        path = self.directory / file.name
        if not self._has_right_size(file):
            problem = "is incomplete" if path.exists() else "is not installed"
            raise ModelError(
                f"the voice model file {path} {problem}", "Run 'lora-voice models download'."
            )
        return path

    def missing_files(self) -> list[ModelFile]:
        """Files that are absent or have the wrong size."""
        return [file for file in self.model.files if not self._has_right_size(file)]

    def damaged_files(self, progress: Progress | None = None) -> list[ModelFile]:
        """Files that are missing or whose contents differ from the registry."""
        return [
            file
            for file in self.model.files
            if not self._has_right_size(file)
            or _hash(self.directory / file.name, file, progress).hexdigest() != file.sha256
        ]

    def download(self, progress: Progress | None = None) -> None:
        """Fetch what is missing or damaged, continuing partial downloads.

        A file gets its final name only after its checksum has been verified.
        """
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            needed = self.damaged_files()
            for file in needed:
                (self.directory / file.name).unlink(missing_ok=True)
            self._check_space(needed)
            for file in needed:
                self._fetch(file, progress)
        except OSError as error:
            raise ModelError(f"cannot store models in {self.directory}: {error}") from error

    def _has_right_size(self, file: ModelFile) -> bool:
        path = self.directory / file.name
        return path.is_file() and path.stat().st_size == file.size

    def _partial(self, file: ModelFile) -> Path:
        return self.directory / f"{file.name}.part"

    def _check_space(self, files: list[ModelFile]) -> None:
        present = sum(
            partial.stat().st_size for file in files if (partial := self._partial(file)).exists()
        )
        needed = sum(file.size for file in files) - present
        free = shutil.disk_usage(self.directory).free
        if free < needed:
            raise ModelError(
                f"not enough space in {self.directory}: {needed / 1e9:.1f} GB needed, "
                f"{free / 1e9:.1f} GB free"
            )

    def _fetch(self, file: ModelFile, progress: Progress | None) -> None:
        partial = self._partial(file)
        for attempt in range(1, _ATTEMPTS + 1):
            try:
                _download(file, partial, progress)
                break
            except _NETWORK_ERRORS as error:
                permanent = isinstance(error, urllib.error.HTTPError) and error.code < 500
                if permanent or attempt == _ATTEMPTS:
                    raise ModelError(
                        f"cannot download {file.name}: {error}",
                        "Check the network connection and run the command again; it resumes.",
                    ) from error
                time.sleep(2.0 ** (attempt - 1))

        if _hash(partial, file).hexdigest() != file.sha256:
            partial.unlink()
            raise ModelError(
                f"the download of {file.name} was damaged and has been deleted",
                "Run the command again.",
            )
        partial.replace(self.directory / file.name)


def _download(file: ModelFile, partial: Path, progress: Progress | None) -> None:
    """Complete ``partial``, starting where an earlier download stopped."""
    done = partial.stat().st_size if partial.exists() else 0
    if done > file.size:
        partial.unlink()
        done = 0
    if done == file.size:
        return
    request = urllib.request.Request(file.url, headers={"User-Agent": "lora-voice"})
    if done:
        request.add_header("Range", f"bytes={done}-")
    with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
        if response.status != http.client.PARTIAL_CONTENT:
            done = 0  # The server sends the file from the start.
        with partial.open("ab" if done else "wb") as output:
            while done < file.size:
                chunk = response.read(min(_CHUNK, file.size - done))
                if not chunk:
                    raise ConnectionError(f"connection closed with {file.size - done} bytes to go")
                output.write(chunk)
                done += len(chunk)
                if progress:
                    progress(file.name, done, file.size)


def _hash(path: Path, file: ModelFile, progress: Progress | None = None) -> hashlib._Hash:
    digest = hashlib.sha256()
    done = 0
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
            done += len(chunk)
            if progress:
                progress(file.name, done, file.size)
    return digest
