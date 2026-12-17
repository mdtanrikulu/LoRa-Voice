"""Checks whether everything a node needs is in place."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Final

from . import paths
from .config import Config, load_config
from .errors import LoraVoiceError
from .models import ModelStore
from .profiles import load_profile
from .protocol import Sharing
from .speech.devices import Direction, find_device, import_sounddevice, list_devices

_ONLY_FOR_OWN_VOICE: Final = "While speaking is disabled, only recording your voice needs this."


class Result(Enum):
    OK = "ok"
    WARNING = "warning"
    FAILED = "failed"


@dataclass(frozen=True)
class Check:
    name: str
    result: Result
    detail: str
    hint: str | None = None


def run_checks(config_path: Path | None = None) -> Iterator[Check]:
    """Yield the outcome of each check. Never raises for a problem it finds."""
    try:
        config = load_config(config_path)
        path = config_path or paths.config_file()
        found = str(path) if path.exists() else f"defaults ({path} does not exist)"
        yield Check("Configuration", Result.OK, found)
    except LoraVoiceError as error:
        yield Check("Configuration", Result.FAILED, str(error), error.hint)
        config = Config()

    for check in (
        _check("Speech library", _speech_library),
        _check("Voice model", lambda: _voice_model(config)),
    ):
        if check.result is Result.FAILED and not config.speak.enabled:
            yield replace(check, result=Result.WARNING, hint=f"{check.hint} {_ONLY_FOR_OWN_VOICE}")
        else:
            yield check
    if config.listen.enabled:
        yield _check("Recognition model", lambda: _recognition_model(config))
        yield _check("Microphone", lambda: _device(config.listen.device, "input"))
    if config.speak.enabled:
        yield _check("Loudspeaker", lambda: _device(config.speak.device, "output"))
    yield _own_voice(config.voice.sharing)
    if config.radio.connection == "serial":
        yield _serial_port(config.radio.address)


def _check(name: str, inspect: Callable[[], str]) -> Check:
    try:
        return Check(name, Result.OK, inspect())
    except LoraVoiceError as error:
        return Check(name, Result.FAILED, str(error), error.hint)


def _speech_library() -> str:
    from .speech.synthesis import LIBRARY_VARIABLE, load_library

    library = load_library()
    origin = f" (from {LIBRARY_VARIABLE})" if os.environ.get(LIBRARY_VARIABLE) else ""
    return f"{library._name}{origin}"


def _voice_model(config: Config) -> str:
    store = ModelStore(config.models.directory)
    for file in store.model.files:
        store.path(file.role)
    return f"{store.model.name} in {store.directory}"


def _recognition_model(config: Config) -> str:
    from .errors import ModelError
    from .speech.recognition import find_model

    model = find_model(config.language, config.listen.model)
    if model.missing_files(config.models.directory):
        raise ModelError(
            f"{model.name} ({model.language}) is not installed", "Run 'lora-voice models download'."
        )
    return f"{model.name} ({model.language})"


def _device(name: str, direction: Direction) -> str:
    sounddevice = import_sounddevice()
    index = find_device(sounddevice, name, direction)
    chosen = str(sounddevice.query_devices(index)["name"])
    others = [other for other in list_devices(sounddevice, direction) if other != chosen]
    return chosen + (f" (also available: {'; '.join(others)})" if others else "")


def _own_voice(sharing: Sharing) -> Check:
    name = "Own voice"
    try:
        profile = load_profile(paths.own_profile_file())
    except LoraVoiceError as error:
        return Check(name, Result.FAILED, str(error), error.hint)
    if profile is None:
        return Check(
            name,
            Result.WARNING,
            "not recorded, others hear you in a neutral voice",
            "Run 'lora-voice voice record' if you want to share yours.",
        )
    if sharing == "nobody":
        return Check(
            name,
            Result.WARNING,
            "recorded but shared with nobody",
            'Set sharing = "everyone" or a list of nodes under [voice] in the configuration.',
        )
    shared = "everyone" if sharing == "everyone" else f"{len(sharing)} node(s)"
    return Check(name, Result.OK, f"recorded and shared with {shared}")


def _serial_port(address: str) -> Check:
    from meshtastic.util import findPorts

    name = "Radio"
    if address:
        if Path(address).exists() or os.name == "nt":
            return Check(name, Result.OK, f"serial port {address}")
        return Check(name, Result.FAILED, f"there is no serial port {address}")
    ports: list[str] = findPorts(True)
    if len(ports) == 1:
        return Check(name, Result.OK, f"serial port {ports[0]}")
    if ports:
        return Check(
            name,
            Result.FAILED,
            f"more than one serial device: {', '.join(ports)}",
            "Set address under [radio] in the configuration.",
        )
    return Check(
        name,
        Result.FAILED,
        "no serial device found",
        'Connect one, or set connection = "tcp" or "ble" under [radio] in the configuration.',
    )
