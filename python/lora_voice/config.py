"""The configuration file and its defaults.

Every setting has a default, so the file is optional. Unknown names and wrong
values are errors: a typing mistake must not silently change who gets to hear
the user's voice.
"""

from __future__ import annotations

import difflib
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias, get_args

from . import paths
from .errors import ConfigError
from .nodes import parse_node
from .protocol import BROADCAST, Sharing

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

Connection: TypeAlias = Literal["serial", "tcp", "ble"]

_CHANNELS: Final = 8


@dataclass(frozen=True)
class RadioConfig:
    connection: Connection = "serial"
    address: str = ""
    """Serial port, ``host[:port]`` or Bluetooth name. Empty finds the only device."""
    channel: int = 0
    destination: int = BROADCAST
    """Node number that gets what the user says."""


@dataclass(frozen=True)
class ListenConfig:
    enabled: bool = True
    model: str = ""
    device: str = ""


@dataclass(frozen=True)
class SpeakConfig:
    enabled: bool = True
    device: str = ""
    threads: int = 0


@dataclass(frozen=True)
class VoiceConfig:
    sharing: Sharing = "nobody"


@dataclass(frozen=True)
class ModelsConfig:
    directory: Path = field(default_factory=paths.models_directory)


@dataclass(frozen=True)
class Config:
    language: str = "en"
    radio: RadioConfig = field(default_factory=RadioConfig)
    listen: ListenConfig = field(default_factory=ListenConfig)
    speak: SpeakConfig = field(default_factory=SpeakConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)


def load_config(path: Path | None = None) -> Config:
    """Read the configuration file.

    Without ``path`` the default location is used, where the file may be absent.
    """
    file = path or paths.config_file()
    try:
        data = tomllib.loads(file.read_text("utf-8"))
    except FileNotFoundError:
        if path is not None:
            raise ConfigError(f"there is no configuration file {path}") from None
        return Config()
    except OSError as error:
        raise ConfigError(f"cannot read {file}: {error.strerror or error}") from error
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f"{file} is not valid TOML: {error}") from error
    try:
        return parse_config(data)
    except ConfigError as error:
        raise ConfigError(f"{file}: {error}", error.hint) from None


def parse_config(data: Mapping[str, Any]) -> Config:
    """Check settings that were read from TOML and fill in the defaults."""
    default = Config()
    sections = {item.name for item in fields(Config)} - {"language"}
    _reject_unknown(data, {"language", *sections}, "")
    updates: dict[str, Any] = {}
    if "language" in data:
        updates["language"] = check("language", data["language"])
    for section in sections & data.keys():
        table = data[section]
        if not isinstance(table, Mapping):
            raise ConfigError(f"{section} must be a table, written as [{section}]")
        current = getattr(default, section)
        _reject_unknown(table, {item.name for item in fields(current)}, f"{section}.")
        updates[section] = replace(
            current, **{name: check(f"{section}.{name}", value) for name, value in table.items()}
        )
    return replace(default, **updates)


def check(name: str, value: Any) -> Any:
    """Validate one setting and convert it from its TOML representation."""
    checker = _CHECKS[name]
    try:
        return checker(value)
    except ValueError as error:
        raise ConfigError(f"{name} {error}") from None


def parse_sharing(value: Any) -> Sharing:
    """``"nobody"``, ``"everyone"`` or a list of nodes."""
    if value in ("nobody", "everyone"):
        sharing: Sharing = value
        return sharing
    if isinstance(value, list) and value and all(isinstance(node, str) for node in value):
        return frozenset(map(parse_node, value))
    raise ValueError('must be "nobody", "everyone" or a list of nodes such as ["!a1b2c3d4"]')


def _reject_unknown(table: Mapping[str, Any], known: set[str], prefix: str) -> None:
    for name in table:
        if name not in known:
            similar = difflib.get_close_matches(name, known, 1)
            raise ConfigError(
                f"unknown setting {prefix}{name}",
                f"Did you mean {prefix}{similar[0]}?"
                if similar
                else f"Known settings: {', '.join(sorted(known))}.",
            )


def _string(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("must be a string")
    return value


def _boolean(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("must be true or false")
    return value


def _integer(value: Any, low: int, high: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"must be a number from {low} to {high}")
    return value


def _language(value: Any) -> str:
    from .speech.text import LANGUAGES

    if value not in LANGUAGES:
        raise ValueError(f"must be one of {', '.join(LANGUAGES)}")
    return _string(value)


def _connection(value: Any) -> str:
    if value not in get_args(Connection):
        raise ValueError(f"must be one of {', '.join(get_args(Connection))}")
    return _string(value)


def _destination(value: Any) -> int:
    return BROADCAST if value == "broadcast" else parse_node(_string(value))


def _directory(value: Any) -> Path:
    path = Path(_string(value)).expanduser()
    if not path.is_absolute():
        raise ValueError("must be an absolute path")
    return path


_CHECKS: Final[dict[str, Any]] = {
    "language": _language,
    "radio.connection": _connection,
    "radio.address": _string,
    "radio.channel": lambda value: _integer(value, 0, _CHANNELS - 1),
    "radio.destination": _destination,
    "listen.enabled": _boolean,
    "listen.model": _string,
    "listen.device": _string,
    "speak.enabled": _boolean,
    "speak.device": _string,
    "speak.threads": lambda value: _integer(value, 0, 256),
    "voice.sharing": parse_sharing,
    "models.directory": _directory,
}
