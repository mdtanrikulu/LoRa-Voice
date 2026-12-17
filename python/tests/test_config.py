from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from lora_voice import paths
from lora_voice.config import Config, load_config, parse_config
from lora_voice.errors import ConfigError
from lora_voice.protocol import BROADCAST

FULL = """
language = "de"

[radio]
connection = "tcp"
address = "192.168.1.20"
channel = 2
destination = "!a1b2c3d4"

[listen]
enabled = false
model = "tiny-streaming"
device = "USB"

[speak]
enabled = true
device = "Headphones"
threads = 4

[voice]
sharing = ["!a1b2c3d4", "0x11"]

[models]
directory = "/srv/models"
"""


def test_every_setting_is_read(tmp_path: Path) -> None:
    file = tmp_path / "other.toml"
    file.write_text(FULL)
    config = load_config(file)
    assert config.language == "de"
    assert (config.radio.connection, config.radio.address) == ("tcp", "192.168.1.20")
    assert (config.radio.channel, config.radio.destination) == (2, 0xA1B2C3D4)
    assert (config.listen.enabled, config.listen.model, config.listen.device) == (
        False, "tiny-streaming", "USB",
    )  # fmt: skip
    assert (config.speak.enabled, config.speak.device, config.speak.threads) == (
        True, "Headphones", 4,
    )  # fmt: skip
    assert config.voice.sharing == {0xA1B2C3D4, 0x11}
    assert config.models.directory == Path("/srv/models")


def test_defaults_protect_the_voice() -> None:
    config = load_config()
    assert config == Config()
    assert config.voice.sharing == "nobody"
    assert config.radio.destination == BROADCAST


def test_default_location_is_read() -> None:
    paths.config_file().write_text('language = "fr"')
    assert load_config().language == "fr"


def test_models_directory_follows_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_config().models.directory == paths.data_directory() / "models"
    monkeypatch.setenv(paths.MODELS_VARIABLE, "/srv/models")
    assert load_config().models.directory == Path("/srv/models")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"language": "xx"}, "language must be one of"),
        ({"language": 3}, "language must be one of"),
        ({"radio": {"connection": "usb"}}, "radio.connection must be one of serial, tcp, ble"),
        ({"radio": {"channel": 8}}, "radio.channel must be a number from 0 to 7"),
        ({"radio": {"channel": True}}, "radio.channel must be a number"),
        ({"radio": {"address": 4}}, "radio.address must be a string"),
        ({"radio": {"destination": "Ann"}}, "radio.destination 'Ann' is not a node number"),
        ({"radio": {"destination": "!ffffffff"}}, "not the number of a single node"),
        ({"radio": 1}, "radio must be a table"),
        ({"listen": {"enabled": "yes"}}, "listen.enabled must be true or false"),
        ({"speak": {"threads": -1}}, "speak.threads must be a number"),
        ({"voice": {"sharing": "all"}}, "voice.sharing must be"),
        ({"voice": {"sharing": []}}, "voice.sharing must be"),
        ({"voice": {"sharing": [7]}}, "voice.sharing must be"),
        ({"voice": {"sharing": ["everyone"]}}, "voice.sharing 'everyone' is not a node"),
        ({"models": {"directory": "models"}}, "models.directory must be an absolute path"),
    ],
)
def test_wrong_values_are_explained(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError) as caught:
        parse_config(data)
    assert message in str(caught.value)


def test_misspelled_settings_are_errors_with_a_suggestion() -> None:
    with pytest.raises(ConfigError, match=r"unknown setting voice\.shareing") as caught:
        parse_config({"voice": {"shareing": "nobody"}})
    assert caught.value.hint == "Did you mean voice.sharing?"
    with pytest.raises(ConfigError, match="unknown setting xyz") as caught:
        parse_config({"xyz": 1})
    assert caught.value.hint is not None
    assert "radio" in caught.value.hint


def test_file_errors_name_the_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="there is no configuration file"):
        load_config(tmp_path / "absent.toml")
    file = tmp_path / "broken.toml"
    file.write_text("language = ")
    with pytest.raises(ConfigError, match=r"broken\.toml is not valid TOML"):
        load_config(file)
    file.write_text("[radio]\nchannel = 9")
    with pytest.raises(ConfigError, match=r"broken\.toml: radio\.channel"):
        load_config(file)
