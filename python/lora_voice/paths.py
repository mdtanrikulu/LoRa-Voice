"""Where LoRa-Voice keeps its files."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

import platformdirs

CONFIG_VARIABLE: Final = "LORAVOICE_CONFIG"
MODELS_VARIABLE: Final = "LORAVOICE_MODELS_DIR"
DATA_VARIABLE: Final = "LORAVOICE_DATA_DIR"

_APP: Final = "lora-voice"


def config_file() -> Path:
    """The configuration file, which need not exist."""
    if override := os.environ.get(CONFIG_VARIABLE):
        return Path(override)
    return platformdirs.user_config_path(_APP, appauthor=False) / "config.toml"


def data_directory() -> Path:
    if override := os.environ.get(DATA_VARIABLE):
        return Path(override)
    return platformdirs.user_data_path(_APP, appauthor=False)


def models_directory() -> Path:
    if override := os.environ.get(MODELS_VARIABLE):
        return Path(override)
    return data_directory() / "models"


def own_profile_file() -> Path:
    return data_directory() / "voice.lvprofile"
