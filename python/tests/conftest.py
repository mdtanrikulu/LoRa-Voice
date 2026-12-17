"""Shared fixtures. The contract between implementations is in ``core/``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from lora_voice import paths

CORE = Path(__file__).resolve().parents[2] / "core"


def load_core(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((CORE / name).read_text("utf-8"))
    return data


@pytest.fixture(autouse=True)
def isolated_files(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep tests away from the files of whoever runs them."""
    monkeypatch.setenv(paths.DATA_VARIABLE, str(tmp_path / "data"))
    monkeypatch.setenv(paths.CONFIG_VARIABLE, str(tmp_path / "config.toml"))
    if request.node.get_closest_marker("models") is None:
        monkeypatch.delenv(paths.MODELS_VARIABLE, raising=False)
