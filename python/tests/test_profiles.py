from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from lora_voice import paths
from lora_voice.errors import ProfileError
from lora_voice.nodes import format_node, parse_node
from lora_voice.profiles import delete_profile, load_profile, save_profile
from lora_voice.protocol import ProfileRequest, VoiceProfile

PROFILE = VoiceProfile.from_embedding([1.0] * 192)


def test_only_the_packet_is_stored_and_only_for_the_owner() -> None:
    path = paths.own_profile_file()
    assert load_profile(path) is None
    save_profile(path, PROFILE)
    assert path.read_bytes() == PROFILE.encode()
    assert len(path.read_bytes()) == 208
    assert load_profile(path) == PROFILE
    assert [file.name for file in path.parent.iterdir()] == [path.name]
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_replacing_keeps_the_permissions_tight() -> None:
    path = paths.own_profile_file()
    path.parent.mkdir()
    path.write_bytes(b"old")
    path.chmod(0o644)
    save_profile(path, PROFILE)
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("content", [b"", b"garbage", ProfileRequest(1).encode()])
def test_damaged_files_are_errors(content: bytes, tmp_path: Path) -> None:
    path = tmp_path / "profile"
    path.write_bytes(content)
    with pytest.raises(ProfileError, match="not a valid voice profile"):
        load_profile(path)


def test_failed_write_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(self: Path, target: Path) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(ProfileError, match="cannot write"):
        save_profile(tmp_path / "profile", PROFILE)
    assert list(tmp_path.iterdir()) == []


def test_delete() -> None:
    path = paths.own_profile_file()
    assert not delete_profile(path)
    save_profile(path, PROFILE)
    assert delete_profile(path)
    assert load_profile(path) is None


def test_node_numbers() -> None:
    assert format_node(0xA1B2C3D4) == "!a1b2c3d4"
    assert parse_node(" !a1b2c3d4 ") == parse_node("0xa1b2c3d4") == parse_node("2712847316")


@pytest.mark.parametrize("text", ["", "!", "!xyz", "a1b2c3d4", "0", "!ffffffff", "-5", "!-5"])
def test_invalid_node_numbers(text: str) -> None:
    with pytest.raises(ValueError, match="node"):
        parse_node(text)
