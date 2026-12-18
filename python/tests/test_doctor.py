from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from lora_voice import doctor, paths
from lora_voice.cli import main
from lora_voice.doctor import Check, Result, run_checks
from lora_voice.errors import AudioError
from lora_voice.profiles import save_profile
from lora_voice.protocol import VoiceProfile
from lora_voice.speech import synthesis


class SoundDevice:
    PortAudioError = RuntimeError
    devices = (
        {"name": "Built-in", "index": 0, "max_input_channels": 0, "max_output_channels": 2},
        {"name": "Headset", "index": 1, "max_input_channels": 1, "max_output_channels": 2},
    )

    def query_devices(self, device: object = None, kind: str | None = None) -> object:
        if device is None:
            return self.devices[1] if kind else self.devices
        if isinstance(device, int):
            return self.devices[device]
        raise ValueError(f"No device matching {device}")


def checks() -> dict[str, Check]:
    return {check.name: check for check in run_checks()}


@pytest.fixture(autouse=True)
def empty_computer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    synthesis.load_library.cache_clear()
    monkeypatch.setenv(synthesis.LIBRARY_VARIABLE, str(tmp_path / "absent.so"))

    def fail() -> None:
        raise AudioError("audio is not available", "install it")

    monkeypatch.setattr(doctor, "import_sounddevice", fail)
    monkeypatch.setattr("meshtastic.util.findPorts", lambda _: [])
    yield  # type: ignore[misc]
    synthesis.load_library.cache_clear()


def test_everything_missing_is_found_and_explained(capsys: pytest.CaptureFixture[str]) -> None:
    result = checks()
    failed = {name for name, check in result.items() if check.result is Result.FAILED}
    assert failed == {
        "Speech library", "Voice model", "Recognition model", "Microphone", "Loudspeaker", "Radio",
    }  # fmt: skip
    assert all(check.hint for check in result.values() if check.result is not Result.OK)
    assert main(["doctor"]) == 1
    assert "[failed ] Speech library" in capsys.readouterr().out


def test_broken_configuration_does_not_stop_the_checks() -> None:
    paths.config_file().write_text("[radio]\nchanel = 1")
    result = checks()
    assert result["Configuration"].result is Result.FAILED
    assert result["Configuration"].hint == "Did you mean radio.channel?"
    assert "Radio" in result


def test_checks_follow_the_configuration() -> None:
    paths.config_file().write_text(
        '[radio]\nconnection = "tcp"\naddress = "x"\n'
        "[listen]\nenabled = false\n[speak]\nenabled = false"
    )
    result = checks()
    assert set(result) == {"Configuration", "Speech library", "Voice model", "Own voice"}
    assert not [check for check in result.values() if check.result is Result.FAILED]
    for name in ("Speech library", "Voice model"):
        assert result[name].result is Result.WARNING
        assert "only recording your voice needs this" in str(result[name].hint)
    assert main(["doctor"]) == 0


def test_audio_devices_are_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "import_sounddevice", SoundDevice)
    result = checks()
    assert result["Microphone"] == Check("Microphone", Result.OK, "Headset")
    assert result["Loudspeaker"].detail == "Headset (also available: Built-in)"
    paths.config_file().write_text('[listen]\ndevice = "USB"')
    assert "no microphone matches 'USB'" in checks()["Microphone"].detail


def test_serial_ports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("meshtastic.util.findPorts", lambda _: ["/dev/a"])
    assert checks()["Radio"] == Check("Radio", Result.OK, "serial port /dev/a")
    monkeypatch.setattr("meshtastic.util.findPorts", lambda _: ["/dev/a", "/dev/b"])
    assert "more than one" in checks()["Radio"].detail
    paths.config_file().write_text('[radio]\naddress = "/dev/absent"')
    assert checks()["Radio"].result is Result.FAILED


def test_own_voice() -> None:
    assert checks()["Own voice"].result is Result.WARNING
    save_profile(paths.own_profile_file(), VoiceProfile.from_embedding([1.0] * 192))
    assert "shared with nobody" in checks()["Own voice"].detail
    paths.config_file().write_text('[voice]\nsharing = ["!11111111"]')
    assert checks()["Own voice"] == Check(
        "Own voice", Result.OK, "recorded and shared with 1 node(s)"
    )
    paths.own_profile_file().write_bytes(b"damaged")
    assert checks()["Own voice"].result is Result.FAILED


def test_incompatible_library(monkeypatch: pytest.MonkeyPatch) -> None:
    class Function:
        def __call__(self) -> int:
            return 0

    old = SimpleNamespace(lv_tts_abi_version=Function())
    monkeypatch.setattr(synthesis.ctypes, "CDLL", lambda name: old)
    assert "ABI version 0, this package needs 1" in checks()["Speech library"].detail
    monkeypatch.setattr(synthesis.ctypes, "CDLL", lambda name: SimpleNamespace())
    synthesis.load_library.cache_clear()
    assert "not a compatible speech library" in checks()["Speech library"].detail
