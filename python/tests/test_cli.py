from __future__ import annotations

import io
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Generator, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from meshtastic_device import ANN, BOB, PRIVATE_KEY, SimulatedDevice, mesh_packet

from lora_voice import __version__, paths
from lora_voice.audio import Recording, Samples, read_audio, write_wav
from lora_voice.cli import main
from lora_voice.models import ModelStore, default_model
from lora_voice.profiles import load_profile, save_profile
from lora_voice.protocol import BROADCAST, TEXT_PORT, VoiceProfile
from lora_voice.speech import listening, synthesis

PROFILE = VoiceProfile.from_embedding([0.5] * 192)
WAIT = 30


@pytest.fixture
def device() -> Iterator[SimulatedDevice]:
    device = SimulatedDevice()
    yield device
    device.close()


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[str, tuple[float, ...]]]:
    """Replaces the speech engine and returns what it was asked to say."""
    calls: list[tuple[str, tuple[float, ...]]] = []

    class FakeEngine:
        sample_rate = 1000

        def __init__(self, *_: object, **__: object) -> None:
            pass

        def __enter__(self) -> FakeEngine:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def stream(self, text: str, embedding: Sequence[float]) -> Generator[Samples, None, None]:
            calls.append((text, tuple(embedding)))
            yield np.full(1500, 0.5, np.float32)

    def embed(encoder: Path, recording: Recording) -> tuple[float, ...]:
        assert recording.sample_rate in (16_000, 44_100)
        return (0.5,) * 192

    monkeypatch.setattr(synthesis, "SpeechEngine", FakeEngine)
    monkeypatch.setattr(synthesis, "embed_speaker", embed)
    monkeypatch.setattr(ModelStore, "path", lambda self, role: tmp_path / role)
    return calls


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    path = tmp_path / "me.wav"
    time = np.arange(12 * 8000) / 8000
    write_wav(path, (0.3 * np.sin(1000 * time)).astype(np.float32), 8000)
    return path


def test_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    for argument, expected in (("--version", __version__), ("--help", "doctor")):
        with pytest.raises(SystemExit) as caught:
            main([argument])
        assert caught.value.code == 0
        assert expected in capsys.readouterr().out


def test_help_of_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    commands = ("run", "say", "send", "voice record", "voice import", "voice show", "voice delete",
                "models download", "models verify", "models path", "doctor")  # fmt: skip
    for command in commands:
        with pytest.raises(SystemExit) as caught:
            main([*command.split(), "--help"])
        assert caught.value.code == 0
    assert "usage" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments", [[], ["fly"], ["voice"], ["voice", "record", "--seconds", "2"]]
)
def test_wrong_usage(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(arguments)
    assert caught.value.code == 2


def test_errors_are_printed_without_a_traceback(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["say", "hello", "-o", "unused.wav"]) == 1
    errors = capsys.readouterr().err
    assert errors.startswith("error: the voice model file")
    assert "lora-voice models download" in errors
    assert "Traceback" not in errors


def test_configuration_errors_have_their_own_exit_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["run", "--channel", "9"]) == 2
    assert "radio.channel must be a number from 0 to 7" in capsys.readouterr().err
    assert main(["run", "--config", "/absent.toml"]) == 2
    assert main(["run", "--language", "tlh"]) == 2
    paths.config_file().write_text("[voice]\nsharing = 1")
    assert main(["voice", "show"]) == 2


def test_say_writes_a_file(
    engine: list[Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out.wav"
    assert main(["say", "Bring 2", "-o", str(output)]) == 0
    assert engine == [("Bring two", default_model().neutral_voice.embedding())]
    samples, rate = read_audio(output)
    assert (len(samples), rate) == (1500, 1000)
    assert "1.5 s" in capsys.readouterr().out


def test_say_uses_the_language(engine: list[Any], tmp_path: Path) -> None:
    assert main(["say", "2 Uhr", "--language", "de", "-o", str(tmp_path / "out.wav")]) == 0
    assert engine[0][0] == "zwei uhr"


def test_say_in_chosen_voices(engine: list[Any], tmp_path: Path, recording: Path) -> None:
    say = ["say", "Hi", "-o", str(tmp_path / "out.wav"), "--voice"]
    assert main([*say, "mine"]) == 1
    save_profile(paths.own_profile_file(), PROFILE)
    assert main([*say, "mine"]) == 0
    assert main([*say, str(paths.own_profile_file())]) == 0
    assert main([*say, str(recording), "--i-have-consent"]) == 0
    assert [voice for _, voice in engine] == [PROFILE.embedding()] * 3
    assert main([*say, str(tmp_path / "absent.wav")]) == 1


def test_say_refuses_text_without_words(engine: list[Any]) -> None:
    assert main(["say", "...", "-o", "unused.wav"]) == 2


def test_say_on_a_computer_without_portaudio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "sounddevice.py").write_text("raise OSError('PortAudio library not found')")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    assert main(["say", "hello"]) == 1
    errors = capsys.readouterr().err
    assert "PortAudio library not found" in errors
    assert "apt install libportaudio2" in errors


def test_import_requires_consent(
    engine: list[Any],
    recording: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    command = ["voice", "import", str(recording)]
    monkeypatch.setattr(sys, "stdin", io.StringIO("yes\n"))
    assert main(command) == 1, "input that is not from a person does not count"
    assert "--i-have-consent" in capsys.readouterr().err

    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", Terminal("no\n"))
    assert main(command) == 1
    assert load_profile(paths.own_profile_file()) is None
    monkeypatch.setattr(sys, "stdin", Terminal("yes\n"))
    assert main(command) == 0
    assert load_profile(paths.own_profile_file()) == PROFILE


def test_voice_is_imported_shown_and_deleted(
    engine: list[Any], recording: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["voice", "show"]) == 1
    assert main(["voice", "import", str(recording), "--i-have-consent"]) == 0
    assert "shared with: nobody" in capsys.readouterr().out
    paths.config_file().write_text('[voice]\nsharing = ["!a1b2c3d4"]')
    assert main(["voice", "show"]) == 0
    output = capsys.readouterr().out
    assert f"{PROFILE.profile_id:08x}" in output
    assert "zonos3-mini" in output
    assert "!a1b2c3d4" in output
    assert main(["voice", "delete"]) == 0
    assert not paths.own_profile_file().exists()
    assert main(["voice", "delete"]) == 0
    assert "There was no voice profile" in capsys.readouterr().out


def test_voice_record(engine: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    def record(seconds: float, device: str, *, stop: threading.Event) -> tuple[Samples, int]:
        assert (seconds, device) == (20, "USB")
        os.kill(os.getpid(), signal.SIGINT)
        assert stop.wait(5), "Ctrl+C ends the recording and not the program"
        return np.sin(np.arange(48_000 * 10) / 20).astype(np.float32), 48_000

    monkeypatch.setattr(listening, "record", record)
    paths.config_file().write_text('[listen]\ndevice = "USB"')
    assert main(["voice", "record", "--seconds", "20", "--i-have-consent"]) == 0
    assert load_profile(paths.own_profile_file()) == PROFILE


def test_send(device: SimulatedDevice, capsys: pytest.CaptureFixture[str]) -> None:
    radio = ["--connection", "tcp", "--address", device.address]
    assert main(["send", "Hello everyone", *radio]) == 0
    packet = device.sent.get(timeout=WAIT)
    assert (packet.to, packet.decoded.payload) == (BROADCAST, b"Hello everyone")
    assert main(["send", "word " * 80, "--to", "!22222222", *radio]) == 0
    assert "Sent 2 messages." in capsys.readouterr().out
    assert device.sent.get(timeout=WAIT).to == BOB
    assert main(["send", "  ", *radio]) == 2
    assert main(["send", "x", "--connection", "tcp", "--address", "127.0.0.1:1"]) == 1


def test_models_path(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv(paths.MODELS_VARIABLE, "/srv/models")
    assert main(["models", "path"]) == 0
    assert capsys.readouterr().out == "/srv/models\n"


def test_models_verify_names_what_is_missing(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["models", "verify"]) == 1
    errors = capsys.readouterr().err
    assert "backbone-ptq-out8.gguf" in errors
    assert "small-streaming/encoder.ort" in errors
    assert main(["models", "verify", "--no-listen"]) == 1
    assert "small-streaming" not in capsys.readouterr().err


def start(*arguments: str, **environment: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-m", "lora_voice", *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=os.environ | environment,
    )


@pytest.mark.skipif(os.name != "posix", reason="uses signals")
@pytest.mark.parametrize(("sent", "code"), [(signal.SIGINT, 130), (signal.SIGTERM, 0)])
def test_run_until_stopped(device: SimulatedDevice, sent: signal.Signals, code: int) -> None:
    process = start(
        "run", "--no-listen", "--no-speak", "--connection", "tcp", "--address", device.address
    )
    assert process.stdout
    try:
        assert "Connected as !0a0a0a0a." in process.stdout.readline() + process.stdout.readline()
        device.deliver(mesh_packet(ANN, b"Hello \x1b[2J", TEXT_PORT, to=BROADCAST))
        while "Hello" not in (line := process.stdout.readline()):
            assert line
        assert line.endswith("Ann !11111111: Hello [2J\n")
        process.send_signal(sent)
        _, errors = process.communicate(timeout=WAIT)
    finally:
        process.kill()
    assert process.returncode == code
    assert "Traceback" not in errors


def test_log_has_neither_keys_nor_messages(device: SimulatedDevice) -> None:
    """The library for the radio logs every packet and the private key of the device."""
    process = start("send", "Meet me at noon", "-vv", "--connection", "tcp",
                    "--address", device.address)  # fmt: skip
    _, errors = process.communicate(timeout=WAIT)
    assert process.returncode == 0
    assert "sent 15 bytes" in errors
    for secret in ("Meet me", "private_key", PRIVATE_KEY.decode()):
        assert secret not in errors


def test_characters_the_terminal_does_not_know(device: SimulatedDevice) -> None:
    process = start("run", "--no-listen", "--no-speak", "--connection", "tcp",
                    "--address", device.address, PYTHONIOENCODING="ascii")  # fmt: skip
    assert process.stdout
    watchdog = threading.Timer(WAIT, process.kill)
    watchdog.start()
    try:
        while "Connected" not in (line := process.stdout.readline()):
            assert line
        device.deliver(mesh_packet(ANN, "Zoë is here".encode(), TEXT_PORT, to=BROADCAST))
        while "is here" not in (line := process.stdout.readline()):
            assert line
        assert line.endswith("Ann !11111111: Zo? is here\n")
    finally:
        watchdog.cancel()
        process.kill()
        process.communicate()


def test_end_of_input_is_no_consent(
    recording: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    terminal = io.StringIO("")
    monkeypatch.setattr(terminal, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdin", terminal)
    assert main(["voice", "import", str(recording)]) == 1
    assert "nothing was stored" in capsys.readouterr().err


def test_profile_of_another_model_is_refused(
    engine: list[Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "other.lvp"
    save_profile(path, VoiceProfile(0x8000, PROFILE.scale, PROFILE.values))
    assert main(["say", "Hello", "--voice", str(path)]) == 1
    assert "another voice model" in capsys.readouterr().err
    assert engine == []


@pytest.mark.skipif(os.name != "posix", reason="uses pipes of a shell")
def test_reader_of_the_output_may_leave(device: SimulatedDevice) -> None:
    for arguments in (["doctor"], ["--help"], ["models", "path"]):
        process = start(*arguments)
        assert process.stdout
        process.stdout.close()
        process.stdout = None
        _, errors = process.communicate(timeout=WAIT)
        assert "Broken" not in errors
        assert "Traceback" not in errors
        assert process.returncode == 1

    process = start(
        "run", "--no-listen", "--no-speak", "--connection", "tcp", "--address", device.address
    )
    assert process.stdout
    for _ in range(2):
        process.stdout.readline()
    process.stdout.close()
    process.stdout = None
    device.deliver(mesh_packet(ANN, b"Hello", TEXT_PORT, to=BROADCAST))
    _, errors = process.communicate(timeout=WAIT)
    assert "Traceback" not in errors
    assert "Broken" not in errors
