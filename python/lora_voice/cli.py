"""The ``lora-voice`` command."""

from __future__ import annotations

import argparse
import io
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

from . import __version__, paths
from .config import Config, check, load_config
from .errors import (
    AudioError,
    ConfigError,
    LoraVoiceError,
    ModelError,
    ProfileError,
    RadioError,
    SynthesisError,
)
from .node import Message
from .nodes import format_node
from .protocol import BROADCAST, Sharing, VoiceProfile, split_text

EXIT_OK: Final = 0
EXIT_FAILURE: Final = 1
EXIT_USAGE: Final = 2
EXIT_INTERRUPTED: Final = 130

_ACK_SECONDS: Final = 2.0

_CONSENT: Final = (
    "A voice profile lets anyone who holds it make a computer speak in that voice.\n"
    "Only continue with your own voice, or with the consent of the person who speaks."
)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and return its exit code."""
    try:
        try:
            return _execute(argv)
        finally:
            sys.stdout.flush()
    except BrokenPipeError:
        _discard_output()
        return EXIT_FAILURE


def _discard_output() -> None:
    """Stop writing after the reader has gone, as in ``lora-voice doctor | head``.

    Python flushes the output once more when it exits, which would fail again.
    """
    os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def _accept_any_text() -> None:
    """Show characters the terminal cannot display as question marks.

    Other people write the messages. One odd character must not lose a whole message.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")


def _execute(argv: Sequence[str] | None) -> int:
    _accept_any_text()
    arguments = _parser().parse_args(argv)
    _set_up_logging(arguments.verbose)
    command: Callable[[argparse.Namespace], int] = arguments.command
    try:
        return command(arguments)
    except LoraVoiceError as error:
        print(f"error: {error}", file=sys.stderr)
        if error.hint:
            print(error.hint, file=sys.stderr)
        return EXIT_USAGE if isinstance(error, ConfigError) else EXIT_FAILURE
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return EXIT_INTERRUPTED


def _set_up_logging(verbosity: int) -> None:
    level = {0: logging.WARNING, 1: logging.INFO}.get(verbosity, logging.DEBUG)
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    # Both write whole packets into their log, at every level: voice profiles, messages,
    # channel keys and the private key of the radio. Nobody expects those in a bug report.
    logging.getLogger("meshtastic").setLevel(logging.CRITICAL)
    logging.getLogger("bleak").setLevel(logging.CRITICAL)


# --- run ---------------------------------------------------------------------


class _Console:
    """Shows messages in a terminal. Without one to write to, the program ends."""

    def __init__(self, stop: threading.Event) -> None:
        self._stop = stop

    def received(self, message: Message) -> None:
        name = f"{message.name} " if message.name else ""
        direct = " (direct)" if message.direct else ""
        self._print(f"{name}{format_node(message.sender)}{direct}: {message.text}")

    def sent(self, text: str) -> None:
        self._print(f"you: {text}")

    def notice(self, text: str) -> None:
        self._print(f"-- {text}")

    def _print(self, line: str) -> None:
        try:
            print(f"{time.strftime('%H:%M')} {line}", flush=True)
        except BrokenPipeError:
            _discard_output()
            self._stop.set()


def _run(arguments: argparse.Namespace) -> int:
    from .app import Application

    config = _config(arguments)
    if config.listen.enabled or config.speak.enabled:
        print("Loading speech models...", flush=True)
    stop = threading.Event()
    application = Application.from_config(config, _Console(stop))
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with application:
        print(_summary(config), flush=True)
        # A wait without timeout cannot be interrupted on Windows.
        while not stop.wait(1.0):
            pass
    return EXIT_OK


def _summary(config: Config) -> str:
    activities = []
    if config.listen.enabled:
        recipient = (
            "everyone on the channel"
            if config.radio.destination == BROADCAST
            else format_node(config.radio.destination)
        )
        activities.append(f"What you say is sent to {recipient}.")
    activities.append(
        "Messages are spoken." if config.speak.enabled else "Messages are only displayed."
    )
    return " ".join([*activities, "Press Ctrl+C to stop."])


# --- say and send ------------------------------------------------------------


def _say(arguments: argparse.Namespace) -> int:
    import numpy as np

    from .audio import write_wav
    from .models import ModelStore
    from .speech.halfduplex import HalfDuplexGate
    from .speech.playback import SoundCardPlayer
    from .speech.speaker import Speaker
    from .speech.synthesis import SpeechEngine
    from .speech.text import SpeechText

    config = _config(arguments)
    store = ModelStore(config.models.directory)
    profile = _voice_argument(arguments, store)
    words = SpeechText(config.language).prepare(arguments.text)
    if not words:
        raise ConfigError("there is nothing to say in this text")
    player = None if arguments.output else SoundCardPlayer(config.speak.device)
    with SpeechEngine(
        store.path("backbone"), store.path("decoder"), threads=config.speak.threads
    ) as engine:
        if player is None:
            chunks = list(engine.stream(words, profile.embedding()))
            if not chunks:
                raise SynthesisError("the speech engine produced no audio")
            samples = np.concatenate(chunks)
            write_wav(arguments.output, samples, engine.sample_rate)
            print(f"Wrote {arguments.output} ({len(samples) / engine.sample_rate:.1f} s).")
        else:
            Speaker(
                engine,
                player,
                HalfDuplexGate(time.monotonic),
                language=config.language,
                neutral=store.model.neutral_voice,
                clock=time.monotonic,
            ).say(arguments.text, profile)
    return EXIT_OK


def _voice_argument(arguments: argparse.Namespace, store: Any) -> VoiceProfile:
    """Resolve ``--voice``: neutral, mine, a profile file or a recording."""
    from .profiles import load_profile

    if arguments.voice == "neutral":
        neutral: VoiceProfile = store.model.neutral_voice
        return neutral
    if arguments.voice == "mine":
        return _require_own_profile()
    path = Path(arguments.voice)
    try:
        profile = load_profile(path)
    except ProfileError:
        return _profile_from_file(path, store, arguments.i_have_consent)
    if profile is None:
        raise AudioError(f"there is no file {path}")
    if profile.model_id != store.model.id:
        raise ProfileError(f"{path} is a profile of another voice model")
    return profile


def _send(arguments: argparse.Namespace) -> int:
    from .radio import MeshtasticRadio

    config = _config(arguments)
    try:
        messages = split_text(arguments.text)
    except ValueError as error:
        raise ConfigError(f"cannot send this: {error}") from None
    if not messages:
        raise ConfigError("there is nothing to send")
    radio = MeshtasticRadio(config.radio)
    connected = _SendOnly()
    radio.open(connected)
    try:
        for message in messages:
            radio.send_text(message, config.radio.destination)
        # The device takes a moment to accept what was written to it.
        if connected.lost.wait(_ACK_SECONDS):
            raise RadioError("the connection was lost while sending")
    finally:
        radio.close()
    print(f"Sent {len(messages)} message{'s' if len(messages) > 1 else ''}.")
    return EXIT_OK


class _SendOnly:
    """Ignores everything that arrives."""

    def __init__(self) -> None:
        self.lost = threading.Event()

    def on_connected(self, local_node: int) -> None:
        pass

    def on_disconnected(self) -> None:
        self.lost.set()

    def on_text(self, sender: int, to: int, text: str) -> None:
        pass

    def on_packet(self, sender: int, to: int, payload: bytes) -> None:
        pass


# --- voice -------------------------------------------------------------------


def _voice_record(arguments: argparse.Namespace) -> int:
    from .models import ModelStore
    from .speech.listening import record

    config = _config(arguments)
    store = ModelStore(config.models.directory)
    store.path("speaker-encoder")
    _require_consent(arguments.i_have_consent)
    print(
        f"Speak naturally for {arguments.seconds} seconds, for example by reading something "
        "aloud.\nRecording. Press Ctrl+C to stop early."
    )
    stop = threading.Event()
    previous = signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        samples, rate = record(arguments.seconds, config.listen.device, stop=stop)
    finally:
        signal.signal(signal.SIGINT, previous)
    return _store_voice(_embed(samples, rate, store), config)


def _voice_import(arguments: argparse.Namespace) -> int:
    from .models import ModelStore

    config = _config(arguments)
    store = ModelStore(config.models.directory)
    profile = _profile_from_file(arguments.file, store, arguments.i_have_consent)
    return _store_voice(profile, config)


def _voice_show(arguments: argparse.Namespace) -> int:
    from .models import registry

    config = _config(arguments)
    profile = _require_own_profile()
    model = registry().get(profile.model_id)
    created = time.strftime("%Y-%m-%d %H:%M", time.localtime(_own_file().stat().st_mtime))
    print(f"Profile:     {profile.profile_id:08x}")
    print(f"Voice model: {model.name if model else f'{profile.model_id:#06x}'}")
    print(f"Created:     {created}")
    print(f"Shared with: {_sharing_text(config.voice.sharing)}")
    print(f"File:        {_own_file()}")
    return EXIT_OK


def _voice_delete(_arguments: argparse.Namespace) -> int:
    from .profiles import delete_profile

    if not delete_profile(_own_file()):
        print("There was no voice profile.")
        return EXIT_OK
    print(
        "Deleted. Nodes that already have your voice keep it until they ask for it again,\n"
        "about once a day, or for a week if they get no answer."
    )
    return EXIT_OK


def _own_file() -> Path:
    return paths.own_profile_file()


def _require_own_profile() -> VoiceProfile:
    from .profiles import load_profile

    profile = load_profile(_own_file())
    if profile is None:
        raise ProfileError("you have not recorded your voice", "Run 'lora-voice voice record'.")
    return profile


def _profile_from_file(path: Path, store: Any, has_consent: bool) -> VoiceProfile:
    from .audio import read_audio

    samples, rate = read_audio(path)
    _require_consent(has_consent)
    return _embed(samples, rate, store)


def _embed(samples: Any, rate: int, store: Any) -> VoiceProfile:
    from .audio import prepare_recording
    from .protocol import UnencodableEmbeddingError
    from .speech.synthesis import embed_speaker

    recording = prepare_recording(samples, rate)
    for warning in recording.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    try:
        return VoiceProfile.from_embedding(
            embed_speaker(store.path("speaker-encoder"), recording), store.model.id
        )
    except UnencodableEmbeddingError as error:
        raise ProfileError(
            f"this recording gives no usable profile: {error}", "Record again."
        ) from error


def _store_voice(profile: VoiceProfile, config: Config) -> int:
    from .profiles import save_profile

    save_profile(_own_file(), profile)
    print(f"Saved voice profile {profile.profile_id:08x}. The recording was not kept.")
    print("Listen to it with: lora-voice say --voice mine 'This is my voice.'")
    print(f"It is shared with: {_sharing_text(config.voice.sharing)}.")
    return EXIT_OK


def _sharing_text(sharing: Sharing) -> str:
    if isinstance(sharing, str):
        return sharing
    return ", ".join(map(format_node, sorted(sharing)))


def _require_consent(given: bool) -> None:
    if given:
        return
    print(_CONSENT)
    if not sys.stdin.isatty():
        raise ProfileError("consent has not been confirmed", "Confirm it with --i-have-consent.")
    try:
        answer = input("Type 'yes' to continue: ")
    except EOFError:
        answer = ""
    if answer.strip().lower() != "yes":
        raise ProfileError("cancelled, nothing was stored")


# --- models ------------------------------------------------------------------


def _models_download(arguments: argparse.Namespace) -> int:
    from .models import ModelStore

    config = _config(arguments)
    store = ModelStore(config.models.directory)
    progress = _Progress()
    print(f"Voice model {store.model.name}, license {store.model.license}")
    store.download(progress)
    progress.end()
    if config.listen.enabled:
        from .speech.recognition import find_model

        model = find_model(config.language, config.listen.model)
        license_name = (
            "Moonshine Community License, which forbids commercial use"
            if model.is_non_commercial
            else "MIT"
        )
        print(f"Recognition model {model.name} ({model.language}), license {license_name}")
        model.download(config.models.directory, lambda name, done: progress(name, done, 1))
        progress.end()
    print(f"All models are in {config.models.directory}")
    return EXIT_OK


def _models_verify(arguments: argparse.Namespace) -> int:
    from .models import ModelStore
    from .speech.recognition import find_model

    config = _config(arguments)
    store = ModelStore(config.models.directory)
    progress = _Progress()
    bad = [file.name for file in store.damaged_files(progress)]
    progress.end()
    if config.listen.enabled:
        model = find_model(config.language, config.listen.model)
        bad += [f"{model.name}/{name}" for name in model.damaged_files(config.models.directory)]
    if bad:
        raise ModelError(
            f"missing or damaged: {', '.join(bad)}", "Run 'lora-voice models download'."
        )
    print(f"All models in {config.models.directory} are complete and undamaged.")
    return EXIT_OK


def _models_path(arguments: argparse.Namespace) -> int:
    print(_config(arguments).models.directory)
    return EXIT_OK


class _Progress:
    """A progress line, shown only in a terminal."""

    def __init__(self) -> None:
        self._shown = ""

    def __call__(self, name: str, done: float, total: float) -> None:
        line = f"  {name} {done / total:4.0%}"
        if line != self._shown and sys.stderr.isatty():
            print(f"\r\x1b[K{line}", end="", file=sys.stderr, flush=True)
            self._shown = line

    def end(self) -> None:
        if self._shown:
            print(file=sys.stderr)
            self._shown = ""


# --- doctor ------------------------------------------------------------------


def _doctor(arguments: argparse.Namespace) -> int:
    from .doctor import Result, run_checks

    failed = False
    for item in run_checks(arguments.config):
        print(f"[{item.result.value:^7}] {item.name}: {item.detail}", flush=True)
        if item.hint:
            print(f"          {item.hint}")
        failed |= item.result is Result.FAILED
    return EXIT_FAILURE if failed else EXIT_OK


# --- arguments ---------------------------------------------------------------

_OVERRIDES: Final = {
    "language": "language",
    "connection": "radio.connection",
    "address": "radio.address",
    "channel": "radio.channel",
    "to": "radio.destination",
}


def _config(arguments: argparse.Namespace) -> Config:
    """The configuration file with the command line on top."""
    config = load_config(arguments.config)
    for argument, setting in _OVERRIDES.items():
        value = getattr(arguments, argument, None)
        if value is None:
            continue
        value = check(setting, value)
        section, _, name = setting.rpartition(".")
        if section:
            value = replace(getattr(config, section), **{name: value})
        config = replace(config, **{section or name: value})
    if getattr(arguments, "no_listen", False):
        config = replace(config, listen=replace(config.listen, enabled=False))
    if getattr(arguments, "no_speak", False):
        config = replace(config, speak=replace(config.speak, enabled=False))
    return config


def _seconds(text: str) -> float:
    value = float(text)
    if not 3 <= value <= 60:
        raise argparse.ArgumentTypeError("must be from 3 to 60")
    return value


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="log what happens; -vv logs more details",
    )
    common.add_argument("--config", type=Path, metavar="FILE", help="use this configuration file")

    radio = argparse.ArgumentParser(add_help=False)
    group = radio.add_argument_group("radio")
    group.add_argument("--connection", choices=("serial", "tcp", "ble"))
    group.add_argument("--address", help="serial port, HOST[:PORT] or Bluetooth name")
    group.add_argument("--channel", type=int, metavar="N", help="channel index, 0 to 7")
    group.add_argument("--to", metavar="NODE", help="!a1b2c3d4, or 'broadcast'")

    language = argparse.ArgumentParser(add_help=False)
    language.add_argument("--language", metavar="CODE", help="two-letter code, such as en")

    consent = argparse.ArgumentParser(add_help=False)
    consent.add_argument(
        "--i-have-consent",
        action="store_true",
        help="confirm that the person who speaks agrees to this",
    )

    parser = argparse.ArgumentParser(
        prog="lora-voice",
        description="Voice messages over Meshtastic radios, offline, in the sender's own voice.",
    )
    parser.add_argument("--version", action="version", version=f"lora-voice {__version__}")
    commands = parser.add_subparsers(title="commands", required=True, metavar="COMMAND")

    def add(
        target: Any, name: str, command: Any, text: str, *parents: argparse.ArgumentParser
    ) -> argparse.ArgumentParser:
        result: argparse.ArgumentParser = target.add_parser(
            name, help=text, description=f"{text[0].upper()}{text[1:]}.", parents=[*parents, common]
        )
        result.set_defaults(command=command)
        return result

    run = add(commands, "run", _run, "talk and listen until stopped", radio, language)
    run.add_argument("--no-listen", action="store_true", help="do not use the microphone")
    run.add_argument("--no-speak", action="store_true", help="only display messages")

    say = add(commands, "say", _say, "speak a text here, without a radio", language, consent)
    say.add_argument("text")
    say.add_argument(
        "--voice",
        default="neutral",
        metavar="neutral|mine|FILE",
        help="a built-in voice (default), your own, a profile or a recording",
    )
    say.add_argument("-o", "--output", type=Path, metavar="FILE", help="write a WAV file instead")

    send = add(commands, "send", _send, "send a text message", radio)
    send.add_argument("text")

    def group_of(name: str, text: str) -> Any:
        return commands.add_parser(name, help=text, description=f"{text}.").add_subparsers(
            title="commands", required=True, metavar="COMMAND"
        )

    voice = group_of("voice", "manage your own voice profile")
    record = add(voice, "record", _voice_record, "record your voice", consent)
    record.add_argument(
        "--seconds", type=_seconds, default=30, help="length, 3 to 60 (default: 30)"
    )
    importing = add(voice, "import", _voice_import, "use an existing recording", consent)
    importing.add_argument("file", type=Path, help="10 to 60 seconds of one person speaking")
    add(voice, "show", _voice_show, "show the profile and who gets it")
    add(voice, "delete", _voice_delete, "delete the profile")

    models = group_of("models", "manage model files")
    add(
        models, "download", _models_download, "download all models, the only online step", language
    ).add_argument("--no-listen", action="store_true", help="leave out speech recognition")
    add(
        models, "verify", _models_verify, "check the contents of all model files", language
    ).add_argument("--no-listen", action="store_true", help="leave out speech recognition")
    add(models, "path", _models_path, "print the models directory")

    add(commands, "doctor", _doctor, "check the installation and say how to fix it")
    return parser
