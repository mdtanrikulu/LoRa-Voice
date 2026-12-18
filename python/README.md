# LoRa-Voice for Python

Talk over [Meshtastic](https://meshtastic.org) radios without internet. Your speech is
transcribed on your computer and sent as text. The receiver speaks it again, in your
voice if you allow that, and everyone else on the mesh can simply read it.

This package is a command, `lora-voice`, and a typed library. It is also the reference
implementation of the [LoRa-Voice protocol](../core/protocol.md).

- [Installation](#installation)
- [First steps](#first-steps)
- [Commands](#commands)
- [Configuration](#configuration)
- [Privacy](#privacy)
- [Use as a library](#use-as-a-library)
- [Troubleshooting](#troubleshooting)
- [Development](#development)

## Installation

You need

- Linux or macOS with Python 3.10 or newer,
- about 1 GB of disk space for the models and 1.5 GB of free memory,
- a Meshtastic device that is set up and connected by USB, network or Bluetooth,
- a microphone and a loudspeaker, better a headset.

Commands below are run from the root of the repository.

**1. Build the speech library.** This takes a C++ compiler, CMake 3.22 and Git.

```bash
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
export LORAVOICE_TTS_LIBRARY="$PWD/build/libloravoice_tts.so"   # .dylib on macOS
```

Put the last line into your shell profile to keep it. With GCC 12 on ARM, add
`-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16` to the first command. See
[native/README.md](../native/README.md) for all options.

**2. Install the package.**

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install ./python
```

On Debian, Ubuntu and Raspberry Pi OS, audio also needs `sudo apt install libportaudio2`.

**3. Download the models.** This is the only step that uses the internet.

```bash
lora-voice models download
```

**4. Check everything.** Each problem comes with a suggestion.

```bash
lora-voice doctor
```

## First steps

Hear how it sounds, without a radio:

```bash
lora-voice say "The bridge is open again."
lora-voice say "The bridge is open again." -o bridge.wav
```

Start talking. Pause after a sentence to send it.

```bash
lora-voice run
```

Others hear a neutral voice until you record yours and choose who may have it:

```bash
lora-voice voice record
lora-voice say --voice mine "This is how others will hear me."
```

Then add this to the [configuration file](#configuration) and restart `lora-voice run`:

```toml
[voice]
sharing = ["!a1b2c3d4"]   # or "everyone"
```

When a node hears you for the first time, it asks for your voice and gets a single packet of
112 bytes. Your first message may wait up to ten seconds for it.

## Commands

| Command | What it does |
|---|---|
| `lora-voice run` | transcribe and send what you say, show and speak what others send |
| `lora-voice run --no-listen` | only receive |
| `lora-voice run --no-speak` | only display messages, for example without a loudspeaker |
| `lora-voice send TEXT` | send a text message |
| `lora-voice say TEXT` | speak a text here, without a radio |
| `lora-voice voice record` | record your voice |
| `lora-voice voice import FILE` | use a recording: WAV, FLAC, Ogg or MP3 with one person speaking |
| `lora-voice voice show` | show your profile and who gets it |
| `lora-voice voice delete` | delete your profile |
| `lora-voice models download` | download what is missing, continuing interrupted downloads |
| `lora-voice models verify` | compare all model files with their checksums |
| `lora-voice models path` | print where the models are |
| `lora-voice doctor` | check the installation |

`lora-voice COMMAND --help` lists the options. These are the important ones:

| Option | Commands | Meaning |
|---|---|---|
| `--connection serial\|tcp\|ble` | `run`, `send` | how the device is connected |
| `--address ADDRESS` | `run`, `send` | serial port, `HOST[:PORT]` or Bluetooth name |
| `--channel N` | `run`, `send` | index of the Meshtastic channel |
| `--to NODE` | `run`, `send` | send to one node, such as `!a1b2c3d4`, instead of everyone |
| `--language CODE` | `run`, `say`, `models` | language that is spoken |
| `--voice neutral\|mine\|FILE` | `say` | a built-in voice, yours, or that of a recording |
| `-o FILE` | `say` | write a WAV file instead of playing |
| `--i-have-consent` | `say`, `voice` | confirm consent without being asked, for scripts |
| `--config FILE` | all | use another configuration file |
| `-v`, `-vv` | all | log what happens; `-vv` logs more details |

Exit codes: 0 success, 1 failure, 2 wrong usage or configuration, 130 interrupted with Ctrl+C.

## Configuration

Every setting has a default, so the file is optional. `lora-voice doctor` prints where it is
expected: `~/.config/lora-voice/config.toml` on Linux and
`~/Library/Application Support/lora-voice/config.toml` on macOS. Options on the command line
take precedence. Changes take effect at the next start.

```toml
language = "en"              # two-letter code

[radio]
connection = "serial"        # "serial", "tcp" or "ble"
address = ""                 # port, host[:port] or Bluetooth name; empty finds the only device
channel = 0                  # index of the Meshtastic channel, 0 to 7
destination = "broadcast"    # or a node such as "!a1b2c3d4"

[listen]
enabled = true
model = ""                   # Moonshine model; empty chooses the small streaming one
device = ""                  # part of a microphone's name; empty is the system default

[speak]
enabled = true
device = ""                  # part of a loudspeaker's name
threads = 0                  # CPU threads for speech; 0 lets the engine choose

[voice]
sharing = "nobody"           # "nobody", "everyone" or a list such as ["!a1b2c3d4"]

[models]
directory = "/srv/models"    # absent: a directory of your user account
```

| Environment variable | Meaning |
|---|---|
| `LORAVOICE_TTS_LIBRARY` | the native speech library. Otherwise it is looked for inside the package, then in the system's library directories. |
| `LORAVOICE_CONFIG` | the configuration file |
| `LORAVOICE_MODELS_DIR` | the models directory, unless the configuration names one |
| `LORAVOICE_DATA_DIR` | where your voice profile and, by default, the models are kept |

### Languages

Speech recognition is available for
Arabic (`ar`), Chinese (`zh`), English (`en`), German (`de`), Japanese (`ja`), Korean (`ko`),
Spanish (`es`), Tagalog (`tl`), Ukrainian (`uk`) and Vietnamese (`vi`). For other languages use
`--no-listen`; numbers and abbreviations are spelled out in 43 languages. Run
`lora-voice models download --language CODE` after choosing a language.

English and the models with "streaming" in their name are under the MIT license. Where only
other models exist, as for Korean and Ukrainian, the Moonshine Community License applies, which
forbids commercial use. `models download` prints the license.

## Privacy

- Audio never leaves your computer. Text is sent to the channel or node you chose.
- A voice profile is biometric data: whoever has it can make a computer speak in that voice.
  Only record yourself or people who agreed.
- Sharing is off until you turn it on. Your profile goes only to nodes that ask for it and that
  you allow.
- Only the profile is stored, in a file that only your account can read. Recordings are never
  kept. Profiles of other nodes stay in memory and are gone when the program ends.
- Deleting your profile or turning off sharing cannot force others to forget it. Nodes that
  follow the protocol drop it when they next ask, about a day later, or after a week without an
  answer.
- On Meshtastic's default channel everyone can read along, and node numbers can be forged. **A
  familiar voice does not prove who sent a message.**

The log contains neither message texts nor profiles nor keys, also not with `-vv`.

## Use as a library

`lora_voice.protocol` uses only the standard library and does no input or output. It is meant
to be read next to the specification.

```python
from lora_voice.protocol import ProfileSession, VoiceProfile, parse_packet, split_text

profile = VoiceProfile.from_embedding([0.1] * 192)
assert parse_packet(profile.encode()) == profile
assert len(profile.encode()) == 112

session = ProfileSession(local_node=0x22, model_id=1)
effects = session.on_text(sender=0x11, now=0.0, jitter=1.0)
print(effects.sends)  # the request for the sender's voice, to be sent at 1.0

print(split_text("A long speech. " * 30))
```

Speech without a radio:

```python
from pathlib import Path

import numpy as np

from lora_voice import paths
from lora_voice.audio import write_wav
from lora_voice.models import ModelStore
from lora_voice.speech.synthesis import SpeechEngine

store = ModelStore(paths.models_directory())
with SpeechEngine(store.path("backbone"), store.path("decoder")) as engine:
    voice = store.model.neutral_voice.embedding()
    chunks = list(engine.stream("Hello from Python.", voice))
write_wav(Path("hello.wav"), np.concatenate(chunks), engine.sample_rate)
```

Clean text that comes from others with `lora_voice.speech.text.SpeechText` before you pass it
to the engine, which gives some characters a special meaning.

`lora_voice.app.Application` runs a complete node. Radio, voice, loudspeaker, recogniser and
microphone are passed in, so each can be replaced; [tests/test_app.py](tests/test_app.py) runs
two nodes without any hardware.

| Module | Contents |
|---|---|
| `lora_voice.protocol` | packets, splitting of text, profile exchange |
| `lora_voice.radio` | Meshtastic devices: connecting, reconnecting, filtering |
| `lora_voice.speech` | recognition, synthesis, half duplex, sound cards |
| `lora_voice.node` | what a node does with messages, packets and transcripts |
| `lora_voice.app` | a node with its threads and real devices |
| `lora_voice.models` | model registry, downloads and checksums |

## Troubleshooting

Start with `lora-voice doctor`, then try `lora-voice run -v`.

**No permission to open the serial port.** On Linux run `sudo usermod -aG dialout $USER` and log
in again. Close other programs that use the device, such as the Meshtastic web client.

**Others always hear a neutral voice.** Check `lora-voice voice show`. The other node must be
able to exchange direct messages with yours: newer Meshtastic firmware refuses them until the
nodes know each other's public keys, which can take a while after they first meet. Unanswered
requests are repeated after 5 minutes, 15 minutes and then daily, and only when you speak.

**A direct message with `--to` does not arrive.** The reason is often the same missing key. The
radio accepts the message and drops it later, so `Sent` means that the radio has it, not that
it arrived.

**Two computers in one room talk to each other.** While a computer speaks, it ignores its own
microphone, but it cannot know when another one is speaking. Use headsets, or start one of them
with `--no-listen`.

**Speech starts late or sounds choppy.** Playback begins as soon as the rest can be generated in
time, so a slow computer pauses before it speaks. If that is too slow, use `--no-speak`.

**Speech takes minutes or never starts.** The engine becomes extremely slow when it uses as many
threads as there are cores and other programs need some of them. Set `threads = 2` under
`[speak]`. Creating a voice profile always uses several threads, so close busy programs first.

**The microphone was unplugged.** `lora-voice run` says so and opens it again once it is back.
That can take until the messages that are being spoken have ended.

**The program takes some seconds to stop.** Speech that is being prepared can only be cancelled
when the engine delivers its next piece of audio.

**The wrong microphone is used.** `lora-voice doctor` lists the devices. Set part of the name as
`device` under `[listen]` or `[speak]`.

**Download interrupted.** Run `lora-voice models download` again; it continues where it stopped.

## Development

```bash
cd python
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
mypy
```

The tests need no radio, sound card or network. Those marked `models` use the real speech models
and are skipped unless both of these are set:

```bash
export LORAVOICE_TTS_LIBRARY=/path/to/libloravoice_tts.so
export LORAVOICE_MODELS_DIR="$(lora-voice models path)"
pytest -m models
```

`lora_voice/data/models.json` is a copy of [`../core/models.json`](../core/models.json); a test
fails when they differ.

## License

GPL-3.0-or-later, see [LICENSE](LICENSE). The Meshtastic library this package depends on is
GPL-3.0-only. Models have their own licenses, which `lora-voice models download` prints.
