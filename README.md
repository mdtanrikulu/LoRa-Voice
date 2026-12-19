# LoRa-Voice

**Voice communication over LoRa, powered by a neural codec language model (NCLM)**

Talk over [Meshtastic](https://meshtastic.org) radios, without internet or servers.

Your speech is transcribed on your own device and sent as an ordinary text message.
The receiver speaks it again, in your voice if you allow that. A voice fits into a
single packet of 112 bytes, which is sent once and only to those who ask for it.

```
 "The bridge is open."                              "The bridge is open."
        │                                                    ▲
   recognition            text, about 70 bytes          synthesis
    on device   ───────────────── LoRa ───────────────▶  on device
                                                             ▲
                  voice profile, 112 bytes, once ────────────┘
```

**[Try the demo](https://mdtanrikulu.github.io/LoRa-Voice/)**: two simulated radios in your browser exchange text and voices, and
you hear the result. **[Read the specification](https://mdtanrikulu.github.io/LoRa-Voice/spec/)** with figures to try out, if you want
to build your own.

People without LoRa-Voice can take part: they read and write normal Meshtastic
messages.

> **Status: not yet tested on real hardware.** The protocol is verified by two
> independent implementations and a third one written from the specification alone,
> and speech by tests with the real models. Radios, phones, microphones and
> loudspeakers have not been tried. If you have two radios, the
> [field test](docs/field-test.md) is the most useful thing you can contribute.

## Get started

| You have | Go to |
|---|---|
| Linux or macOS | [python/README.md](python/README.md) |
| An Android phone | [android/README.md](android/README.md) |
| Another platform, and want to implement the protocol | [core/README.md](core/README.md) |

Both programs need a Meshtastic radio that is already set up, and about 1 GB for
the models, which are downloaded once.

## What it does

- **Offline.** Recognition and synthesis run on the device. Only the model download
  uses the internet.
- **Little airtime.** A sentence is usually one packet. Nothing is sent on a timer.
- **Private by default.** Nobody gets your voice until you allow it, for everyone or
  for chosen nodes.
- **Hands-free.** Pause after a sentence to send it. The microphone is ignored while
  the device speaks, so it does not answer itself.
- **Specified.** The protocol has a normative specification, byte-exact test vectors
  and session scenarios that every implementation has to pass.

## What to expect

- Recognition makes mistakes, and they are spoken with full confidence. Do not rely
  on LoRa-Voice in an emergency.
- Two devices in one room can hear each other and repeat messages. Use headsets, or let
  only one of them listen.
- Tone, laughter and urgency are lost, because only text is sent.
- A familiar voice is not proof of who is speaking. Read
  [security and privacy](SECURITY.md) before you share yours.
- Synthesis needs a recent processor and about 1 GB of free memory. Weaker
  devices can still send, and show messages as text.

## Repository

| Directory | Contents |
|---|---|
| [`core/`](core/README.md) | protocol specification, test vectors, session scenarios, model registry |
| [`native/`](native/README.md) | C library for speech synthesis and voice profiles, used by both platforms |
| [`python/`](python/README.md) | command-line program and library, the reference implementation |
| [`android/`](android/README.md) | Android app |
| [`demo/`](demo/README.md) | web pages: a demo with simulated radios, and the specification with interactive figures |
| [`ios/`](ios/README.md) | iPhone app in Swift, built with Xcode, in the design of the Android app. So far it connects to the radio, hears what the user says and sends it as text, and shows messages; speaking and the user's own voice are still to come |
| [`docs/`](docs/architecture.md) | [architecture](docs/architecture.md), [decisions](docs/decisions/README.md), [voice evaluation](docs/evaluation.md), [field test](docs/field-test.md) |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [changelog](CHANGELOG.md). Please report
security and privacy problems [privately](SECURITY.md#reporting-a-problem).

## Licence

[GPL-3.0-or-later](LICENSE), except `core/`, which is [Apache-2.0](core/LICENSE) so
that anyone can implement the protocol. Models and libraries have their own licences,
listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Meshtastic is a registered trademark of Meshtastic LLC. This project is not affiliated
with it.
