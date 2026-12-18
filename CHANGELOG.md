# Changelog

This project follows [Semantic Versioning](https://semver.org). The major version
equals the version of the [protocol](core/protocol.md). The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

Version 2 is a new start and does not interoperate with earlier code.

### Added

- Protocol version 2: a voice fits in a single 112-byte packet, sent only on request.
- A normative specification with byte-exact test vectors, session scenarios, JSON
  Schemas and a registry of voice models with pinned checksums.
- `native/`: a C library for speech synthesis and speaker encoding, shared by all
  platforms.
- Smaller versions of two model files, 867 MB in all instead of 1161 MB, and the tool
  `shrink_model` that makes them. They need a third less memory and computing.
- Voice sharing settings: nobody (the default), everyone, or chosen nodes.
- Half-duplex operation, so that devices do not transcribe their own loudspeaker.
- A limit for the values in voice profiles, because extreme ones crashed the engine.
- A pause of 2.5 seconds between two texts. Firmware since 2.7 drops faster ones, so that
  only the first part of a long message arrived.
- `python/`: an implementation for computers, with the command `lora-voice`.
- `android/`: an app that talks to the radio through the official Meshtastic SDK. It
  guides through finding the radio, getting the models and recording a voice, and then
  works like a walkie-talkie: the microphone is on while the talk button is held, or
  after it is locked. It looks like the website, by day and by night. It lists the
  radios that the user's radio has heard, and any of them can be talked to alone, with
  direct messages that the radio encrypts.
- `demo/`: a web page with two simulated radios and voices from the real speech engine.
  Packets wait half way, so that their size and time on air can be read.
- `demo/spec/`: the specification as a web page, with a packet inspector, an airtime
  calculator, a timeline of requests and a text splitter.
- Architecture notes, design decisions, an evaluation and a field test checklist.

### Changed

- Speech synthesis uses ZONOS3-Mini instead of VALL-E X.
- Speech recognition uses Moonshine's streaming models instead of Faster-Whisper.
- The project is licensed under GPL-3.0-or-later, and `core/` under Apache-2.0.

### Removed

- The prototype `main.py` with its VALL-E X and Faster-Whisper integrations.

[Unreleased]: https://github.com/mdtanrikulu/LoRa-Voice/commits/main
