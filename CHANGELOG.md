# Changelog

This project follows [Semantic Versioning](https://semver.org). The major version
equals the version of the [protocol](core/protocol.md). The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

Version 2 is a new start and does not interoperate with earlier code.

### Added

- Protocol version 2: a voice fits in a single 208-byte packet, sent only on request.
- A normative specification with byte-exact test vectors, session scenarios, JSON
  Schemas and a registry of voice models with pinned checksums.
- `native/`: a C library for speech synthesis and speaker encoding, shared by all
  platforms.
- Voice sharing settings: nobody (the default), everyone, or chosen nodes.
- Half-duplex operation, so that devices do not transcribe their own loudspeaker.
- A limit for the values in voice profiles, because extreme ones crashed the engine.
- `demo/`: a web page with two simulated radios and voices from the real speech engine.
  Packets wait half way, so that their size and time on air can be read.
- `demo/spec/`: the specification as a web page, with a packet inspector, an airtime
  calculator, a timeline of requests and a text splitter.
- Architecture notes, design decisions, an evaluation and a field test checklist.

### Changed

- Speech synthesis uses ZONOS3-Mini instead of Fish Speech.
- Speech recognition uses Moonshine's streaming models through its official libraries.
- The Android app talks to the radio through the official Meshtastic SDK.
- The project is licensed under GPL-3.0-or-later, and `core/` under Apache-2.0.

### Removed

- The chunked voice transfer of protocol version 1, the Fish Speech and llama.cpp
  integrations, and the hand-written Bluetooth and Protocol Buffers code.

[Unreleased]: https://github.com/mdtanrikulu/LoRa-Voice/commits/main
