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
- `ios/core/`: the protocol in Swift, which passes the test files of the specification;
  the conversation with a Meshtastic radio, tested with messages from Meshtastic's own
  library; and the node that connects ear, mouth and radio, which passes the tests of
  the Kotlin node. A station runs radio and node together, so that an app only adds
  Bluetooth, sound and screens, and a model says what the screens show.
- `ios/app/`: the iPhone app, as a project for Xcode, in the design of the Android app:
  the welcome, the search for the radio, the conversation with the talk button, the
  people and the settings, by day and by night. It connects to a radio over Bluetooth
  and sends and shows text messages, to everyone or to one radio alone. It builds with
  Xcode; nothing has run on an iPhone.
- The iPhone app listens: what the user says while they hold or lock the talk button is
  recognised on the phone with Moonshine's Swift package and sent as text. The models
  are those of the Android app, downloaded and checked in a step of the setup and in
  the settings, for the language that the user speaks. It builds with Xcode; that it
  hears and downloads has not been confirmed.
- The iPhone app speaks: messages are spoken in the voice of their sender or in the
  neutral one, with the engine of `native/`, whose model is downloaded or chosen from
  files. The user can record a voice of their own, hear it, and choose who may have it.
  It goes on without its screen while it listens or speaks. It needs iOS 16.4, and an
  iPhone 11 or newer to speak. It builds with Xcode and was run from it on a Mac;
  nothing has run on an iPhone.
- `native/Package.swift`: the engine and the C library as a Swift package for Xcode,
  with `LoRaVoiceSpeech` for Swift on top. `native/tools/fetch_engine.py` fetches the
  sources of the engine for it. Built and tested on Linux.

### Changed

- Speech synthesis uses ZONOS3-Mini instead of VALL-E X.
- Speech recognition uses Moonshine's streaming models instead of Faster-Whisper.
- The project is licensed under GPL-3.0-or-later, and `core/` under Apache-2.0.

### Removed

- The prototype `main.py` with its VALL-E X and Faster-Whisper integrations.

[Unreleased]: https://github.com/mdtanrikulu/LoRa-Voice/commits/main
