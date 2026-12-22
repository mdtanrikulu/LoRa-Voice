# Architecture

LoRa-Voice turns speech into text, sends the text over a Meshtastic radio, and turns
it back into speech in the sender's voice. This page explains how the parts fit
together. What happens on the radio is defined in the
[protocol specification](../core/protocol.md); why things are the way they are is in
the [design decisions](decisions/README.md).

## Parts

```
                     core/   specification, test vectors, model registry
                       │     (implemented and tested by every platform)
         ┌─────────────┼───────────────────────────┐
     python/        android/                      ios/
     command-line   app with a                    app, built
     app, library   foreground service            with Xcode
         │ ctypes      │ JNI                       │ Swift package
         └─────────────┼───────────────────────────┘
                    native/  speech synthesis and speaker encoder (C interface)
                       │
                  ZONOS3-Mini engine (fetched at build time)
```

`core/` depends on nothing. `native/` knows nothing about radios or the protocol. The
platforms share no code apart from `native/`, which is what keeps the specification
honest: independent implementations have to agree with the same test files.

`ios/core/` is the protocol once more, in Swift and tested with the same files, and the
node of the Android app as a state machine. It also has a client for Meshtastic radios
of its own, since Meshtastic's libraries do not cover Swift, the handling of model
files, and a model of what the screens show. `ios/app/` adds Bluetooth, the microphone,
Moonshine, the loudspeaker and the screens, which follow the design of the Android app
([decision 10](decisions/0010-iphone-app-in-swift.md)). It speaks with `native/` like
the others: Xcode compiles the engine from a Swift package that names the same sources
as the CMake build ([decision 11](decisions/0011-engine-as-swift-package.md)).

`demo/` is a web page with its own small implementation of the protocol, tested with the
same files. Its radio is simulated and its speech was made beforehand with `native/`.
`demo/spec/` shows the specification. Its text is created from `core/protocol.md`, and a
test fails when the two differ.

## Path of a message

```
 SENDER                                            RECEIVER
 microphone                                        radio
   │  on while the user asks for it                  │  port 1, own channel only
   │  dropped while the loudspeaker plays            │
   ▼                                                 ▼
 recogniser (Moonshine)                            session ──▶ maybe ask for the voice
   │  one text per finished sentence                 │
   ▼                                                 ▼
 splitter, 200 bytes at most                       clean text, spell out numbers
   │                                                 │
   ▼                                                 ▼
 radio ─────────── LoRa, text message ───────────▶ synthesiser (ZONOS3-Mini)
                                                     │  sender's voice, or neutral
                                                     ▼
                                                   loudspeaker
```

The current voice model, ZONOS3-Mini, is a neural codec language model (NCLM): it reads
text and predicts the audio codes that a decoder turns into sound. It runs only on the
receiving device, and no audio codes are ever sent over the radio.

## Path of a voice

```
 recording, 10 to 60 s ──▶ speaker encoder ──▶ 192 numbers ──▶ 112-byte profile
 (discarded afterwards)                                         (stored on own device)
                                                                      │ on request
 synthesiser ◀── 192 numbers ◀── profile cache in memory ◀────────────┘ if sharing is on
```

## Principles

**The session is a pure state machine.** It receives events with a time stamp and
returns packets to send. It has no clock, threads or radio. That is why every timing
rule of the protocol can be tested in milliseconds from a JSON file.

**Radio callbacks never wait.** Synthesis takes seconds, so it runs on its own worker
behind a bounded queue. When messages arrive faster than they can be spoken, the queue
drops rather than growing without limit.

**Half duplex.** A gate between microphone and recogniser closes while speech plays and
for 300 ms afterwards. Without it a device would transcribe its own loudspeaker and
send it. It does not help against a second device in the same room: that needs headsets.

**The microphone is on only when asked.** The Android app opens it while the talk button
is held or locked ([decision 9](decisions/0009-hold-to-talk.md)). The command-line app
listens from start to stop, which is what starting it means.

**Network only during setup.** Model files are pinned by size and SHA-256 in
`core/models.json` and fetched by an explicit step.

**Input from the radio is hostile until checked.** Packets are parsed strictly, text
is stripped of control characters and synthesiser markup, and caches are bounded.

## Testing

| Level | What | Where |
|---|---|---|
| Contract | vectors and session scenarios | every platform, and the demo |
| Unit | codec, splitter, text cleaning, gate, downloads | each part |
| Integration | two nodes over a simulated lossy mesh | every platform |
| Speech | real models: speak, transcribe, compare | `native/`, `python/`; speak only: the Swift package of `native/` |
| Hardware | radios, microphones, loudspeakers | [field test](field-test.md), by hand |
