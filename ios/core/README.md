# LoRaVoiceCore

The protocol of [`core/protocol.md`](../../core/protocol.md) in Swift, as the package
`LoRaVoiceProtocol`. It is the counterpart of
[`android/lib/protocol`](../../android/lib/protocol) and has the same parts:

| File | Contents |
|---|---|
| `ControlPacket.swift`, `VoiceProfile.swift` | the packets of section 3, and a voice in 112 bytes |
| `TextMessages.swift` | splitting text into messages of at most 200 bytes, section 6 |
| `ProfileSession.swift` | the exchange of profiles of section 4, as a state machine without a clock, threads or radio |
| `HalfDuplexGate.swift` | the rule that keeps a device from hearing itself, section 4.4 |
| `DisplayText.swift` | cleaning of text from the radio before it is shown, section 7 |
| `NodeId.swift`, `VoiceModels.swift` | node numbers and the registry of voice models |

It uses nothing of Apple, so that it builds and is tested on Linux as well as on a Mac.

## Test

Swift 6.0 or newer:

```bash
cd ios/core
swift test
```

The tests replay [`core/test-vectors.json`](../../core/test-vectors.json) and
[`core/session-scenarios.json`](../../core/session-scenarios.json), which every
implementation has to pass, and repeat the other tests of the Kotlin library. They find
the files relative to their own place in the repository. Set `LORAVOICE_CORE` to use
another directory.

They were run on Debian 12 on ARM with Swift 6.4.4. They have not been run on a Mac or
built for an iPhone.

## Differences from the Kotlin library

- Node numbers and profile ids are `UInt32`, model ids `UInt16`, bytes `[UInt8]`.
- `ControlPacket` is an enum with one case for each kind of packet.
- A mistake of the caller stops the program with a precondition, where Kotlin throws
  `IllegalArgumentException`: a model id of 0 or an embedding of the wrong length in
  `VoiceProfile.encode`, a limit below 4 in `TextMessages.split`, and an end of
  playback without a start in `HalfDuplexGate`. What comes from the radio never does.
- A Swift string cannot hold half of a surrogate pair, so `TextMessages.split` has
  nothing to refuse there.
