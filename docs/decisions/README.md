# Design decisions

Short records of choices that are expensive to reverse, with the alternatives
that were considered. A record is never rewritten: when a decision changes, a new
record replaces it and the old one links to it.

| # | Decision | Status |
|---|---|---|
| [1](0001-send-text-not-audio.md) | Send text and a voice profile, not audio | accepted |
| [2](0002-zonos3-mini.md) | Use ZONOS3-Mini for speech synthesis | accepted |
| [3](0003-profiles-on-request.md) | Give out voice profiles only on request | accepted |
| [4](0004-one-native-library.md) | Share one native library between platforms | accepted |
| [5](0005-moonshine.md) | Use Moonshine for speech recognition | accepted |
| [6](0006-meshtastic-sdk-and-gpl.md) | Use the official Meshtastic libraries and the GPL | accepted |
| [7](0007-four-bits-per-value.md) | Send a voice with four bits per value | accepted |
| [8](0008-smaller-model-files.md) | Publish smaller model files | accepted |
| [9](0009-hold-to-talk.md) | Hold a button to talk | accepted |
| [10](0010-iphone-app-in-swift.md) | Write the iPhone app in Swift | accepted |
| [11](0011-engine-as-swift-package.md) | Build the speech engine for iPhone as a Swift package | accepted |
