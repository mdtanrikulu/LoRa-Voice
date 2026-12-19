# iPhone

The beginning of an iPhone app. There is no app yet.

| Directory | Contents | State |
|---|---|---|
| [`core/`](core/README.md) | in Swift: the protocol, the conversation with a Meshtastic radio, and the node that connects ear, mouth and radio | tested on Linux: the protocol with the test files of the specification, the radio with messages from Meshtastic's own library, the node with the tests of the Android app |
| [`trial/`](trial/README.md) | a trial that checks whether the parts of an app can be built on Linux, without a Mac | written, not built for an iPhone yet |

What is still to come: Bluetooth, speech recognition and synthesis, and the screens.
They need Apple's libraries, so how they are built depends on what the trial shows.
Nothing here has talked to a radio yet. [Decision 9](../docs/decisions/0009-iphone-app-in-swift.md) says why the
app is written in Swift.
