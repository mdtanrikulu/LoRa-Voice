# iPhone

The iPhone app, in Swift. So far it connects to a Meshtastic radio, shows the radios that it has
heard, and sends and shows messages as text. Listening, speaking, the setup of a voice and the
design of the Android app are still to come.

| Directory | Contents | State |
|---|---|---|
| [`core/`](core/README.md) | everything that needs nothing of Apple: the protocol, the conversation with a Meshtastic radio, the node that connects ear, mouth and radio, the station that runs them together, and what the screens show | tested on Linux: the protocol with the test files of the specification, the radio with messages from Meshtastic's own library, the node with the tests of the Android app |
| [`app/`](app/README.md) | the app: Bluetooth and the screens, as a project for Xcode | built with Xcode and started, where it connected to a radio; nothing else has been checked, and not on an iPhone |

To build it, open `app/LoRaVoice.xcodeproj` in Xcode 16 or newer: [`app/README.md`](app/README.md)
has the steps. [Decision 9](../docs/decisions/0009-iphone-app-in-swift.md) says why the app is
written in Swift.
