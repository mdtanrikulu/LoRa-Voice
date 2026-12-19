# iPhone

The iPhone app, in Swift. It looks and is used like the Android app: a welcome, the search for
the radio, the conversation with the talk button, the people and the settings. So far it sends
and shows messages as text. It does not listen or speak yet, so the talk button opens the
keyboard, and the models and the setup of a voice are still to come.

| Directory | Contents | State |
|---|---|---|
| [`core/`](core/README.md) | everything that needs nothing of Apple: the protocol, the conversation with a Meshtastic radio, the node that connects ear, mouth and radio, the station that runs them together, and what the screens show | tested on Linux: the protocol with the test files of the specification, the radio with messages from Meshtastic's own library, the node with the tests of the Android app |
| [`app/`](app/README.md) | the app: Bluetooth and the screens, as a project for Xcode | builds with Xcode. Its first version, with plain screens, was started there and connected to a radio. How the screens in the design of the Android app look and behave has not been checked step by step, and nothing has run on an iPhone |

To build it, open `app/LoRaVoice.xcodeproj` in Xcode 16 or newer: [`app/README.md`](app/README.md)
has the steps. [Decision 9](../docs/decisions/0009-iphone-app-in-swift.md) says why the app is
written in Swift.
