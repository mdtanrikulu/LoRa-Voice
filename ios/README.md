# iPhone

The iPhone app, in Swift. It looks and is used like the Android app: a welcome, the search for
the radio, the download of the models, the conversation with the talk button, the people and
the settings. It hears what the user says, with Moonshine and without internet, and sends it as
text. It does not speak yet: messages are shown, and the setup of a voice is still to come.

| Directory | Contents | State |
|---|---|---|
| [`core/`](core/README.md) | everything that needs nothing of Apple: the protocol, the conversation with a Meshtastic radio, the node that connects ear, mouth and radio, the station that runs them together, what goes on between microphone and speech recognition, the model files and their download, and what the screens show | tested on Linux: the protocol with the test files of the specification, the radio with messages from Meshtastic's own library, the node with the tests of the Android app |
| [`app/`](app/README.md) | the app: Bluetooth, the microphone, speech recognition, the download and the screens, as a project for Xcode | it builds with Xcode, and its first, plain version connected to a radio. That the microphone, the speech recognition and the download work has not been confirmed. Nothing has run on an iPhone |

To build it, open `app/LoRaVoice.xcodeproj` in Xcode 16.3 or newer: [`app/README.md`](app/README.md)
has the steps. [Decision 9](../docs/decisions/0009-iphone-app-in-swift.md) says why the app is
written in Swift.
