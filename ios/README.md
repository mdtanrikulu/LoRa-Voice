# iPhone

The iPhone app, in Swift. It looks and is used like the Android app and does the same: a welcome,
the search for the radio, the download of the models, the recording of the user's own voice, the
conversation with the talk button, the people and the settings. It hears what the user says, with
Moonshine and without internet, and sends it as text. What arrives is spoken, in the voice of its
sender if they gave it, with the engine of [`../native`](../native/README.md).

| Directory | Contents | State |
|---|---|---|
| [`core/`](core/README.md) | everything that needs nothing of Apple: the protocol, the conversation with a Meshtastic radio, the node that connects ear, mouth and radio, the station that runs them together, what goes on between microphone and speech recognition, the text that is spoken, the model files and their download, the user's voice, and what the screens show | tested on Linux: the protocol with the test files of the specification, the radio with messages from Meshtastic's own library, the node with the tests of the Android app |
| [`app/`](app/README.md) | the app: Bluetooth, the microphone, speech recognition, the loudspeaker, the speech engine, the download and the screens, as a project for Xcode | built with Xcode and run from it on a Mac, where an earlier version connected to a radio. Nothing has run on an iPhone |

To build it, fetch the engine once with `python3 native/tools/fetch_engine.py` and open
`app/LoRaVoice.xcodeproj` in Xcode 16.3 or newer: [`app/README.md`](app/README.md) has the steps.
[Decision 10](../docs/decisions/0010-iphone-app-in-swift.md) says why the app is written in Swift,
and [decision 11](../docs/decisions/0011-engine-as-swift-package.md) how the engine gets into it.
