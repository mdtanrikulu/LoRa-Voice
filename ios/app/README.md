# LoRa-Voice for iPhone

The app. It holds only what needs the iPhone, Bluetooth and the screens; everything else is in
[`../core`](../core), where it is tested.

This first version connects to a Meshtastic radio, shows the radios that it has heard, and sends and
shows messages as text, to everyone on the channel or to one radio alone. Listening and speaking are
not built yet.

It has been built with Xcode and started, and it connected to a radio there. Nothing else has been
checked yet: not sending and receiving step by step, and not a run on an iPhone. See
[`docs/field-test.md`](../../docs/field-test.md) for what a test on real hardware covers on Android.

## Build on macOS

Xcode 16 or newer is all it takes.

1. Open `ios/app/LoRaVoice.xcodeproj`.
2. Choose who signs the app: click **LoRaVoice** at the top of the left bar, then the target
   **LoRaVoice**, then **Signing & Capabilities**, and choose your **Team**. If none is offered, add
   your Apple ID under Xcode > Settings > Accounts. A free account is enough; apps signed with one
   run for 7 days. Xcode writes the team into the project file; `python3 ios/app/tools/make_project.py`
   moves it from there into `Local.xcconfig`, which git ignores.
3. Connect the iPhone by cable, choose it in the bar at the top of the window, and press **Run** (⌘R).

The first time, the iPhone asks three things:

- **Trust This Computer**: tap Trust.
- **Developer Mode**: Settings > Privacy & Security > Developer Mode, switch it on; the iPhone restarts.
- **Untrusted Developer** (free accounts): Settings > General > VPN & Device Management, tap your
  Apple ID, then Trust.

The simulator shows the screens, but it has no Bluetooth, so it finds no radio.

The tests of the logic run on the Mac: `cd ios/core && swift test`, or open the folder `ios/core` in
Xcode and press ⌘U.

If Xcode says that the bundle identifier is not available, change `com.loravoice.app` under
Signing & Capabilities to something of your own.

### After adding or removing a source file, or choosing a team

```bash
python3 ios/app/tools/make_project.py
```

writes the project again, in the form that Xcode itself writes, so that Xcode leaves it alone. If
Xcode has the project open, it asks which version to keep: the one on disk.

## Files

| File | |
|---|---|
| `Sources/LoRaVoice/BluetoothLink.swift` | the radio over Bluetooth |
| `Sources/LoRaVoice/Screen.swift` | what the screens watch: the model of `../core` with this phone's Bluetooth, clock and settings |
| `Sources/LoRaVoice/RadioView.swift` | finding and choosing the radio |
| `Sources/LoRaVoice/TalkView.swift` | the conversation |
| `Sources/LoRaVoice/PeopleView.swift` | whom to talk to |
| `Sources/LoRaVoice/Theme.swift` | colours and type, as on Android |
| `Info.plist` | what the app tells iOS about itself |
| `LoRaVoice.xcodeproj` | the project for Xcode, written by `tools/make_project.py` |
| `Signing.xcconfig` | takes the team that signs the app from `Local.xcconfig`, which is yours and not committed |
