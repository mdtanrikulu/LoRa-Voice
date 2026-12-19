# LoRa-Voice for iPhone

The app. It holds only what needs the iPhone, Bluetooth and the screens; everything else is in
[`../core`](../core), where it is tested.

It looks and is used like the Android app, whose design it follows screen by screen: the welcome,
the search for the radio with its advice, the conversation with the talk button on the hills, the
people, and the settings. It connects to a Meshtastic radio and sends and shows messages as text,
to everyone on the channel or to one radio alone.

What it does not do yet:

- It does not listen. The talk button says "Press to type" and opens the keyboard.
- It does not speak. Messages are shown, and a voice that arrives is shown as a picture.
- The models and the user's own voice, steps 2 and 3 of the setup, are not built, so the setup
  ends after the radio. The settings have the radio and the channel only.
- It stops when iOS stops it: there is nothing yet that keeps it running in the background.

Where it differs from the Android app on purpose:

- iOS asks for Bluetooth the first time the app uses it, so the radio step begins with "Allow
  Bluetooth". An app cannot switch Bluetooth on, so the advice says where to do that.
- An iPhone does not tell an app the address of a radio. The list of radios shows name and signal.
- There is no service to start and stop, and so no "Start" on the talk button.
- The app is upright only.
- Lines of large type may stand a little further apart: SwiftUI sets lines no closer than the
  typeface does by itself, unless it accepts a negative spacing, which is not documented.

It builds with Xcode. The first version, with plain screens, was started there and connected to a
radio. The screens described here were written on Linux, where the compiler does not have Apple's
libraries, and checked against stand-ins for the calls that the app makes. **How they look and
behave has not been checked step by step**: expect things that only a screen shows. Nothing has
run on an iPhone. See [`docs/field-test.md`](../../docs/field-test.md) for what a test on real
hardware covers on Android.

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

### After adding or removing a file, or choosing a team

```bash
python3 ios/app/tools/make_project.py
```

writes the project again, in the form that Xcode itself writes, so that Xcode leaves it alone. It
takes the Swift files from `Sources/LoRaVoice` and everything in `Resources`. If Xcode has the
project open, it asks which version to keep: the one on disk.

### The icon

```bash
python3 ios/app/tools/make_icon.py
```

draws the mark of the Android app, 1024 pixels wide, into the asset catalogue. Xcode makes every
size from it. Run it again if the mark changes.

## Files

| File | |
|---|---|
| `Sources/LoRaVoice/LoRaVoiceApp.swift` | the app and the way from one screen to the next |
| `Sources/LoRaVoice/Screen.swift` | what the screens watch: the model of `../core` with this phone's Bluetooth, clock and settings |
| `Sources/LoRaVoice/BluetoothLink.swift` | the radio over Bluetooth |
| `Sources/LoRaVoice/WelcomeView.swift` | the first screen |
| `Sources/LoRaVoice/RadioView.swift` | finding the radio, trying it out, and what to do if none shows up |
| `Sources/LoRaVoice/TalkView.swift` | the talk screen: the radio at the top, whom the user talks to, the talk button, and typing |
| `Sources/LoRaVoice/TalkButton.swift` | the button: hold to talk, slide to the lock to keep the microphone on |
| `Sources/LoRaVoice/Conversation.swift` | the messages, what is being said and spoken, and what stands in the way |
| `Sources/LoRaVoice/PeopleView.swift` | whom to talk to |
| `Sources/LoRaVoice/SettingsView.swift` | the radio, the channel, and what the app is |
| `Sources/LoRaVoice/Theme.swift` | the colours by day and by night, and the type |
| `Sources/LoRaVoice/Components.swift` | buttons, rows, notes and pages, with the edges and shadows of the website |
| `Sources/LoRaVoice/Drawings.swift` | the mark, the icons, the hills and the picture of a voice, drawn from the numbers in `../core` |
| `Sources/LoRaVoice/SwipeBack.swift` | going back with a swipe from the edge, which iOS switches off where the bar at the top is hidden |
| `Resources/Overpass.ttf`, `OverpassMono.ttf` | the typefaces of the website, under the SIL Open Font License in `Overpass-OFL.txt` |
| `Resources/Assets.xcassets` | the icon, and the colour of the screen while the app starts |
| `tools/make_icon.py` | draws the icon |
| `Info.plist` | what the app tells iOS about itself |
| `LoRaVoice.xcodeproj` | the project for Xcode, written by `tools/make_project.py` |
| `Signing.xcconfig` | takes the team that signs the app from `Local.xcconfig`, which is yours and not committed |
