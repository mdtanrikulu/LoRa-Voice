# LoRa-Voice for iPhone

The app. It holds only what needs the iPhone: Bluetooth, the microphone, the speech recognition,
the download of the models and the screens. Everything else is in [`../core`](../core), where it
is tested.

It looks and is used like the Android app, whose design it follows screen by screen: the welcome,
the search for the radio with its advice, the download of the models, the conversation with the
talk button on the hills, the people, and the settings. It connects to a Meshtastic radio. What the
user says while they hold the talk button, or after they have locked it, is recognised on the
phone and sent as text, to everyone on the channel or to one radio alone. Messages can be typed as
well.

Speech is recognised by [Moonshine](https://github.com/moonshine-ai/moonshine-swift), with the
models of the Android app: one for each of eight languages, 32 to 142 MB, downloaded once from
Moonshine's server and checked against the size and checksum in
[`Resources/hearing-models.json`](Resources/hearing-models.json). After that nothing needs the
internet. A download that was broken off goes on where it stopped.

Moonshine and these models are under the MIT licence, see
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md). The repository of its Swift package names
no licence of its own, which is worth asking Moonshine about before the app is given to others.

What it does not do yet:

- It does not speak. Messages are shown, and a voice that arrives is shown as a picture.
- The user's own voice, step 3 of the setup, is not built, so the setup ends after the models, and
  others hear the user in the neutral voice.
- Model files cannot be chosen from the phone's files, only downloaded.
- A download goes on only while the app is on the screen, which stays lit meanwhile.
- It stops when iOS stops it: there is nothing yet that keeps it running in the background, and
  the microphone goes off when the app leaves the screen. What was said until then is sent.

Where it differs from the Android app on purpose:

- iOS asks for Bluetooth the first time the app uses it, so the radio step begins with "Allow
  Bluetooth". An app cannot switch Bluetooth on, so the advice says where to do that.
- iOS asks for the microphone once. Until the user has answered, the talk button says "Press to
  allow the microphone". After a no it opens the settings of the iPhone, where that is changed.
- The language that is spoken is the first language of the iPhone that has a model, and English
  if none has. The Android app begins with English.
- The microphone is on before the model is loaded, which takes a few seconds the first time.
  What is said meanwhile is recognised afterwards, up to ten seconds of it.
- An iPhone does not tell an app the address of a radio. The list of radios shows name and signal.
- There is no service to start and stop, and so no "Start" on the talk button.
- The app is upright only.
- Lines of large type may stand a little further apart: SwiftUI sets lines no closer than the
  typeface does by itself, unless it accepts a negative spacing, which is not documented.

This version was built with Xcode, and its first, plain version connected to a radio. Everything
here was written on Linux, where the compiler does not have Apple's libraries, and checked against
stand-ins for the calls that the app makes. **That the microphone, the speech recognition and the
download work has not been confirmed**, and how the screens look and behave has not been checked
step by step: expect things that only a screen shows. Nothing has run on an iPhone. See [`docs/field-test.md`](../../docs/field-test.md)
for what a test on real hardware covers on Android.

## Build on macOS

Xcode 16.3 or newer is all it takes, and the internet for the first build: Xcode fetches
Moonshine's package, version 0.1.6, which brings the speech recognition as a compiled framework
of about 70 MB. It notes what it fetched in
`LoRaVoice.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved`. Commit that file.

1. Open `ios/app/LoRaVoice.xcodeproj`.
2. Choose who signs the app: click **LoRaVoice** at the top of the left bar, then the target
   **LoRaVoice**, then **Signing & Capabilities**, and choose your **Team**. If none is offered, add
   your Apple ID under Xcode > Settings > Accounts. A free account is enough; apps signed with one
   run for 7 days. Xcode writes the team into the project file; `python3 ios/app/tools/make_project.py`
   moves it from there into `Local.xcconfig`, which git ignores.
3. Connect the iPhone by cable, choose it in the bar at the top of the window, and press **Run** (⌘R).

The app asks for Bluetooth when the search for the radio begins, and for the microphone when the
talk button is pressed for the first time.

The first time, the iPhone asks three things:

- **Trust This Computer**: tap Trust.
- **Developer Mode**: Settings > Privacy & Security > Developer Mode, switch it on; the iPhone restarts.
- **Untrusted Developer** (free accounts): Settings > General > VPN & Device Management, tap your
  Apple ID, then Trust.

The simulator shows the screens and downloads the models, but it has no Bluetooth, so it finds no
radio, and without a radio the talk button does not listen.

The tests of the logic run on the Mac: `cd ios/core && swift test`, or open the folder `ios/core` in
Xcode and press ⌘U.

If Xcode says that the bundle identifier is not available, change `com.loravoice.app` under
Signing & Capabilities to something of your own.

### After adding or removing a file, or choosing a team

```bash
python3 ios/app/tools/make_project.py
```

writes the project again, in the form that Xcode itself writes, so that Xcode leaves it alone. It
takes the Swift files from `Sources/LoRaVoice` and everything in `Resources`. The libraries of
`../core` that the app uses, and Moonshine's package with its version, are named at the top of
the script. If Xcode has the project open, it asks which version to keep: the one on disk.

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
| `Sources/LoRaVoice/Screen.swift` | what the screens watch: the model of `../core` with this phone's Bluetooth, clock, settings, microphone and models |
| `Sources/LoRaVoice/BluetoothLink.swift` | the radio over Bluetooth |
| `Sources/LoRaVoice/PhoneEar.swift` | the ear: switches the microphone, cuts what it records into pieces, and has them recognised, each on a queue of its own |
| `Sources/LoRaVoice/Microphone.swift` | records, and turns what the phone records into 16 000 samples a second |
| `Sources/LoRaVoice/MoonshineRecognizer.swift` | speech recognition with Moonshine |
| `Sources/LoRaVoice/PhoneModels.swift` | where the model files are, their download over HTTPS, and their checksums |
| `Sources/LoRaVoice/WelcomeView.swift` | the first screen |
| `Sources/LoRaVoice/RadioView.swift` | finding the radio, trying it out, and what to do if none shows up |
| `Sources/LoRaVoice/ModelsView.swift` | getting the models as a step of the setup, and the language, the list of models and the progress, which the settings show as well |
| `Sources/LoRaVoice/TalkView.swift` | the talk screen: the radio at the top, whom the user talks to, the talk button, and typing |
| `Sources/LoRaVoice/TalkButton.swift` | the button: hold to talk, slide to the lock to keep the microphone on |
| `Sources/LoRaVoice/Conversation.swift` | the messages, what is being said and spoken, and what stands in the way |
| `Sources/LoRaVoice/PeopleView.swift` | whom to talk to |
| `Sources/LoRaVoice/SettingsView.swift` | the radio, the channel, the models, and what the app is |
| `Sources/LoRaVoice/Theme.swift` | the colours by day and by night, and the type |
| `Sources/LoRaVoice/Components.swift` | buttons, rows, notes and pages, with the edges and shadows of the website |
| `Sources/LoRaVoice/Drawings.swift` | the mark, the icons, the hills and the picture of a voice, drawn from the numbers in `../core` |
| `Sources/LoRaVoice/SwipeBack.swift` | going back with a swipe from the edge, which iOS switches off where the bar at the top is hidden |
| `Resources/Overpass.ttf`, `OverpassMono.ttf` | the typefaces of the website, under the SIL Open Font License in `Overpass-OFL.txt` |
| `Resources/Assets.xcassets` | the icon, and the colour of the screen while the app starts |
| `Resources/hearing-models.json` | the speech recognition models: a copy of [the list of the Android app](../../android/app/src/main/assets/hearing-models.json), which a test in `../core` keeps the same |
| `tools/make_icon.py` | draws the icon |
| `Info.plist` | what the app tells iOS about itself |
| `LoRaVoice.xcodeproj` | the project for Xcode, written by `tools/make_project.py` |
| `Signing.xcconfig` | takes the team that signs the app from `Local.xcconfig`, which is yours and not committed |
