# LoRa-Voice for iPhone

The app. It holds only what needs the iPhone: Bluetooth, the microphone, the speech recognition,
the loudspeaker, the speech engine, the download of the models and the screens. Everything else is
in [`../core`](../core), where it is tested.

It looks and is used like the Android app, whose design it follows screen by screen: the welcome,
the search for the radio with its advice, the download of the models, the recording of the user's
own voice, the conversation with the talk button on the hills, the people, and the settings. It
connects to a Meshtastic radio. What the user says while they hold the talk button, or after they
have locked it, is recognised on the phone and sent as text, to everyone on the channel or to one
radio alone. Messages can be typed as well. What arrives is spoken, in the voice of its sender if
they gave it and in a neutral one otherwise. Holding the talk button cuts a message off, and
*Again* speaks it once more.

Speech is recognised by [Moonshine](https://github.com/moonshine-ai/moonshine-swift), with the
models of the Android app: one for each of eight languages, 32 to 142 MB, downloaded once from
Moonshine's server and checked against the size and checksum in
[`Resources/hearing-models.json`](Resources/hearing-models.json).

Speech is made by the engine of [`../../native`](../../native/README.md), which Xcode compiles
with the app. Its model is the one of every LoRa-Voice: three files, 867 MB, named in
[`Resources/models.json`](Resources/models.json) with their sizes and checksums, and downloaded
from the release of this project and from Zyphra. It stays in memory once a message was spoken,
which takes about 1 GB, and is let go of when the iPhone says that memory is short and nothing is
being spoken.

After the downloads nothing needs the internet, and not even those do: *Choose files* takes model
files from the Files app, and recognises them by their checksum, whatever their names. A download
that was broken off goes on where it stopped.

The user's own voice is step 3 of the setup and in the settings. The user agrees, reads for ten
seconds to a minute, and the phone makes a voice of 112 bytes of it. The recording is in memory
only and gone after that. The app shows the voice, speaks a sentence in it, and asks who may have
it: nobody, which is how it begins, everyone, or radios that the user chooses. It can be deleted,
and is kept out of the backup of the iPhone.

Moonshine and its models are under the MIT licence, the engine under the MIT licence and its
model under Apache-2.0, see [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md). The repository
of Moonshine's Swift package names no licence of its own, which is worth asking Moonshine about
before the app is given to others.

## What it needs

- iOS 16.4 or newer.
- To speak: an iPhone 11 or newer, since the engine needs instructions that older processors lack.
  An older iPhone sends, hears and shows messages, is silent, and has no voice of its own.
- About 1 GB of storage for the models, and as much memory while it speaks. How an iPhone with
  4 GB of memory gets along with that has not been tried.
- A radio with Meshtastic firmware that is connected to no other phone at the moment.

## Without the screen

iOS has nothing like the service of the Android app, which runs until the user stops it. The app
tells iOS that it plays sound and talks to a Bluetooth device, and iOS lets such an app go on
without its screen in two cases:

- While the microphone is locked on or a message is being spoken, the app keeps running.
- When the radio delivers a message, iOS wakes the app for a few seconds. It begins to speak in
  that time, and speaking keeps it running until the message is over.

A button that is held counts as let go when the app leaves the screen, and what was said until
then is sent. A recording of the user's voice is thrown away, and a sentence in it stops. A
download goes on only while the app is on the screen, which stays lit meanwhile.

If iOS ends the app, to get memory for another one or because the user swiped it away, nothing
starts it again: it does not ask iOS to restore its connection to the radio. What arrives until
the app is opened again is kept by the radio, as far as it has room, and shown and spoken then.

**None of this has been tried on an iPhone.** Whether iOS lets the app begin to speak without its
screen while another app plays, and how long it keeps the app, is what a test has to show.

## Where it differs from the Android app on purpose

- iOS asks for Bluetooth the first time the app uses it, so the radio step begins with "Allow
  Bluetooth". An app cannot switch Bluetooth on, so the advice says where to do that.
- iOS asks for the microphone once. Until the user has answered, the talk button says "Press to
  allow the microphone". After a no it opens the settings of the iPhone, where that is changed.
- The language that is spoken is the first language of the iPhone that has a model, and English
  if none has. The Android app begins with English.
- The microphone is on before the model is loaded, which takes a few seconds the first time.
  What is said meanwhile is recognised afterwards, up to ten seconds of it.
- An iPhone does not tell an app the address of a radio. The list of radios shows name and signal.
- There is no service to start and stop, and so no "Start" on the talk button, no "Stop" in the
  settings and no notification. See [Without the screen](#without-the-screen).
- The voice model is loaded when the first message is spoken, not when the app starts, so the
  first message begins some seconds later than the ones after it.
- Microphone and loudspeaker share one setting of the iPhone for sound. While the app records or
  speaks, music of other apps stops. If iOS does not let the app stop it, which is expected when
  the app begins to speak without its screen, the app speaks over it and the music gets quieter.
- The dark pages of the voice keep a strip in the colour of the other pages behind the clock,
  because an app in SwiftUI does not choose the colour of the clock for one page.
- The app is upright only.
- Lines of large type may stand a little further apart: SwiftUI sets lines no closer than the
  typeface does by itself, unless it accepts a negative spacing, which is not documented.

## What is tested and what is not

Everything here was written on Linux, where the compiler does not have Apple's libraries. The
logic is in `../core` and tested there, and the engine package is built and tested there with the
real models. The files of this directory are checked against stand-ins for the calls that the app
makes of Apple's libraries, which finds mistakes in our own code and none in how those libraries
are used.

Every version of the app was built with Xcode and run from it on a Mac by its author, and the
first of them connected to a radio there. What those runs found is corrected. The last correction,
to rows that did not show a new choice, has not been seen running.

**Nothing has run on an iPhone.** Not confirmed there: that the microphone, the speech recognition
and the downloads work; that the engine loads the model and speaks, and how fast; that recording
and speaking get along in one app, with calls, headphones and other apps that play; choosing
files; what goes on without the screen; and how the screens look and behave step by step. Expect
things that only a phone shows. See
[`docs/field-test.md`](../../docs/field-test.md) for what a test on real hardware covers on
Android.

## First run on an iPhone

Nobody has done this yet. Steps 1 to 16 of [`docs/field-test.md`](../../docs/field-test.md) apply
to any two nodes. These are for what only the iPhone app does. Note the iPhone, its iOS and the
commit with the result.

| # | Do | Expect |
|---|---|---|
| 1 | Go through the setup: allow Bluetooth, choose the radio, download the models. | The radio answers. The download shows how far it is, and goes on where it stopped after the app was left and opened again. |
| 2 | In step 3, tick the box and press *Record my voice*. Refuse the microphone the first time. | The app says that it needs the microphone and offers the settings of the iPhone. After allowing, the ring fills as you talk, and *Finish* works from 10 seconds on. |
| 3 | Press *Finish*. | "Making your voice" for a few seconds, then the picture of the voice and its 112 bytes. |
| 4 | Press *Hear it*. | "Loading the voice model" for some seconds, then a sentence in your voice from the loudspeaker. Pressing again stops it. |
| 5 | Have another node send a text. | It is shown and spoken, in the voice of its sender if they gave it. Note the time from the text to the first sound, and again for a second message. |
| 6 | Lock the microphone on and have a message spoken. | The iPhone does not send what it has just spoken. |
| 7 | With the microphone locked on, lock the screen and talk for 10 minutes. | What is said is sent. iOS shows that the microphone is on. |
| 8 | Leave the app with the microphone off, lock the screen, and have another node send a text. | The message is spoken. If music was playing, it stops or gets quieter meanwhile and goes on after. |
| 9 | Receive a call while a message is spoken. | Speech stops. Within about 5 seconds after the call, the message is spoken again from its beginning. |
| 10 | Plug in headphones, or connect Bluetooth ones, and have a message spoken. Pull them out during the next one. | The sound comes from the headphones. After they are gone, the message is spoken again from the loudspeaker. |
| 11 | Delete *Voices* in the settings. Copy the three files of [`core/models.json`](../../core/models.json) into the Files app under other names and press *Choose files*. | The app says that three files were installed, and speaks again. |
| 12 | Watch the memory of the app in Xcode while it speaks, and leave it for other apps afterwards. | Note the memory, and whether iOS ends the app. |
| 13 | Switch VoiceOver on and go through the voice screens. Set the type of the iPhone to its largest, and repeat by night. | Everything is read out and can be reached. Nothing is cut off. |

## Build on macOS

Xcode 16.3 or newer, Python 3 and Git are all it takes, and the internet for the first build:
Xcode fetches Moonshine's package, version 0.1.6, which brings the speech recognition as a
compiled framework of about 70 MB. It notes what it fetched in
`LoRaVoice.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved`. Commit that file.

1. Fetch the sources of the speech engine, once, from the root of the repository:

   ```bash
   python3 native/tools/fetch_engine.py
   ```

   It puts them into `native/engine`, which git ignores. Without them the build stops and names
   this command. The first build compiles the engine, which takes some minutes.
2. Open `ios/app/LoRaVoice.xcodeproj`. If it was open while the project file changed, Xcode asks
   which version to keep: the one on disk.
3. Choose who signs the app: click **LoRaVoice** at the top of the left bar, then the target
   **LoRaVoice**, then **Signing & Capabilities**, and choose your **Team**. If none is offered, add
   your Apple ID under Xcode > Settings > Accounts. A free account is enough; apps signed with one
   run for 7 days. Xcode writes the team into the project file; `python3 ios/app/tools/make_project.py`
   moves it from there into `Local.xcconfig`, which git ignores.
4. Connect the iPhone by cable, choose it in the bar at the top of the window, and press **Run** (⌘R).

The app asks for Bluetooth when the search for the radio begins, and for the microphone when the
talk button is pressed for the first time or a voice is to be recorded.

The first time, the iPhone asks three things:

- **Trust This Computer**: tap Trust.
- **Developer Mode**: Settings > Privacy & Security > Developer Mode, switch it on; the iPhone restarts.
- **Untrusted Developer** (free accounts): Settings > General > VPN & Device Management, tap your
  Apple ID, then Trust.

The simulator shows the screens and downloads the models, but it has no Bluetooth, so it finds no
radio, and without a radio the talk button does not listen. The engine is compiled for the
simulator as well, so on a Mac with an Apple processor a voice can be recorded and heard in the
settings under *Your voice* without a radio. That has not been tried.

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
`../core` and of `../../native` that the app uses, and Moonshine's package with its version, are
named at the top of the script. If Xcode has the project open, it asks which version to keep: the
one on disk.

### When changing the screens

Two things that the compiler on Linux does not find, and that Xcode or a running app did:

- **What a row of a loop shows is read before the loop**, into a `let`, and not from the model inside
  it. SwiftUI draws the rows of a `ForEach` again only if the loop differs from the one before, and a
  loop that refers to nothing but the model is the same loop whatever changed inside the model: the
  rows then stay as they were until the screen is opened again. `SharingChoice` in `VoiceView.swift`
  shows the pattern.
- **Sums of several numbers say their types step by step.** Xcode's compiler gives up on long
  expressions that mix literals, `CGFloat` and `Double`.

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
| `Sources/LoRaVoice/Screen.swift` | what the screens watch: the model of `../core` with this phone's Bluetooth, clock, settings, microphone, loudspeaker and models |
| `Sources/LoRaVoice/BluetoothLink.swift` | the radio over Bluetooth |
| `Sources/LoRaVoice/PhoneEar.swift` | the ear: switches the microphone, cuts what it records into pieces, and has them recognised, each on a queue of its own |
| `Sources/LoRaVoice/Microphone.swift` | records, and turns what the phone records into 16 000 samples a second |
| `Sources/LoRaVoice/MoonshineRecognizer.swift` | speech recognition with Moonshine |
| `Sources/LoRaVoice/Sound.swift` | the one setting of the iPhone for sound, which microphone and loudspeaker share, and the loudspeaker |
| `Sources/LoRaVoice/PhoneMouth.swift` | the mouth: has the engine of `../../native` speak on a thread of its own, plays what it makes while it is still at it, and makes a voice of a recording |
| `Sources/LoRaVoice/PhoneRecorder.swift` | records the user for their voice |
| `Sources/LoRaVoice/PhoneModels.swift` | where the model files are, their download over HTTPS, their checksums, and taking them from files that the user chose |
| `Sources/LoRaVoice/WelcomeView.swift` | the first screen |
| `Sources/LoRaVoice/RadioView.swift` | finding the radio, trying it out, and what to do if none shows up |
| `Sources/LoRaVoice/ModelsView.swift` | getting the models as a step of the setup, and the language, the list of models and the progress, which the settings show as well |
| `Sources/LoRaVoice/TalkView.swift` | the talk screen: the radio at the top, whom the user talks to, the talk button, and typing |
| `Sources/LoRaVoice/TalkButton.swift` | the button: hold to talk, slide to the lock to keep the microphone on |
| `Sources/LoRaVoice/Conversation.swift` | the messages, what is being said and spoken, and what stands in the way |
| `Sources/LoRaVoice/PeopleView.swift` | whom to talk to |
| `Sources/LoRaVoice/VoiceView.swift` | the user's voice: agreeing, recording, the voice that came of it, hearing it, and who may have it |
| `Sources/LoRaVoice/SettingsView.swift` | the radio, the channel, the user's voice and who may have it, the models, and what the app is |
| `Sources/LoRaVoice/Theme.swift` | the colours by day and by night, and the type |
| `Sources/LoRaVoice/Components.swift` | buttons, rows, notes and pages, with the edges and shadows of the website |
| `Sources/LoRaVoice/Drawings.swift` | the mark, the icons, the hills and the picture of a voice, drawn from the numbers in `../core` |
| `Sources/LoRaVoice/SwipeBack.swift` | going back with a swipe from the edge, which iOS switches off where the bar at the top is hidden |
| `Resources/Overpass.ttf`, `OverpassMono.ttf` | the typefaces of the website, under the SIL Open Font License in `Overpass-OFL.txt` |
| `Resources/Assets.xcassets` | the icon, and the colour of the screen while the app starts |
| `Resources/models.json` | the voice model: a copy of [`core/models.json`](../../core/models.json), which a test in `../core` keeps the same |
| `Resources/hearing-models.json` | the speech recognition models: a copy of [the list of the Android app](../../android/app/src/main/assets/hearing-models.json), which a test in `../core` keeps the same |
| `tools/make_icon.py` | draws the icon |
| `Info.plist` | what the app tells iOS about itself |
| `LoRaVoice.xcodeproj` | the project for Xcode, written by `tools/make_project.py` |
| `Signing.xcconfig` | takes the team that signs the app from `Local.xcconfig`, which is yours and not committed |
