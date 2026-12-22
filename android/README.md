# LoRa-Voice for Android

Talk over a Meshtastic radio. The app transcribes what you say, sends it as
ordinary Meshtastic text, and speaks what others send, in their own voice if they
share it. It implements the [LoRa-Voice protocol](../core/protocol.md), version 2.

Speech recognition and synthesis run on the phone. The internet is used once, to
download the models, and not at all if you import them from files.

> **Status.** The code is covered by unit tests on the JVM, every screen is drawn in a
> test by day and by night, and the speech engine was driven through its JNI layer on a
> desktop machine. Nothing has been run on a physical phone or with a real radio yet.
> See [Testing](#testing).

## Requirements

To use it:

- Android 8.0 or newer with Bluetooth Low Energy.
- A 64-bit ARM processor. To speak messages, it also needs the dot product and
  half precision instructions (`asimddp`, `asimdhp` in `/proc/cpuinfo`), which came
  with ARMv8.2. Without them the app still sends and shows messages, but is silent.
- About 1 GB of storage for the models. The voice model stays in memory while the
  node runs, which takes about 1 GB.
- A radio with Meshtastic firmware that is paired with no other phone at the
  moment: a radio talks to one app at a time.

To build it:

- JDK 17 or newer.
- The Android SDK with `ANDROID_HOME` set or `sdk.dir` in `local.properties`. Gradle
  installs the platform, NDK and CMake versions it needs if their licences are
  accepted.
- The native engine's sources, which CMake downloads. See
  [`../native`](../native).

## Build

```bash
cd android
./gradlew :app:assembleDebug     # app/build/outputs/apk/debug/
./gradlew :app:assembleRelease   # unsigned; sign it with your own key
```

To use a ZONOS3 checkout that you have already, put
`loravoice.zonos3SourceDir=/path/to/checkout` into `~/.gradle/gradle.properties`.

All versions are in [`gradle/libs.versions.toml`](gradle/libs.versions.toml).

## Use

1. Set your radio up with the Meshtastic app: region, name and channel. Then
   disconnect it there.
2. Start LoRa-Voice. It takes you through three steps:
   - **Radio.** The app looks for radios nearby and says what to check if it finds
     none. Choose yours and press *Connect*. Android may ask for a PIN: it is on the
     screen of the radio, and radios without a screen use 123456 unless somebody
     changed it. The app connects once to see that the radio answers.
   - **Models.** Download them, or choose files that you copied to the phone.
   - **Voice.** If you like, record yourself for ten seconds or more. The app shows
     the voice it made of it, lets you hear it, and asks who may have it. Nobody
     gets it until you choose so.
3. **Hold the large button and talk.** Let go, and what you said is sent. Slide to the
   lock, or press the lock, to keep the microphone on. The keyboard button is for
   typing.

Messages of others are spoken as they arrive. Holding the button cuts a message off,
and *Again* speaks it once more. *Stop* is in the settings and in the notification.

What you say goes to everyone on the channel. To talk to one radio alone, press the
people button at the top and choose it from the radios that yours has heard, or press
a sender in the conversation, or *Reply* under a message that came to you alone. A bar
above the talk button says whom you talk to, and *Everyone* on it brings you back. Your
radio encrypts such messages for that radio. The other side needs no LoRa-Voice for
this either: it is an ordinary direct message of Meshtastic.

Others need no LoRa-Voice to take part: they see your messages as text in any
Meshtastic app, and you hear theirs.

### Models without internet

Copy the files to the phone and press *Choose files*. The app recognises them by
their checksum, so their names do not matter.

- Voices: the three files in [`../core/models.json`](../core/models.json).
- Speech recognition: the files of your language in
  [`hearing-models.json`](app/src/main/assets/hearing-models.json).

Available languages: English, German, Spanish, Japanese, Arabic, Chinese,
Vietnamese and Tagalog.

## Structure

```
app/            user interface, services, and what connects the libraries
lib/protocol/   the protocol: packets, text splitting, profile exchange. Pure Kotlin
lib/radio/      a Meshtastic radio over Bluetooth, on the Meshtastic SDK
lib/stt/        microphone and speech recognition with Moonshine
lib/tts/        speech synthesis with ZONOS3-Mini, and preparation of text for it
build-logic/    Gradle plugins with the settings that all modules share
../native/jni/  the JNI layer between lib/tts and the C library in ../native
```

The libraries do not depend on each other, except that `lib/radio` uses the types of
`lib/protocol`.

`VoiceNode` in `app` is the heart of it. It connects an ear, a mouth, a radio and the
protocol's state machine, and knows none of them but by interface. `NodeHost` builds
one from the parts of the phone, `VoiceService` keeps it alive, and the view models
show it.

The screens are in `app/.../ui`: `setup/` for the welcome, the radio and the models,
`voice/` for the user's voice, `main/` for talking, `settings/`. Each screen is a
function of a state object and a set of actions, with a `…Route` next to it that
connects it to a view model and to Android. `Theme.kt` holds the colours and letters of
the [website](../demo), `Drawings.kt` its hills, the mark and the picture of a voice.

```
microphone -> Listener -> VoiceNode -> MeshtasticRadio -> mesh
                              |
loudspeaker <- SpeechEngine <-+<------ MeshtasticRadio <- mesh
```

Decisions worth knowing:

- **Hold to talk.** The microphone is off until the talk button is held or locked, and
  the notification says when it stays on. Holding the button also stops the message
  that is being spoken. See [decision 9](../docs/decisions/0009-hold-to-talk.md).
- **A radio is tried before it is kept.** `RadioTrial` connects once in the setup and
  lets go again. That is when Android asks for the PIN, with the user looking at the
  screen that explains it. The node connects by itself later.
- **One conversation, also for words to one node.** Messages for everyone and messages
  for one node are in the same list, because all of them are spoken through the same
  loudspeaker, and a list that hides what was just heard would confuse. Those for one
  node carry the colour of that node. A sentence goes to whom it was begun for, even if
  the user turns to everyone before it ends. A new node starts with everyone.
- **Who confirmed.** A message for one node is *received* only when that node itself
  confirmed it. The Meshtastic SDK counts a message as delivered as soon as any node
  passed it on, so `MeshtasticRadio` reads who confirmed from the SDK's routing reports.
- **The look of the website.** The app does not take its colours from the wallpaper.
  It has its own for day and night. The picture of a voice draws one stroke for each of
  its 192 values. It is personal like the profile: shown, never logged.
- **Half duplex.** While speech plays and for 300 ms after it, `HalfDuplexGate` makes
  the listener throw away what the microphone hears. The phone would
  otherwise send everything it speaks. It does not help against another phone
  that speaks in the same room: use headsets, or let only one of them listen.
- **One thread for state.** All state of the node is confined to the main thread.
  Recognition, synthesis, playback and storage have their own.
- **No restart by the system.** Android does not let a service that it restarts in
  the background use the microphone. `VoiceService` therefore is not sticky, and
  stays stopped until you open the app.
- **Messages are hostile.** Anyone can send text to the mesh. `SpeechText` removes
  everything that the speech engine would take for a command, and `DisplayText`
  everything that could disturb the screen.
- **Calls and other sounds.** Speech goes on under the sound of a notification. During
  a call, or while another app needs the loudspeaker for itself, messages wait for up
  to five minutes. The app asks for the loudspeaker every five seconds and then speaks
  an interrupted message again from its beginning. What is too old by then, or more
  than the 20 newest, is marked *Not spoken* in the list.
- **Short transcripts.** Moonshine goes through everything since the start of its
  stream on every update. `RenewingRecognizer` starts a new stream after about 50
  utterances, at a moment of silence.
- **Pace.** `MeshtasticRadio` leaves 2.5 seconds between two texts, because firmware
  since 2.7 drops a faster one. A long message therefore takes a while to leave. Control
  packets do not wait.
- **First message.** The first message of a node waits up to ten seconds for its
  voice, and is spoken in a neutral one if none arrives.

## Permissions

| Permission | Why |
|---|---|
| `BLUETOOTH_SCAN`, `BLUETOOTH_CONNECT` | To find the radio and talk to it. Declared as not used for location |
| `BLUETOOTH`, `BLUETOOTH_ADMIN`, `ACCESS_FINE_LOCATION`, `ACCESS_COARSE_LOCATION` | The same on Android 11 and older, which treat a scan as a way to locate the phone. Not requested on newer ones |
| `RECORD_AUDIO` | To hear you while you hold the talk button or lock it, and to record your voice. Asked for when you record your voice, or when the node first starts. Without it you can type |
| `POST_NOTIFICATIONS` | To show that the node runs and whether the microphone is on, with a button to stop it |
| `FOREGROUND_SERVICE` and its types for connected devices, microphone and data sync | To keep the node or a download running while the app is not on the screen |
| `WAKE_LOCK` | To keep working while the screen is off |
| `INTERNET` | To download models, and for nothing else |

## Privacy

- Recordings are never written to storage. What you say exists as sound only until it
  is recognised, and your voice sample only until its profile is made.
- Your voice profile, 112 bytes, is in the app's private storage and excluded from
  backups and transfers to a new phone. You can delete it at any time.
- Nobody gets your profile by default. Even when shared, others can keep it after you
  withdraw it. See section 7 of the [protocol](../core/protocol.md).
- Messages and the voices of others are kept in memory only.
- Release builds log neither messages nor profiles.
- Anyone with the channel key can read your messages to everyone and can send some in
  your name. A familiar voice is no proof of who is speaking.
- A message to one radio is encrypted by your radio with the public key of that radio,
  if it knows that key. If it does not, the message is not sent, and the app says so. A
  radio that runs as a licensed amateur station encrypts nothing: the app says before
  you talk that everyone on the channel can read such a message.
- The app shows the names of other radios and when yours heard them. It does not read
  where they are.

## Testing

```bash
./gradlew :lib:protocol:test testDebugUnitTest lintDebug spotlessCheck
```

`lib/protocol` runs every vector and scenario in [`../core`](../core). `lib/radio` runs
the real Meshtastic SDK against its simulated radio. `app` runs whole nodes over a
simulated mesh that loses packets.

`ScreensTest` draws every screen in every state, by day and by night, with made-up
content, and writes the pictures to `app/build/screens/`. Some screens are also drawn
for a phone on its side, where the setup scrolls as a whole and the welcome has no
picture. It fails when a screen cannot be drawn. Whether a screen looks right is for
people to judge: look at the pictures after changing one.

`NativeEngineTest` speaks with the real engine through the JNI layer. It is skipped
unless it finds a build of the library for your machine, and the models:

```bash
cmake -S ../native/jni -B /tmp/lv -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/lv --target loravoice_tts
LORAVOICE_JNI_DIR=/tmp/lv/native LORAVOICE_MODELS_DIR=/path/to/models \
    ./gradlew :lib:tts:testDebugUnitTest
```

Not covered by any test: the microphone, loudspeaker, Bluetooth, Moonshine, services,
permission questions, and what happens when a screen is touched: holding the talk
button, sliding to the lock, the keyboard. They need a phone. See the
[field test](../docs/field-test.md).

## Troubleshooting

**No radio is found.** Switch Bluetooth on, and disconnect the radio in the Meshtastic
app: a radio talks to one phone at a time. On Android 11 and older, location has
to be switched on too. Android allows only a few searches in half a minute: if *Look
again* finds nothing at once, wait and try again.

**Android asks for a PIN.** It is on the screen of the radio while Android asks. A radio
without a screen uses 123456, unless its owner chose another one in the Meshtastic app.

**"Connecting to the radio" does not end.** The radio has not answered yet, and the app
keeps trying. Check that it is on, near, and not connected to another phone.

**"Not sent" and "Not confirmed".** *Not sent* means that the radio did not take the
message, mostly because it is not connected. *Not confirmed* means that it was sent, but
no other node reported hearing it.

**"Heard by another node" under a message to one radio.** Another radio passed the
message on, but the one it was for has not confirmed it. It turns into *received* if
that radio confirms within five minutes.

**"Your radio does not know the key of that radio yet."** Radios learn each other's
public keys from their announcements, which can take a while after they first meet.
Until then nothing can be sent to that radio alone.

**The radio does not answer.** Check the PIN, and that the firmware of the radio is
current. If Android remembers a wrong PIN, remove the radio in the Bluetooth settings of
Android and connect again.

**Nothing is sent when I talk.** The microphone is on only while the large button is
held, or after the lock was pressed. The words appear above the button as they are
recognised.

**Everyone speaks in the same voice.** The others have to run LoRa-Voice, have recorded
a voice and share it. After a lost request the app waits at least five minutes before
it asks again, and it asks only when a message arrives.

**"This phone cannot speak messages."** The processor is too old. See
[Requirements](#requirements).

**It stopped by itself.** Some manufacturers end background apps in spite of the
notification. Exempt the app from battery optimisation in the Android settings.

## Licence

GNU General Public License, version 3 or later, like the Meshtastic SDK that the app is
built on. Moonshine's code and the models listed in this app are under the MIT licence,
ZONOS3-Mini is under the Apache License 2.0. The fonts Overpass and Overpass Mono in
`app/src/main/res/font/` are under the
[SIL Open Font License 1.1](app/src/main/assets/licenses/Overpass-OFL.txt).
