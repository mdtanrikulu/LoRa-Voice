# LoRaVoiceCore

The parts of the iPhone app that need nothing of Apple, as one Swift package with six
libraries. They build and are tested on Linux as well as on a Mac.

| Library | Contents | Counterpart in Kotlin |
|---|---|---|
| `LoRaVoiceProtocol` | the protocol of [`core/protocol.md`](../../core/protocol.md) | [`android/lib/protocol`](../../android/lib/protocol) |
| `LoRaVoiceRadio` | the phone's side of the conversation with a Meshtastic radio, without the Bluetooth under it | [`android/lib/radio`](../../android/lib/radio) and what it uses of Meshtastic's library |
| `LoRaVoiceNode` | the node, which connects ear, mouth and radio, and the station, which runs node and radio together | `VoiceNode` in [`android/app`](../../android/app) |
| `LoRaVoiceListening` | what goes on between the microphone and the speech recognition, without either | [`android/lib/stt`](../../android/lib/stt) |
| `LoRaVoiceSpeaking` | the cleaning of a message before it is spoken, and numbers as words | `SpeechText` and `NumberSpeller` in [`android/lib/tts`](../../android/lib/tts) |
| `LoRaVoiceModel` | what the screens of the app show and what the user can do, without the screens; the model files and their download; the user's voice | the view models, `models/` and `voice/` in [`android/app`](../../android/app) |

## The protocol

| File | Contents |
|---|---|
| `ControlPacket.swift`, `VoiceProfile.swift` | the packets of section 3, and a voice in 112 bytes |
| `TextMessages.swift` | splitting text into messages of at most 200 bytes, section 6 |
| `ProfileSession.swift` | the exchange of profiles of section 4, as a state machine without a clock, threads or radio |
| `HalfDuplexGate.swift` | the rule that keeps a device from hearing itself, section 4.4 |
| `DisplayText.swift` | cleaning of text from the radio before it is shown, section 7 |
| `NodeId.swift`, `VoiceModels.swift` | node numbers and the registry of voice models |

## The radio

Meshtastic has no library for Swift, so `MeshClient` does what the Android app leaves to
Meshtastic's: it asks the radio for its configuration and its nodes when a connection
comes up, keeps the list of nodes, sends texts at least two and a half seconds apart,
and tells what became of each: confirmed by its receiver, heard by another node, not
confirmed, or refused for lack of a key. What arrives is passed on if it is for this
node on the channel in use. A control packet that is not encrypted for this node alone
is left out if the radio knows the key of its sender.

It is a state machine like the node, and used the same way: the app has the Bluetooth
connection, hands in what happens there (`linkUp`, `fromRadio`, `linkDown`) and what
the node wants sent, and carries out the effects (`toRadio`, `received`, `delivery`
and so on). It writes a heartbeat to the radio every 30 seconds, as Meshtastic's
library does, so that the radio does not go to sleep. That goes over Bluetooth only and
never on the air.

`MeshWire.swift` reads and writes the messages of
[`meshtastic/protobufs`](https://github.com/meshtastic/protobufs), reduced to the
fields that are used, and `Protobuf.swift` their wire format. Fields that it does not
know are skipped, and what is malformed is dropped.

The Bluetooth under it is in [`ios/app`](../app). With it, the first version of the app
connected to a radio.

## The node

`VoiceNode` decides what a node does: whom a sentence goes to, when a message is spoken
and in which voice, how long the first message of somebody waits for their voice, what
happens while the user talks or another app has the loudspeaker, and what is shown as
delivered.

It is a state machine, like the session of the protocol. An app hands it every event
with the time, and gets back what to do:

```swift
let node = VoiceNode(neutralVoice: neutral, canListen: true, prepare: { text in text })

for effect in node.handle(.received(message, radio: state), nowMillis: now) {
    switch effect {
    case .sendText(let id, let text, let to): ...      // then .textTaken or .textRefused
    case .sendControl(let to, let packet): ...
    case .listen(let microphoneWanted): ...            // then .microphone, .heard
    case .wantMicrophone(let isWanted): ...
    case .speak(let utterance, let text, let voice): ... // then .spoken
    case .stopSpeaking(let utterance): ...
    }
}
// If nothing else happens before node.wakeAt, hand in .wake then.
```

`NodeEvent.swift` lists the events and effects, `NodeState.swift` what the node shows:
`messages`, `sound`, `talk`, `voices` and `target`. The node is not thread safe: one
event at a time.

## The station

`Station` is the radio client and the node as one machine, and what an app uses. It
passes what the node wants sent to the client and what the client receives to the node,
each in its order, and wakes whichever of the two is due. What is left for the app is
what needs the phone: Bluetooth, the microphone, the loudspeaker and the screen.

```swift
let station = Station(neutralVoice: neutral, canListen: true, prepare: { text in text })

for effect in station.handle(.fromRadio(bytes), nowMillis: now) {
    switch effect {
    case .toRadio(let bytes): ...                      // write to the radio
    case .restartLink, .closeLink: ...                 // drop the connection
    case .listen, .wantMicrophone: ...                 // the ear
    case .speak, .stopSpeaking: ...                    // the mouth
    }
}
// If nothing else happens before station.wakeAt, hand in .wake then.
```

It shows what its parts show: `radio`, `nodes`, `messages`, `sound`, `talk`, `voices`
and `target`.

## Listening

| File | Contents |
|---|---|
| `SpeechRecognizer.swift` | what a recogniser is: it gets audio, 16 000 samples a second, and says what it heard so far (`partial`) and what is complete (`final`) |
| `RenewingRecognizer.swift` | starts a recogniser afresh in a pause after 50 utterances, and after 100 at the latest. Moonshine goes through everything since its start again and again, and gets slower and slower otherwise |
| `Intake.swift` | cuts what the microphone records into pieces of 512 samples (`Chunker`), notes where audio is missing, because the recogniser could not keep up or the app was speaking (`Intake`), and ends an utterance there instead of joining what does not belong together (`Utterances`) |

The app adds the microphone and Moonshine, each on a thread of its own.

## Speaking

| File | Contents |
|---|---|
| `SpeechText.swift` | what a message becomes before the engine gets it: the characters and words that the engine gives a meaning of its own are taken out, numbers become words, and a message with nothing left to say is not spoken. It does what `SpeechText` of the Android app does, character for character |
| `NumberSpeller.swift` | numbers as words of a language, with the rules that come with the system |

The engine itself is not here. It is the package in [`native/`](../../native/README.md), which the
app uses directly.

## The model

`AppModel` is the app without its screens, Bluetooth, microphone, loudspeaker and files: it runs a
station, keeps the radio that the user chose, and says what there is to show. [`ios/app`](../app)
adds what needs the iPhone.

| File | Contents |
|---|---|
| `AppModel.swift` | looking for radios, trying one out and keeping it if it answers, connecting again, the channel, sending, whom the user talks to, whether the setup is done; the microphone, the language that is spoken, the models, and what the mouth is asked to speak |
| `OwnVoice.swift` | the user's own voice: recording it, making a voice of the recording, keeping and deleting it, hearing a sentence in it, and who may have it |
| `RadioLink.swift` | what the model needs from outside: a connection to a radio (`RadioLink`), settings that outlive the app (`SettingsStore`) and a call at a time (`Waker`) |
| `Ear.swift` | what else it needs: the microphone with the speech recognition (`Ear`), and the model files of the phone (`ModelShelf`) |
| `Mouth.swift` | and for speaking: the speech engine with the loudspeaker (`Mouth`), the microphone for a recording of the user (`Recorder`), and the place of the user's voice (`VoiceStore`, as a file in `FileVoiceStore`). `VoiceTake` is what a recorder keeps of what the microphone hands over: nothing from while the app speaks, and a minute at most |
| `ModelCatalog.swift` | the list of speech recognition models, read from the JSON of the Android app, and the voice model, read from [`core/models.json`](../../core/models.json). Both are refused unless every file has a plain name, a size, a checksum and an address that begins with `https`, and the voice model unless it has exactly one file for each of its three roles |
| `ModelStore.swift` | where the files of a model are. A file gets its name only after its size and its SHA-256 were found right, so that what has the name is whole. Files that the user chose are recognised by their size and checksum, whatever their names |
| `Installer.swift` | gets what is missing, file after file. What is there of a file is kept, and the server is asked for the rest. 100 MB of the phone stay free |
| `TalkMode.swift` | what the talk button does, which follows from the radio, the microphone and what is being spoken |
| `Feed.swift` | the conversation in the order it is shown, with the moment a voice arrived, and how much of a message a text fills |
| `People.swift` | who is on the list of people, who can read a message for one node, how long ago a node was heard |
| `Texts.swift`, `VoiceTexts.swift` | the words of the app, the ones of the Android app; names from radios are cleaned here |
| `Pictures.swift`, `PathData.swift` | the numbers of the pictures, the ones of the Android app and the website: the hills, the mark and the icons, and the reading of their outlines, arcs included |
| `Models.swift` | the neutral voice of [`core/models.json`](../../core/models.json), which a test keeps the same |

A radio becomes the radio of the app only after it has answered. While one is tried out, the radio
that the app has is let go of, because a phone talks to one radio at a time; if the new one does not
answer, the app goes back to the old one.

The station is told that the phone can listen. Whether it may is the model's business: what the
station asks of the ear waits until the user has allowed the microphone, and is answered with
"the model is missing" until the model of the language is there, which the node asks about again
every five seconds. The ear is stopped when the language changes or its model is deleted, and what
was heard until then is sent.

The station is told that the phone can speak once the voice model is there and the processor can
run the engine, and that it cannot when the model is deleted: then messages are shown and not
spoken, and the mouth lets go of the model before its files go. What the station wants spoken is
passed to the mouth with the places of the model's files, after the text went through `SpeechText`
with the numbers in the language that the user speaks.

A recording of the user is at least ten seconds and at most sixty. While it runs, the station
neither listens nor begins to speak. The recording goes to the mouth, which makes 192 numbers of
it, and those become a voice of 112 bytes, which is stored and from then on what the station gives
to those who may have it: nobody, until the user chooses otherwise. A sentence in the user's voice
has a number below zero, so that the station, which numbers what it has spoken from one, never
takes its end for the end of a message.

Its tests play Bluetooth, the radio, the ear, the mouth, the recorder and the server, in time that
passes only when a test says so. The files they write are in a temporary directory.

## Test

Swift 6.0 or newer:

```bash
cd ios/core
swift test
```

The tests of the protocol replay [`core/test-vectors.json`](../../core/test-vectors.json)
and [`core/session-scenarios.json`](../../core/session-scenarios.json), which every
implementation has to pass, and repeat the other tests of the Kotlin library. They find
the files relative to their own place in the repository. Set `LORAVOICE_CORE` to use
another directory.

The tests of the radio compare with bytes from Meshtastic's own library for Python:
[`Fixtures/meshtastic.json`](Tests/LoRaVoiceRadioTests/Fixtures/meshtastic.json) holds
38 messages from a radio and 7 to it. Messages that are read have to give the right
values, and messages that are written have to have the same bytes. The client is then
tested against a radio that answers with these messages. After adding a message to
`MeshWire.swift`, add it to the script and run it again:

```bash
pip install meshtastic
python3 ios/core/tools/make_radio_fixtures.py
```

The tests of the node are those of the Kotlin node, with simulated radios, an ear and a
mouth in virtual time (`World.swift`, `Fakes.swift`), and some for what only a node
driven by events has to get right.

The tests of the station run several of them against radios that speak Meshtastic's
messages (`FakeDevices.swift`): what one says is spoken on the other side, a voice
travels on request, a message for one node reaches that node alone, and a phone that
was away gets what its radio kept for it.

The tests of listening repeat those of the Kotlin library where the code is the same,
and add some for the pieces that the Kotlin listener has in one thread. The tests of
speaking are those of the Kotlin library. Two tests of the model read the lists of models
of the iPhone app, and fail unless the speech recognition models are those of the Android
app and the voice model is that of `core/models.json`, byte for byte.

All of them were run on Debian 12 on ARM with Swift 6.4.4. They have not been run on a
Mac. Xcode has built the package as a part of the app.

## Differences from the Kotlin code

- Node numbers and profile ids are `UInt32`, model ids `UInt16`, bytes `[UInt8]`.
- `ControlPacket` is an enum with one case for each kind of packet.
- A mistake of the caller stops the program with a precondition, where Kotlin throws
  `IllegalArgumentException`: a model id of 0 or an embedding of the wrong length in
  `VoiceProfile.encode`, a limit below 4 in `TextMessages.split`, and an end of
  playback without a start in `HalfDuplexGate`. What comes from the radio never does.
- A Swift string cannot hold half of a surrogate pair, so `TextMessages.split` has
  nothing to refuse there.
- The Kotlin node runs as coroutines and waits by itself. The Swift node has no clock
  and no threads: it gets the time with every event and says when it wants to be woken.
  That makes every test repeatable without a test scheduler, which Swift lacks.
- One test is set up differently. In Kotlin, forty messages that arrive at the same
  moment are all taken in before the node decides what to speak. Here each is an event
  of its own, so the test lets them arrive while another message is being spoken.
- A message from the radio does not show its text or payload when it is printed, and
  an effect holds a voice as a `VoiceProfile`, which does not show itself either.
- The messages of Meshtastic are read and written by code of our own for the few fields
  in use, where Kotlin has code generated from all of Meshtastic's definitions.
- A text that the radio refuses at once for lack of the receiver's key is reported as
  that. The Android app reports this case as not confirmed.
- The Kotlin listener is a thread that takes audio from a queue. Here that is three
  values without a thread, which the app calls from its own: `Chunker`, `Intake` and
  `Utterances`.
- The checksum of a file is handed to `ModelStore` as a function, because SHA-256 comes
  from Apple's CryptoKit on an iPhone. The tests use one of their own.
- The Kotlin app loads the speech engine when its node starts. Here the node runs from
  the start, also without the voice model, and is told when the phone can speak and when
  it no longer can.
