# Field test

Automated tests cannot cover radios, microphones and loudspeakers. Run this
checklist before a release and attach the result to it. Use a private channel and
obey the transmission rules of your region.

**Record:** date, commit, both devices and operating systems, radios, firmware,
region, preset, distance, number of hops.

## Two nodes, side by side

| # | Do | Expect |
|---|---|---|
| 1 | Start both, sharing off. Speak on A. On Android, hold the talk button while speaking, here and below. | B shows the text and speaks it in the neutral voice. |
| 2 | Read the text in a plain Meshtastic app on the same channel. | The text is readable. No binary messages appear. |
| 3 | Turn sharing on at A, restart B, speak on A. | B speaks in A's voice within a few seconds of the first message, and at once from the second. |
| 4 | Put A in another room, or use a headset there. Let B speak a message through its loudspeaker with its microphone on. On Android, lock the microphone on for this. | B does not send what it has just spoken. |
| 5 | Speak for 30 seconds without pausing. | Several messages arrive in order, at least 2.5 seconds apart. None is missing, and nothing is cut inside a word. |
| 6 | Turn the internet off on both and repeat step 3. | No difference. |
| 7 | Turn sharing off at A and restart B. Speak on A. | B uses the neutral voice. |

## Distance and loss

| # | Do | Expect |
|---|---|---|
| 8 | Repeat step 3 at the edge of reception. | A profile arrives complete or not at all. At most three requests are sent in a day. |
| 9 | Repeat step 3 with a relay between A and B, out of direct range. | It works with a longer delay. |
| 10 | Switch B's radio off and on during a conversation. | B reconnects by itself. |

## Phone

| # | Do | Expect |
|---|---|---|
| 11 | Lock the microphone on, lock the screen and talk for 10 minutes. | The service keeps running, and the notification says that the microphone is on. |
| 12 | Receive a call during playback. | Playback stops. Within about 5 seconds after the call, the message is spoken again from its beginning. Messages that waited more than 5 minutes are marked "Not spoken". |
| 13 | Let another app play a notification sound during playback. | Speech continues. |
| 14 | Turn the phone while recording your voice. | The recording continues. |
| 15 | On Android 10 or 11, lock the screen, take the radio out of reach for a minute and bring it back. | The phone reconnects. Not certain: these versions may demand the location permission for it. |
| 16 | Note the time from receiving a text to hearing it, and battery use over an hour. | Record the values. |

## Android: setup

Start with a phone on which the app was never installed, and a radio that this phone has
never met.

| # | Do | Expect |
|---|---|---|
| 17 | Open the app with the radio switched off. Go on to the radio step and allow Bluetooth. | The app looks for radios. After about 8 seconds it says that none was found yet and lists what to check. |
| 18 | Switch Bluetooth off in Android. | The list says that Bluetooth is off, with a button that switches it on. |
| 19 | Switch the radio on. | It appears in the list with its name within a few seconds, without pressing anything. |
| 20 | Choose it and press *Connect*. | Android asks for the PIN, the one that the app describes. After it, the screen says that the radio is connected. |
| 21 | Enter a wrong PIN on a second attempt, after removing the radio in the Bluetooth settings of Android. | The screen says that the radio does not answer and offers to try again. |
| 22 | Download the models over Wi-Fi. Leave the app during the download and come back. | The download goes on, with a notification, and the screen shows how far it is. |
| 23 | Record your voice. Refuse the microphone the first time. | The app says that it needs the microphone and how to allow it. After allowing, the ring fills as you talk, and *Finish* works from 10 seconds on. |
| 24 | Press *Hear it* on the screen that shows the voice. | After a few seconds a sentence is spoken in your voice. Pressing again stops it. |

## Android: talking

| # | Do | Expect |
|---|---|---|
| 25 | Hold the talk button, say a sentence, let go at its last word. | The words appear while you talk. The whole sentence is sent, its first and its last word included. |
| 26 | Talk without holding the button. | Nothing appears and nothing is sent. Android shows no microphone indicator. |
| 27 | Hold the button and slide to the lock. Let go and talk. | The microphone stays on and the notification says so. Pressing the button or the lock switches it off. |
| 28 | Hold the button while a message is spoken. | Speech stops at once. *Again* on that message speaks it once more. |
| 29 | Take the radio out of reach while the microphone is locked on. | The button turns grey and the screen offers advice. Back in reach, it reconnects by itself. |
| 30 | Press the keyboard button, type more than 200 bytes and send. | The count below the text follows what is typed and says how many messages it takes. They arrive in order. |
| 31 | Switch TalkBack on. Move to the talk button and double-tap it. | TalkBack reads what the button does. The double tap locks the microphone on, and the next one switches it off. |
| 32 | Set the font size of Android to its largest, turn the phone on its side, and go through all screens. Repeat in the dark theme. | Nothing is cut off or unreachable. Texts can be read against their background. |
| 33 | Press *Stop* in the settings, and in the notification. | The node stops, the notification goes, and the button offers to start again. |

## Android: talking to one radio

Needs a third radio C on the same channel, with any Meshtastic app. A is the phone with
LoRa-Voice.

| # | Do | Expect |
|---|---|---|
| 34 | Press the people button at the top. | The radios that A's radio has heard are listed with their names, numbers and when they were heard. A's own radio is not among them. |
| 35 | Choose B. Hold the talk button and say a sentence. | A bar above the button names B. B shows and speaks the message, marked as one to it alone. C shows nothing. At A the message turns to *received*. |
| 36 | Read that message in a plain Meshtastic app on B's radio. | It is among the direct messages from A, not in the channel. |
| 37 | Send A a direct message from a plain Meshtastic app. | A shows it as *to you alone* and speaks it. *Reply* under it brings up the bar with the name of the sender. |
| 38 | Press *Everyone* on the bar and talk. | The bar goes. B and C both get the message. |
| 39 | Choose B, begin a sentence with the microphone locked on, press *Everyone* in the middle of it, and finish. | The whole sentence goes to B alone. The next one goes to everyone. |
| 40 | Switch B's radio off and send to B alone. | The message says *not confirmed*, or *heard by another node* if a third radio passed it on. It never says *received*. |
| 41 | Choose a radio whose key A's radio does not have, for example after resetting the node list of A's radio and before B has announced itself again. | The list and the line under the talk button say that the key is missing. A message is marked as not sent for that reason, and nothing goes out. |
| 42 | With a radio in licensed amateur mode at A, choose B. | The list and the line under the talk button say that everyone on the channel can read the message. B gets it as one to it alone. |
