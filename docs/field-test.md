# Field test

Automated tests cannot cover radios, microphones and loudspeakers. Run this
checklist before a release and attach the result to it. Use a private channel and
obey the transmission rules of your region.

**Record:** date, commit, both devices and operating systems, radios, firmware,
region, preset, distance, number of hops.

## Two nodes, side by side

| # | Do | Expect |
|---|---|---|
| 1 | Start both, sharing off. Speak on A. | B shows the text and speaks it in the neutral voice. |
| 2 | Read the text in a plain Meshtastic app on the same channel. | The text is readable. No binary messages appear. |
| 3 | Turn sharing on at A, restart B, speak on A. | B speaks in A's voice within a few seconds of the first message, and at once from the second. |
| 4 | Put A in another room, or use a headset there. Let B speak a message through its loudspeaker with its microphone on. | B does not send what it has just spoken. |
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
| 11 | Lock the screen and talk for 10 minutes. | The service keeps running. |
| 12 | Receive a call during playback. | Playback stops. Within about 5 seconds after the call, the message is spoken again from its beginning. Messages that waited more than 5 minutes are marked "Not spoken". |
| 13 | Let another app play a notification sound during playback. | Speech continues. |
| 14 | Turn the phone while recording your voice. | The recording continues. |
| 15 | On Android 10 or 11, lock the screen, take the radio out of reach for a minute and bring it back. | The phone reconnects. Not certain: these versions may demand the location permission for it. |
| 16 | Note the time from receiving a text to hearing it, and battery use over an hour. | Record the values. |
