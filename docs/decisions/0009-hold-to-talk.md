# 9. Hold to talk

**Context.** The first version of the app listened from *Start* to *Stop* and sent every
sentence it recognised. That is a hot microphone: words not meant for the radio went on
the air, and a channel with several such phones filled up. People know walkie-talkies,
where nothing is sent until a button is held.

**Options.** Keep listening all the time; listen all the time but ask before sending each
sentence; or hold a button to talk. Asking before each sentence needs the eyes and a hand
for every message, which is worse than a walkie-talkie in both respects.

**Decision.** The microphone is off until the user holds the talk button, and off again
when they let go. What was said until then is still recognised and sent. A lock next to
the button keeps the microphone on, which is the old behaviour: for a phone in a pocket
with a headset, and for people who cannot hold a button. Pressing the button once, as a
screen reader does, switches the lock. While the lock is on, the notification says that
the microphone is on. Holding the button also stops a message that is being spoken, like
cutting in on a walkie-talkie. That message is not spoken again by itself; every message
has a button to hear it again.

Nothing of this is visible on the radio, so the protocol is unchanged.

**Consequences.** Nothing is sent by accident, and the app can say truthfully when the
microphone is in use. The first message after a start needs a deliberate press. The
recogniser stays loaded while the node runs, so that the first word after a press is not
lost; its memory is used also while nobody talks. Words that are spoken in the moment the
button is pressed can still be cut off at the start: `docs/field-test.md` has a step for
it. A message that somebody cut off may have been important, and the app only marks it by
keeping the *Again* button.
