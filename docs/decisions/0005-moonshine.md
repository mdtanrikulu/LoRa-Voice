# 5. Use Moonshine for speech recognition

**Context.** Recognition must run offline, keep up with speech on a phone, and
tell us when a sentence has ended.

**Options.** Whisper covers the most languages but works on fixed 30-second
windows. Parakeet and Nemotron are more accurate and several times larger.
Moonshine's streaming models process audio while the user speaks.

**Decision.** Moonshine's official libraries for Python and Android, with the
Small Streaming English model as the default: 123 million parameters and 7.84 %
word error rate on the Open ASR leaderboard, by the vendor's figures.

**Consequences.** Both platforms use the same models, and voice activity detection
comes with the library. Fewer languages can be dictated than can be spoken.
Recognition is local to a device, so it can be replaced without touching the
protocol.
