# 1. Send text and a voice profile, not audio

**Context.** Meshtastic's default preset, Long Fast, carries about 1 kbit/s in
theory, shared by everyone in range and repeated by every relay. A packet holds
at most 232 bytes of data if it goes to everyone, and 220 if it is encrypted for one node.

**Options.**

| Approach | 5 seconds of speech | Sender's voice |
|---|---|---|
| Codec 2 at 1.3 kbit/s | 813 bytes, 4 packets | poorly |
| Neural codec at 0.9 kbit/s | 563 bytes, 3 packets | yes |
| Text | about 70 bytes, 1 packet | no |
| Text, plus a voice profile sent once | about 70 bytes, 1 packet | yes |

**Decision.** Transcribe on the sender, synthesise on the receiver, and transfer
a 208-byte voice profile once per pair of nodes. Since [decision 7](0007-four-bits-per-value.md)
it has 112 bytes.

**Consequences.** A sentence costs one packet, and people without LoRa-Voice can
read it. Every device needs a speech recogniser and a synthesiser. Recognition
errors are spoken with full confidence, and laughter, tone and urgency are lost.
