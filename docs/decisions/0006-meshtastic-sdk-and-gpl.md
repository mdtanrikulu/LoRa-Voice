# 6. Use the official Meshtastic libraries and the GPL

**Context.** Talking to a Meshtastic radio takes a handshake, configuration
download, acknowledgement tracking and reconnection, and the protocol evolves with
the firmware. Meshtastic publishes libraries for Python and Kotlin under the GPL,
version 3.

**Options.** Use those libraries and license our implementations compatibly, or
maintain our own client under a licence of our choice.

**Decision.** Use the official libraries. Everything in this repository is
GPL-3.0-or-later except `core/`, which is Apache-2.0.

**Consequences.** Less code, and it follows the firmware. Apps built from this
repository must be distributed under the GPL. The specification, test vectors and
model registry can still be used in closed-source implementations. The Kotlin SDK
has not reached 1.0, so updates can need code changes.
