# 3. Give out voice profiles only on request

**Context.** Broadcasting a voice at start-up is simple, but it hands biometric
data to everybody in range, reaches nobody who arrives later, and spends airtime
on nodes that cannot use it.

**Decision.** A receiver asks for a profile after it hears a text from somebody
whose voice it lacks, and the answer goes to that node alone. Sharing is off until
the user turns it on. Unsolicited profiles are ignored.

**Consequences.** The first message from a new voice may be spoken in the neutral
voice, or a few seconds late. Nodes need a small state machine with retry limits,
which `core/session-scenarios.json` tests. Turning sharing off reaches other nodes
when they next check, within a day of use, but cannot force them to forget.
