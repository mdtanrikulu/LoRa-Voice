# 7. Send a voice with four bits per value

**Context.** A voice is 192 numbers. Drafts of version 2 sent them as one byte each, in a
packet of 208 bytes. It is the longest packet of the protocol by far, and the one that is
most easily lost: on Long Slow it took 13.8 s per hop. Version 2 has not been released, so
the format can still change without harm.

**Options.** Time on air is per hop.

| Bits per value | Packet | Long Fast | Long Slow | Voice |
|---|---|---|---|---|
| 8 | 208 bytes | 2.1 s | 13.8 s | as good as unquantised |
| **4** | **112 bytes** | **1.3 s** | **8.8 s** | no measurable difference to 8 bits |
| 3 | 88 bytes | 1.2 s | 7.5 s | more misheard words, less alike |

**Decision.** Four bits, with sixteen equal steps. The largest value lies 8.75 steps from
zero and what is beyond the eighth is clipped, which gave the highest mean similarity over
all sample voices. There is one encoding, and the draft encoding is no longer valid.

**Consequences.** A voice takes about a third less time on air. Every digit of a
packet in hexadecimal is one value. Voices recorded with a draft have to be recorded
again. [The evaluation](../evaluation.md) has the measurements.
