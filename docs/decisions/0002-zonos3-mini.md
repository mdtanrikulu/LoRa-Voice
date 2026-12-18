# 2. Use ZONOS3-Mini for speech synthesis

**Context.** The voice must fit in one Meshtastic packet, and synthesis must run
offline on a laptop or phone CPU under a licence that allows redistribution.

**Options.** Sizes are for a 10-second voice sample.

| Model | Voice data | Packets | Why not |
|---|---|---|---|
| **ZONOS3-Mini** | 192 numbers, any sample length | 1 | chosen |
| Pocket TTS | about 4 kB (125 × 32 values, one byte each) | 19 | many packets; the best alternative for weak devices |
| NeuTTS Nano | 1 kB | 5 | 45 tokens/s on a mid-range phone, 50 needed for real time; revenue limit in the licence |
| MOSS-TTS-Nano | codec tokens | several | its README said the repository was not yet licensed for redistribution |
| Fish Speech S1-mini | 2.7 kB packed | 13 | large; non-commercial weights |

**Decision.** ZONOS3-Mini with its speaker-embedding input. Weights are
Apache-2.0, the runtime is MIT and has no Python dependency, and it covers 43
languages. [The evaluation](../evaluation.md) found the one-packet voice no worse
than the model's reference-clip mode.

**Consequences.** Models take 1.16 GB of storage, and a phone needs several
gigabytes of free memory. [Decision 8](0008-smaller-model-files.md) reduced both.
The model registry in the protocol leaves room for lighter models under their own ids.
