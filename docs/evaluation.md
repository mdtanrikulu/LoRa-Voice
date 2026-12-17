# Voice evaluation

This is the measurement behind the decision to send a voice as 192 one-byte
numbers. It answers one question: how much of a voice survives in one packet?

## Method

Eight English voices from the ZONOS3-Mini default set each spoke two sentences,
16 clips per condition, with the same seed and sampling settings:

- **Reference clip**: the model hears codec tokens of the whole recording, its
  highest-fidelity mode. The tokens of 10 seconds take about 2.2 kB when packed.
- **Embedding**: the 192 numbers as 32-bit floats, 768 bytes.
- **Voice profile**: the same numbers after the quantisation in
  [section 3.1 of the protocol](../core/protocol.md#31-voice_profile), 208 bytes
  as a complete packet.

*Similarity* is the cosine between the speaker embedding of the generated speech
and that of the original recording. *Word error rate* compares a Moonshine
transcript of the generated speech with the input text.

## Results

| Condition | Similarity, mean | Similarity, worst | Word error rate |
|---|---|---|---|
| Reference clip | 0.770 | 0.666 | 5.7 % |
| Embedding | 0.795 | 0.673 | 6.3 % |
| Voice profile | 0.811 | 0.696 | 5.8 % |

For scale, recordings of two *different* speakers in this set have a mean
similarity of 0.06 and at most 0.26. Quantising changes an embedding very little:
the cosine between the original and the decoded values is at least 0.99997.

On four ARM server cores the first audio was ready after 0.40 s on average, and
generating took 0.63 s per second of speech.

## Limits

- The sample is small. Differences between the three rows are noise; the result
  is that the profile is **not worse**, not that it is better.
- The similarity score comes from the encoder that also produces the embedding,
  which may favour the last two rows. An independent speaker verifier and a
  listening test would be stronger evidence.
- English only, with clean studio recordings. Phone microphones and other
  languages were not measured.
- Speed on phones was not measured by this project.
