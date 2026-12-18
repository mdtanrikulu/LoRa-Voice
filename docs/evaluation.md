# Voice evaluation

These are the measurements behind two decisions: to send a voice as 192 numbers of four
bits each, and to use smaller model files than the published ones. The question in both
cases is how much of a voice survives.

## Method

Seventeen of the sample voices that come with ZONOS3-Mini each spoke three English
sentences, 51 clips per condition, with the same seeds and sampling settings. Thirteen
voices are English. The other four are German, Hindi, Korean and Spanish.

- *Similarity* is the cosine between the generated speech and the original recording,
  as judged by two speaker verifiers that have nothing to do with ZONOS3-Mini:
  WeSpeaker ResNet34 and CAM++. 1 is identical.
- *Word errors* compare a Moonshine transcript of the generated speech with the input.

For scale, two recordings of *different* English voices in this set have a mean
similarity of 0.10 with both verifiers. The most alike pair reaches 0.66 and 0.63.

## How many bits a voice needs

With the smaller model files, 39 clips of the English voices:

| Voice sent as | Packet | Similarity, ResNet34 | Similarity, CAM++ | Word errors |
|---|---|---|---|---|
| 32-bit floats | 784 bytes | 0.753 | 0.767 | 6.6 % |
| 8 bits per value, used in drafts | 208 bytes | 0.752 | 0.760 | 6.6 % |
| **4 bits per value**, [as specified](../core/protocol.md#31-voice_profile) | **112 bytes** | **0.750** | **0.757** | **6.1 %** |
| 3 bits per value | 88 bytes | 0.739 | 0.749 | 8.8 % |

- Between 4 and 8 bits there is no measurable difference: −0.002 and −0.003, with 95 %
  intervals that reach from −0.017 to +0.013.
- Compared with the unquantised voice, 4 bits cost between nothing and 0.02 of similarity.
- 3 bits are worse than 8 in word errors, by 0.7 to 4.0 points, and worse than floats with
  both verifiers.

The cosine between an embedding and what a receiver decodes is 0.9945 on average over
all 30 sample voices, and 0.9923 at worst.

The four other voices sometimes drift into their own language when they read English.
Their word errors, 20 to 41 %, vary more by chance than by condition. Over all
17 voices the difference between 4 and 8 bits is −0.007 and −0.009 in similarity, again
within the noise.

## Smaller model files

The [registry](../core/models.json) lists two files that were made from the published
ones by storing some matrices with 8 bits per value. With voices of 8 bits, English:

| | Published files | Smaller files |
|---|---|---|
| Download, with the speaker encoder | 1161 MB | 867 MB |
| Similarity, ResNet34 and CAM++ | 0.751, 0.760 | 0.752, 0.760 |
| Word errors | 40 of 702 | 46 of 702 |
| Memory, after loading and at most | 1382 MB, 1474 MB | 846 MB, 965 MB |
| Time to load | 2.3 to 3.3 s | 1.0 s |
| First audio after | 0.40 s | 0.28 to 0.31 s |
| Computing per second of speech | 0.55 to 0.60 s | 0.37 to 0.39 s |

Memory and times are from four ARM server cores that had nothing else to do.

The part that decides what is said and how gave exactly the same audio codes in all 16
clips where we compared them. In the sound made from the same codes, the difference is
30 dB quieter than the speech. The recogniser misheard a few more words, which is more than chance
(0.3 to 1.6 points) but less than the choice of the voice makes.

Storing the rest of the backbone with eight bits would save only 58 MB more. With six bits
in both files, word errors rose by 4 points, so that was not done.

## One vector or a whole recording

ZONOS3-Mini can also listen to a whole recording, its highest-fidelity mode, for which
about 2.2 kB would have to be sent for 10 seconds. An earlier measurement with eight
English voices and two sentences found the 192 numbers no worse. The similarity here comes
from the model's own speaker encoder, which may favour the second row.

| Condition | Similarity, mean | Similarity, worst | Word errors |
|---|---|---|---|
| Reference clip | 0.770 | 0.666 | 5.7 % |
| 192 numbers as 32-bit floats | 0.795 | 0.673 | 6.3 % |

## Limits

- Nobody has listened to the clips in a controlled test. Speaker verifiers do not hear
  everything that people do.
- All sentences are English, and the recordings are clean studio ones. Phone
  microphones and other languages were not measured.
- Speed on phones was not measured by this project.
