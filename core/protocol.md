# LoRa-Voice Protocol, version 2

Status: stable. This document is normative. Everything needed to write an
interoperable implementation is in this directory:

| File | Purpose |
|---|---|
| `protocol.md` | this specification |
| `test-vectors.json` | byte-exact codec and text-splitting vectors |
| `session-scenarios.json` | event scripts for the profile exchange state machine |
| `models.json` | registry of voice models, with pinned files and checksums |
| `schema/` | JSON Schemas for the three files above |

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be interpreted
as described in RFC 2119 and RFC 8174 when they appear in capitals.

## 1. Overview

LoRa-Voice carries speech over a [Meshtastic](https://meshtastic.org) mesh
without sending audio. The sender transcribes speech and sends the text. The
receiver speaks that text in the sender's voice, using a **voice profile**: a
112-byte packet describing how the sender sounds, transferred once.

```
 Alice                                                 Bob
 ─────                                                 ───
 speech → text ───── text message (broadcast) ───────▶ no profile for Alice yet
                ◀──── PROFILE_REQUEST (direct) ─────── ask for it
 sharing is on  ───── VOICE_PROFILE (direct) ────────▶ cache it
                                                       text + profile → speech
 speech → text ───── text message (broadcast) ───────▶ text + profile → speech
```

Text messages are ordinary Meshtastic text messages, so nodes without LoRa-Voice
can read and answer them.

### 1.1 Terms

- **Node**: a Meshtastic device, identified by a 32-bit node number.
- **Voice model**: a speech synthesiser together with the speaker encoder that
  produces its embeddings. Embeddings of different voice models are not
  interchangeable. Section 5 lists the registry.
- **Speaker embedding**: the vector a speaker encoder computes from a recording.
- **Voice profile**: a speaker embedding, quantised and packed for the radio.

## 2. Transport binding

| | Text | Control packets (section 3) |
|---|---|---|
| Meshtastic port | `TEXT_MESSAGE_APP` (1) | `PRIVATE_APP` (256) |
| Payload | UTF-8 text | binary, section 3 |
| Destination | broadcast or a node | a node, never broadcast |
| `want_ack` | SHOULD be set | SHOULD be set |
| Maximum payload | 200 bytes | 219 bytes |

These limits are lower than Meshtastic's `DATA_PAYLOAD_LEN` of 233 bytes, which
firmware does not accept in full: with its own header, the fields it adds and
public-key encryption, 220 bytes remain for a direct text message and 219 for a
control packet. 200 leaves some room for future fields. Receivers MUST accept
text of any length the radio delivers.

Delivery, retransmission and duplicate suppression are the mesh's job. This
protocol adds no acknowledgements, sequence numbers or fragmentation of its own.

`PRIVATE_APP` is shared by unrelated applications. A receiver MUST silently
ignore any payload on that port that does not parse according to section 3.

An implementation MUST send and accept messages on one configured channel, and
SHOULD let the user choose it. Messages on other channels MUST be ignored.

**Direct messages.** Firmware encrypts direct messages with the recipient's public
key on its own, except in licensed amateur mode and on channels named `serial` or
`gpio`. Three rules follow:

- Such messages are delivered marked as channel 0, which is also the number of the
  primary channel. They MUST be recognised by the `pki_encrypted` field of the mesh
  packet, not by the channel number, and accepted whatever channel is configured.
- The radio refuses a direct message when it does not know the recipient's key. A
  refused request counts as sent and unanswered, and a refused reply counts as sent.
- When the radio knows the public key of a control packet's sender, the packet
  MUST be ignored unless it was encrypted with public keys. Otherwise anybody on
  the channel could answer in the name of that node.

The last rule has a price. Where firmware does not encrypt although the keys are
known, as on the two channels above and between licensed nodes with firmware 2.8,
no voices are exchanged and messages are spoken with the neutral voice.

Control packets that are not addressed to the local node, and any message whose
sender number is 0 or 0xFFFFFFFF, MUST be ignored.

### 2.1 Text messages

A text message carries one or more spoken sentences. Its payload MUST be valid,
non-empty UTF-8 of at most 200 bytes, without any LoRa-Voice header. A receiver
MUST ignore text that is empty or not valid UTF-8. It SHOULD also ignore reactions:
messages whose `emoji` field is not 0, which Meshtastic apps attach to earlier ones.

Text longer than 200 bytes MUST be sent as several messages, each valid on its
own. Implementations MUST split it with the algorithm in section 6, so that the
same speech yields the same messages everywhere. Messages MUST be sent in order.

Since version 2.7, firmware refuses a text message that its computer or phone hands
over less than 2 s after the last one, and the refused message is lost. Senders MUST
therefore leave at least 2 s between two text messages; 2.5 s is RECOMMENDED. Control
packets are not limited in this way and need not wait.

Firmware 2.8 can sign broadcasts, which takes 66 bytes. It sends texts of more than
166 bytes without a signature, and nodes that are set to accept only authentic
packets drop these. By default nothing is signed and nothing is dropped.

### 2.2 Airtime

Approximate time on air per hop, for a direct message including Meshtastic's
header, protobuf and encryption overhead:

| Preset | 12-byte request | 60-byte text | 112-byte profile |
|---|---|---|---|
| Long Slow (SF12, 125 kHz, 4/8) | 3.5 s | 5.9 s | 8.8 s |
| Long Fast (SF11, 250 kHz, 4/5) | 0.6 s | 1.0 s | 1.3 s |
| Medium Fast (SF9, 250 kHz, 4/5) | 0.2 s | 0.3 s | 0.4 s |
| Short Fast (SF7, 250 kHz, 4/5) | 0.05 s | 0.09 s | 0.1 s |

Text sent to everyone takes a little less, since it is not encrypted with public keys.
Each relay repeats the packet, so multiply by the number of transmissions.

## 3. Control packets

All multi-byte integers and floats are **little-endian**. Floats are IEEE 754
binary32. Every control packet starts with the same four bytes:

```
Offset  Size  Field
0       2     magic, 0x4C 0x56 ("LV")
2       1     protocol version, 0x02
3       1     packet type
```

| Type | Name | Length |
|---|---|---|
| `0x01` | `VOICE_PROFILE` | 16 + ⌈N/2⌉ (112 for voice model `0x0001`) |
| `0x02` | `PROFILE_REQUEST` | 12 |
| `0x03` | `PROFILE_STATUS` | 8 |

A receiver MUST ignore a packet, without replying, when the magic, version or
type is unknown, when its length is not exactly the one defined here, or when
any field fails the checks below. *Reserved* fields MUST be sent as zero and
MUST be ignored when received.

### 3.1 VOICE_PROFILE

```
Offset  Size  Type      Field
0       4               common header, type 0x01
4       2     u16       model id (section 5)
6       1     u8        encoding, 0x02 = 4-bit linear
7       1     u8        dimension N, the number of values
8       4     f32       scale
12      M     u4[N]     quantised values, two in each byte
12+M    4     u32       profile id
```

M is ⌈N/2⌉. The first value is in the upper four bits of the first byte, the second
in its lower four bits, and so on: in a hexadecimal dump each digit is one value, in
order. If N is odd, the lower four bits of the last byte MUST be zero.

The **profile id** is the CRC-32 of all preceding bytes of the packet (offsets 0
to 11+M): polynomial 0x04C11DB7 reflected, initial value and final XOR
0xFFFFFFFF, as in zlib, gzip and Ethernet. It both detects corruption and names
the profile. The value 0 means "no profile" in requests; an encoder whose CRC
comes out as 0 MUST NOT send that profile and SHOULD re-record.

A receiver MUST reject the packet if:

- the encoding is not `0x02`;
- the model id is 0;
- N is 0;
- N does not equal the dimension registered for the model id, when the receiver
  knows that model;
- the length is not 16 + ⌈N/2⌉;
- the scale is not greater than 0, or is greater than 100;
- N is odd and the lower four bits of the last value byte are not zero;
- the profile id is 0 or does not match.

Encoding `0x01`, with one byte per value, was used by drafts of this version and is
no longer valid.

A receiver that does not support the model id MUST NOT use the profile.

**Quantising.** Given a finite, non-zero embedding `v` of N binary32 values:

```
peak  = max(|v[i]|)
scale = binary32(peak / 8.75)
q[i]  = clamp(floor(v[i] / scale) + 8, 0, 15)
```

Both divisions are done in binary64. Encoders MUST follow this exactly: the same
embedding has to produce the same profile id on every platform. An embedding cannot
be encoded if it is all zero, contains a non-finite value, does not have the
dimension of its model, or yields a scale that a receiver would reject. Real
embeddings of model `0x0001` have a scale near 0.1. The limit of 100 keeps forged
ones from overflowing a synthesiser.

The sixteen steps reach 8 steps to either side of zero, and the peak lies at 8.75.
The few values beyond the last step are clipped, which costs less than making every
step wider.

**Dequantising.** `v[i] = binary32((q[i] − 7.5) × scale)`, the middle of the step.
The result MUST be given to the synthesiser as is. In particular it MUST NOT be
normalised unless the voice model's registry entry says so, because its length
carries information.

### 3.2 PROFILE_REQUEST

```
Offset  Size  Type  Field
0       4           common header, type 0x02
4       2     u16   model id the requester can use
6       2     u16   reserved
8       4     u32   profile id the requester already holds, or 0
```

### 3.3 PROFILE_STATUS

```
Offset  Size  Type  Field
0       4           common header, type 0x03
4       1     u8    status
5       3     u8[3] reserved
```

| Status | Name | Meaning |
|---|---|---|
| `0x01` | `UNCHANGED` | the profile id in the request is current |
| `0x02` | `UNAVAILABLE` | the node shares no profile for the requested model |

A packet with any other status MUST be ignored.

## 4. Profile exchange

Every node acts as a **requester** for the voices it hears and as a
**responder** for its own. `session-scenarios.json` holds executable examples of
these rules.

### 4.1 Constants

| Name | Value | Meaning |
|---|---|---|
| `REQUEST_JITTER` | random, 0.5 s to 3 s | delay before a request |
| `REPLY_WINDOW` | 900 s | how long a reply is accepted |
| `RETRY_DELAYS` | 300 s, 900 s, 86 400 s | pause after the first, second and third unanswered request |
| `REQUEST_BUDGET` | 60 per 3 600 s | requests to all nodes together |
| `UNAVAILABLE_HOLD` | 3 600 s | pause after `UNAVAILABLE` |
| `PROFILE_FRESH` | 86 400 s | age at which a profile is checked again |
| `PROFILE_MAX_AGE` | 604 800 s | age at which a profile is deleted |
| `REPLY_INTERVAL` | 240 s | pause between two replies to the same node |
| `REPLY_BUDGET` | 60 per 3 600 s | replies to all nodes together |

`REPLY_BUDGET` means that a node can give its voice to at most 60 others in an hour.

The delays are long because a profile takes up to 9 s on the slowest presets, and
dozens of listeners may want it at the same time.

Time is measured on a monotonic clock that keeps running while the device sleeps.
A period of length d that starts at time t has ended at time t + d exactly. The
only exception is the reply window, which includes its last instant.

### 4.2 Requester

For each remote node a requester keeps: the cached profile and the time it was
last confirmed, the number of unanswered requests, the time of the last request,
the end of the reply window, and the end of an `UNAVAILABLE` hold.

Requesters and responders MUST limit the number of nodes they keep state for. They
SHOULD first drop nodes for which nothing is pending: no cached profile, open reply
window, retry delay, hold or reply interval.

**When a text message arrives** from node X, and X is not the local node, the
requester MUST send X a `PROFILE_REQUEST`, unless:

1. a profile of X is cached and was confirmed less than `PROFILE_FRESH` ago; or
2. an `UNAVAILABLE` hold for X has not ended; or
3. k ≥ 1 requests to X are unanswered, and the k-th of the `RETRY_DELAYS` has not
   passed since the last of them; or
4. `REQUEST_BUDGET` is used up: 60 requests have times less than 3 600 s in the past
   or in the future. Cancelled requests do not count; answered ones do.

When the third delay has passed, the count of unanswered requests restarts at zero.

The request is addressed to X alone and carries the id of the cached profile, or 0.
It is handed to the radio after waiting `REQUEST_JITTER`, so that the nodes that
heard the same broadcast do not all answer at once. This planned moment is the
*time of the request* in all rules, and the request counts as unanswered from the
decision on. There is therefore never more than one scheduled request per node. The
reply window opens at the decision and closes `REPLY_WINDOW` after the time of the
request; a retry extends it.

Requests are only ever triggered by incoming text. An implementation MUST NOT
request profiles on a timer or from nodes it merely sees on the mesh. Nodes that
cannot or do not want to speak MUST NOT send requests.

**When a `VOICE_PROFILE` or `PROFILE_STATUS` arrives** from X, the requester MUST
ignore it if no reply window for X is open, if it is a `VOICE_PROFILE` for another
model than the requested one, or if it is `UNCHANGED` and no profile of X is cached.
An ignored packet changes nothing; in particular the window stays open. Any other
reply closes the window, resets the count of unanswered requests and cancels a
request to X that is scheduled but not yet sent. Then:

- `VOICE_PROFILE`: cache it, replacing any older one, and mark it confirmed now.
- `UNCHANGED`: mark the cached profile confirmed now.
- `UNAVAILABLE`: delete the cached profile and start an `UNAVAILABLE_HOLD`. This
  is how a user who stops sharing gets their voice removed from other nodes.

**Expiry.** A cached profile that was last confirmed `PROFILE_MAX_AGE` ago or
earlier MUST be deleted and MUST NOT be used.

A requester SHOULD bound its cache and evict the profile that has not been spoken
with for the longest time. It MUST NOT write profiles to permanent storage unless
the user asked for it.

### 4.3 Responder

**When a `PROFILE_REQUEST` arrives** from node X, the responder MUST ignore it if X
is the local node, if it sent a reply to X less than `REPLY_INTERVAL` ago, or if
`REPLY_BUDGET` is used up: it sent 60 replies less than 3 600 s ago. Otherwise it
sends X alone exactly one reply, at once. The first rule that applies decides:

1. `UNAVAILABLE`, if the user does not share their voice with X, or has no profile
   for the requested model;
2. `UNCHANGED`, if the requested id equals the id of the current profile;
3. `VOICE_PROFILE`.

When the user records a new voice or changes who may have it, the next request is
answered accordingly. Nothing is sent on the change itself.

Sharing MUST be off until the user turns it on. Implementations SHOULD also offer to
restrict sharing to chosen nodes.

A node that neither shares nor speaks does not have to answer requests.

### 4.4 Speaking

A receiver speaks a text message with the sender's cached profile if it has one,
even if the profile is no longer fresh, and with a neutral voice otherwise. It
MAY hold back a node's first message for up to 10 s while its first request is
outstanding, and MUST then speak it regardless.

A neutral voice MUST NOT be the voice of another person on the mesh, including
the local user. `models.json` provides one for each registered model.

A node MUST NOT speak its own messages.

**Half duplex.** While a device plays synthesised speech, and for a short time
after (300 ms is RECOMMENDED), it MUST discard microphone input. Otherwise it
transcribes its own loudspeaker and sends the text back.

This does not help when *another* device speaks within earshot: its speech is
transcribed and sent again, and two such devices can keep each other talking.
Implementations MUST tell their users to use headsets, or to let only one device
listen, when several are in the same room.

## 5. Voice model registry

| Model id | Voice model | Dimension | Normalise |
|---|---|---|---|
| `0x0000` | reserved | | |
| `0x0001` | ZONOS3-Mini with the MECT-B2 (`ownmect_s2`) speaker encoder | 192 | no |
| `0x0002`–`0x7FFF` | unassigned | | |
| `0x8000`–`0xFFFF` | private use and experiments | | |

An id names a *speaker encoder and the synthesiser trained with it*. A new
synthesiser that accepts the same embeddings keeps the id; retraining the
encoder requires a new one. `models.json` pins the exact files of each model.

To register a model, open a pull request that adds it to this table and to
`models.json`, with test vectors. N may be at most 255, the largest value that its
field can hold.

## 6. Splitting text

Input: a string and a limit L, 200 unless stated otherwise. "Bytes" are UTF-8
bytes. L is at least 4.

**Whitespace** is exactly: U+0009 to U+000D, U+0020, U+0085, U+00A0, U+2028,
U+2029, U+3000. **Terminators** are `.` `!` `?` `…` (U+2026), `。` (U+3002), `！`
(U+FF01), `？` (U+FF1F). The last three are **wide terminators**.

1. Replace every run of whitespace with one U+0020, and remove it from both ends.
2. If the string is empty, stop.
3. If it is at most L bytes long, output it and stop.
4. Let P be the longest prefix of at most L bytes that does not cut a code point.
5. Find the cut, using the first rule that applies:
   1. **Sentence.** The longest prefix of P that is at least ⌈L/2⌉ bytes long and
      ends with a wide terminator, or with another terminator that is followed,
      in the whole string, by U+0020.
   2. **Word.** If the code point after P is U+0020, cut after P. Otherwise cut
      before the last U+0020 in P, if there is one.
   3. **Code point.** Cut after P.
6. Output the part before the cut. Remove it, and one U+0020 if it comes next.
7. Continue with step 2.

Input that contains unpaired surrogates is not valid and MUST be rejected.

The algorithm deliberately ignores grapheme clusters: in text without spaces a
combining mark or a joined emoji can end up in the next message.

## 7. Privacy and security

A voice profile is biometric data: anyone who holds it can make a machine speak
in that person's voice. The rules above exist for that reason: sharing is off by
default, profiles are sent only on request and only to the requester, and they
are not stored without consent. Implementers should also know the limits:

- Anyone who has the channel key can read traffic that is not encrypted with
  public keys. Meshtastic's default channel uses a key everybody knows.
- The sender of a broadcast is not authenticated. Anyone with the channel key can
  send text in another node's name, and it will be spoken in that node's voice.
  Replies are authenticated only when the radio knows the sender's public key.
  Synthesised speech in a familiar voice is therefore **not** proof of identity,
  and user interfaces MUST NOT present it as such.
- A request tells the responder that someone heard them, and a status reply
  reveals that a node runs LoRa-Voice.
- The profile id is a checksum, not a signature.
- Withdrawing a voice is slow and voluntary. Other nodes learn of it when they next
  refresh, after a day or more, and drop an unconfirmed profile after a week. A
  modified node can keep it for ever.
- The budgets limit how much airtime a flood of forged packets can trigger. They
  also mean that such a flood can keep honest nodes from getting a profile.
- Text comes from the radio and is untrusted. It MUST be treated as plain text,
  not as markup for the synthesiser, and control characters MUST be removed
  before it is displayed or spoken.

Implementations MUST obtain the consent of the person whose voice is recorded.

## 8. Conformance

An implementation conforms to version 2 if it

1. produces and parses the packets in `test-vectors.json` byte for byte, and
   rejects the ones listed as invalid;
2. splits the texts in `test-vectors.json` as given;
3. passes `session-scenarios.json`, if it speaks messages in their sender's voice.
   A node that only shares its own voice needs the scenarios that contain no `text`
   event; and
4. follows the half-duplex rule in section 4.4.

A **text-only** node, which sends transcribed speech but neither speaks nor
shares, needs only sections 2 and 6.

`core/README.md` explains the format of both files.

## 9. Versioning

The version byte changes when old receivers would misread new packets. New
packet types, status codes and model ids do not change it, since receivers ignore
what they do not know. Receivers MUST ignore versions they do not implement.

Version 1 was a development format that moved codec tokens in many packets. It
was never released, starts with the byte 0x01, and is ignored by version 2
receivers because the magic differs.
