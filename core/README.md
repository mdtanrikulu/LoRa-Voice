# LoRa-Voice protocol

This directory is the contract between implementations. It depends on nothing
else in the repository and is licensed under Apache-2.0 so that anyone can
implement it, in open or closed source.

| File | What it is |
|---|---|
| [`protocol.md`](protocol.md) | the normative specification |
| [`test-vectors.json`](test-vectors.json) | packets and text splitting, byte for byte |
| [`session-scenarios.json`](session-scenarios.json) | profile exchange, as event scripts |
| [`models.json`](models.json) | voice model registry, pinned files and where they come from, neutral voices |
| [`schema/`](schema) | JSON Schemas of the files above |
| [`tools/generate.py`](tools/generate.py) | generates the two test files |

The specification is also a [web page](https://mdtanrikulu.github.io/LoRa-Voice/spec/), with a packet inspector and other
figures to try out. It is created from `protocol.md`, which remains the normative text.

## Writing an implementation

Work through the specification in this order. Each step can be tested alone.

1. **Splitter** (section 6). Check against `splits`.
2. **Codec** (section 3). Check against the other parts of `test-vectors.json`.
3. **Session** (section 4) as a pure state machine: event and time in, packets to
   send out. No clock, threads or radio inside. Check against
   `session-scenarios.json`.
4. **Radio** (section 2). Text on port 1, control packets on port 256, both on
   the configured channel. Mind the rules for direct messages.
5. **Speech**. Any recogniser will do. The synthesiser must be one of section 5.
6. **Half duplex** (section 4.4). Do not skip this: without it a device sends
   out everything it speaks.

The Python package in [`../python`](../python) is the reference. Its `protocol`
package has no dependencies and is meant to be read next to the specification.

## test-vectors.json

Byte strings are lowercase hexadecimal. `*_f32le_hex` holds little-endian
binary32 values back to back.

| Key | Test |
|---|---|
| `profiles` | Encode `embedding_f32le_hex`: the result is `packet_hex`. Decode `packet_hex`: the values are exactly `decoded_f32le_hex`. `scale_f32le_hex`, `quantised` and `profile_id` are intermediate results for debugging. |
| `unencodable_embeddings` | Encoding fails. |
| `foreign_profiles` | Parsing succeeds: these are valid packets of voice models you do not know. |
| `requests`, `statuses` | Build and parse, both directions. `known_profile_id` is the id the requester already holds. |
| `lenient` | Parsing succeeds although reserved bytes are set. |
| `invalid_packets` | Parsing fails. `reason` is for humans. |
| `splits` | Splitting `text` at `limit` bytes gives exactly `messages`. |

Two rules cannot be expressed in JSON and need a test of your own: text with an
unpaired surrogate is rejected, and an embedding of the wrong length is rejected.

## session-scenarios.json

Each scenario starts with a fresh node that has number `local_node`, uses voice
model `model_id`, owns the profile `own_profile_hex` (or none) and shares it with
`sharing`: `"everyone"`, `"nobody"` or a list of node numbers.

Feed the `steps` in order. `at` is the current time in seconds.

| Event | Meaning |
|---|---|
| `text` | A text message from node `from` arrives. If a request is sent, use `jitter` as `REQUEST_JITTER`. |
| `packet` | `payload_hex` arrives from `from` on the control port, addressed to `to` (`0xFFFFFFFF` is broadcast). |
| `share` | The user changes who may have their voice. |
| `record` | The user replaces their voice with `own_profile_hex`. |

After each step compare:

- `expect.sends`: exactly the packets this step causes, with destination and the
  time `at` which each is sent. An empty list means nothing is sent.
- `expect.cancels`: the nodes whose scheduled request this step cancels. A missing
  key means none.
- `expect.voice`: the id of the profile that a message from `from` would now be
  spoken with, or `null` for the neutral voice.

Encryption is not part of the scenarios. Test the three rules for direct messages in
[section 2](protocol.md#2-transport-binding) yourself, in the layer that talks to the
radio.

## Changing the protocol

Change `protocol.md` first, then `tools/generate.py`, then run

```bash
python3 core/tools/generate.py
```

and update every implementation in the same pull request. `generate.py --check`
fails if the generated files are stale, and the tests of an implementation fail if it
disagrees with them. Section 9 of
the specification says which changes need a new version number.
