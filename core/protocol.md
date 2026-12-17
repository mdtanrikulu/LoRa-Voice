# LoRa-Voice Latent Transfer Protocol v1

Binary protocol for transferring voice latents (VQ tokens) over LoRa mesh networks.

Designed around Meshtastic's 233-byte maximum payload. Supports chunked transfer, CRC integrity, retransmission, and concurrent transfers.

## Packet format

13-byte header + up to 220 bytes payload.

```
Offset  Size    Type    Field
──────  ────    ────    ─────
0       1       u8      Protocol version (0x01)
1       1       u8      Message type
2       4       u32     Transfer ID
6       1       u8      Sequence number (0–255)
7       1       u8      Total chunks
8       2       u16     Payload length
10      2       u16     CRC-16 of payload
12      1       u8      Reserved (0x00)
13      0–220   bytes   Payload
```

All multi-byte integers are **little-endian**.

Total packet size: 13 + payload_length, max 233 bytes.

## Message types

```
0x01  LATENT_START   first chunk, carries metadata prefix
0x02  LATENT_CHUNK   intermediate data chunk
0x03  LATENT_END     final chunk, triggers reassembly
0x04  LATENT_ACK     acknowledgment
0x05  LATENT_NACK    retransmit request for a specific sequence number
0x10  TEXT_MESSAGE    reserved, not used in binary path
```

## CRC

CRC-16-CCITT (`crc_hqx` in Python, polynomial 0x1021) with initial value 0.

Computed over the payload bytes only, not the header.

Empty payload has CRC 0x0000.

## LATENT_START payload

The first 8 bytes of the LATENT_START payload are metadata:

```
Offset  Size  Type  Field
──────  ────  ────  ─────
0       2     u16   num_codebooks
2       2     u16   num_frames
4       2     u16   vocab_size
6       2     u16   frame_rate_hz
8       ...   bytes first data bytes
```

Remaining bytes after the metadata are the start of the token data.

## Token encoding

Tokens are flattened row-major from shape `[num_codebooks, num_frames]`.

Each token value fits in one byte (uint8). The flattened order is:

```
cb0_frame0, cb0_frame1, ..., cb0_frameN, cb1_frame0, ..., cbM_frameN
```

Total data size: `num_codebooks * num_frames` bytes.

## Transfer flow

1. Sender generates a random 32-bit transfer ID
2. Sender splits metadata + token bytes into chunks of up to 220 bytes
3. First chunk is `LATENT_START`, last chunk is `LATENT_END`, middle chunks are `LATENT_CHUNK`
4. If only one chunk exists, it is `LATENT_END`
5. Sender transmits chunks sequentially with configurable inter-packet delay
6. Receiver sends `LATENT_ACK` for each received chunk
7. On `LATENT_END`, receiver checks for missing sequences
8. Missing sequences trigger `LATENT_NACK` (one per missing sequence)
9. Sender retransmits NACKed chunks, up to 3 retries per chunk
10. When all chunks are received, receiver reassembles and delivers the token array

## Error handling

- **CRC mismatch**: receiver discards the chunk, sends nothing (cannot trust transfer ID)
- **Missing chunks**: detected on LATENT_END, NACK sent for each missing sequence
- **Duplicates**: silently ignored (idempotent), receiver ACKs again
- **Stale transfers**: incomplete transfers are evicted after a configurable timeout (default 60s)
- **Transfer ID collision**: negligible at 32-bit random — no mitigation needed

## Meshtastic integration

- Text messages use `TEXT_MESSAGE_APP` port (standard)
- Binary latent packets use `PRIVATE_APP` port (256)
- ACK/NACK responses are sent back on the same `PRIVATE_APP` port

## Reference numbers (Fish Speech openaudio-s1-mini)

```
codebooks:  10
vocab_size: 160 (fits in uint8)
frame_rate: 21 Hz
```

10 seconds of reference audio:
- ~210 frames x 10 codebooks = 2,100 bytes
- + 8 bytes metadata = 2,108 bytes
- at 220 bytes/chunk = 10 packets
- at Long Fast (1.07 kbps) with 0.5s delay between packets = ~16s one-time transfer
