# LoRa-Voice

Voice communication over LoRa mesh networks. Fully offline. No servers, no internet.

Captures speech, transcribes it locally, transmits text over LoRa via Meshtastic, and reconstructs voice on the receiving end with zero-shot voice cloning.

A chunked binary protocol sends compact voice latents over LoRa (~10 packets), so the receiver synthesizes speech in the sender's voice without needing the original audio.

## Repository structure

```
core/           protocol specification and cross-platform test vectors
python/         reference implementation (Moonshine STT + Fish Speech TTS)
android/        Android implementation (Kotlin, ONNX Runtime, Meshtastic SDK)
models/         shared reference audio
```

### core/

Language-agnostic contract. `protocol.md` defines the wire format. `test-vectors.json` provides canonical byte sequences — any platform implementation must produce and parse these identically.

### python/

Working reference implementation. See [python/README](python/) or run:

```bash
cd python
pip install -r requirements.txt
python main.py
```

### android/

Kotlin multi-module Gradle project. All modules fully implemented.

```
android/
├── app/              MainActivity + VoiceService (foreground service, permissions)
├── lib/protocol/     protocol (Kotlin, validated against core/test-vectors.json)
├── lib/stt/          Moonshine ONNX (AudioRecord + VAD + ONNX encoder-decoder)
├── lib/tts/          Fish Speech ONNX codec + llama.cpp JNI (native C++)
└── lib/transport/    direct BLE GATT to Meshtastic radio (no app dependency)
```

## How it works

```
Device A (Sender)                          Device B (Receiver)
┌─────────────────────┐                   ┌─────────────────────┐
│ STT                 │                   │ Transport           │
│  mic → text         │                   │  receives text      │
│        │            │                   │  looks up cached    │
│        ▼            │   LoRa text msg   │  latents for sender │
│ Transport           │                   │        │            │
│  sendText() ────────┼──────────────────▶│        ▼            │
│                     │                   │ TTS                 │
│ (on startup)        │                   │  synthesize with    │
│ TTS encode          │   LoRa binary     │  received latents   │
│  ref audio          │   (~10 packets)   │        │            │
│  → VQ tokens ───────┼──────────────────▶│        ▼            │
│  (chunked protocol) │                   │ audio playback      │
└─────────────────────┘                   └─────────────────────┘
```

## Testing

```bash
# python
cd python && pytest tests/

# android (requires Android SDK)
cd android && ./gradlew :lib:protocol:test
```
