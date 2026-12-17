"""LoRa-Voice: Voice communication over LoRa mesh networks.

Captures speech with Moonshine STT, transmits text over LoRa via Meshtastic,
and reconstructs voice on the receiving end using Fish Speech TTS with
voice latent transfer for zero-shot voice cloning.

Fully offline — no network or remote server dependencies.
"""

import argparse
import logging
from time import sleep

import sounddevice as sd

from lora_voice.stt import SpeechToText
from lora_voice.tts import TextToSpeech
from lora_voice.transport import LoRaTransport

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("lora-voice")


def main():
    parser = argparse.ArgumentParser(
        description="Voice communication over LoRa mesh networks"
    )
    parser.add_argument(
        "--stt-model", default="tiny", choices=["tiny", "base"],
        help="Moonshine STT model size (default: tiny)",
    )
    parser.add_argument(
        "--tts-checkpoint", default="checkpoints/openaudio-s1-mini",
        help="Path to Fish Speech model checkpoint directory",
    )
    parser.add_argument(
        "--device", default="cpu", choices=["cpu", "cuda"],
        help="Compute device for Fish Speech inference (default: cpu)",
    )
    parser.add_argument(
        "--reference-audio", default="./models/voice.wav",
        help="Path to voice cloning reference WAV file",
    )
    parser.add_argument(
        "--reference-text", default="",
        help="Transcript of the reference audio (improves cloning quality)",
    )
    parser.add_argument(
        "--connection", default="serial", choices=["serial", "tcp"],
        help="Meshtastic connection type (default: serial)",
    )
    parser.add_argument(
        "--tcp-host", default=None,
        help="Meshtastic TCP host (required if --connection tcp)",
    )
    parser.add_argument(
        "--energy-threshold", default=2000, type=int,
        help="Microphone energy threshold for detection (default: 2000)",
    )
    parser.add_argument(
        "--inter-packet-delay", default=0.5, type=float,
        help="Delay between LoRa data packets in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--send-latents", action="store_true",
        help="Broadcast voice latents on startup for remote voice cloning",
    )
    args = parser.parse_args()

    # --- TTS ---
    tts = TextToSpeech(
        checkpoint_path=args.tts_checkpoint,
        reference_audio_path=args.reference_audio,
        reference_text=args.reference_text,
        device=args.device,
    )
    logger.info("Loading Fish Speech models...")
    tts.load_models()
    logger.info("Fish Speech ready on %s", args.device)

    # --- Encode reference voice ---
    vq_tokens = None
    if args.send_latents:
        logger.info("Encoding reference audio for latent transfer...")
        vq_tokens = tts.encode_reference()
        logger.info(
            "Encoded %d codebooks x %d frames",
            vq_tokens.shape[0], vq_tokens.shape[1],
        )

    # --- Callbacks ---
    def on_text_received(text: str, from_id: int) -> None:
        logger.info("Received from %d: %s", from_id, text)
        cached = transport.get_cached_latents(from_id)
        try:
            if cached:
                tokens, _meta = cached
                audio, sr = tts.synthesize_with_latents(text, tokens)
                logger.info("Synthesized with cached latents from %d", from_id)
            else:
                audio, sr = tts.synthesize(text)
                logger.info("Synthesized with local reference voice")
            sd.play(audio, sr)
        except Exception:
            logger.exception("TTS synthesis failed")

    def on_latents_received(tokens, metadata, from_id):
        logger.info(
            "Received voice latents from %d: %s", from_id, metadata,
        )

    # --- Transport ---
    transport = LoRaTransport(
        connection_type=args.connection,
        tcp_host=args.tcp_host,
        on_text_received=on_text_received,
        on_latents_received=on_latents_received,
    )
    transport.connect()
    logger.info("Meshtastic connected (%s)", args.connection)

    # --- Send latents ---
    if vq_tokens is not None:
        logger.info("Broadcasting voice latents over LoRa...")
        transport.send_latents(
            vq_tokens, inter_packet_delay=args.inter_packet_delay,
        )
        logger.info("Voice latents broadcast complete")

    # --- STT ---
    def on_sentence(text: str) -> None:
        logger.info("Transcribed: %s", text)
        transport.send_text(text)

    stt = SpeechToText(model=args.stt_model, on_sentence=on_sentence)
    stt.start()
    logger.info("Moonshine STT started (model: %s)", args.stt_model)
    logger.info("Listening... Press Ctrl+C to stop.")

    # --- Main loop ---
    try:
        while True:
            sleep(0.1)
    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        stt.stop()
        transport.disconnect()
        logger.info("Goodbye.")


if __name__ == "__main__":
    main()
