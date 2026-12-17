"""Text-to-speech module using Fish Speech (local inference, no network).

Loads Fish Speech LLaMA + codec models directly in-process for fully offline
operation. No HTTP server or network calls required.

Model setup:
    huggingface-cli download fishaudio/openaudio-s1-mini \
        --local-dir checkpoints/openaudio-s1-mini/
"""

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 44100


class TextToSpeech:
    """Fish Speech local TTS with zero-shot voice cloning.

    Loads the VQGAN codec and LLaMA language model in-process.
    All inference runs on the specified device (CPU or CUDA) with
    no external server or network dependency.
    """

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/openaudio-s1-mini",
        reference_audio_path: str = "./models/voice.wav",
        reference_text: str = "",
        device: str = "cpu",
    ):
        import torch

        self.checkpoint_path = Path(checkpoint_path)
        self.reference_audio_path = Path(reference_audio_path)
        self.reference_text = reference_text
        self.device = torch.device(device)

        self._llama_model = None
        self._codec_model = None
        self._tokenizer = None
        self._loaded = False

    def load_models(self) -> None:
        """Load LLM and codec models into memory. Called once at startup."""
        if self._loaded:
            return

        from fish_speech.models.text2semantic.llama import BaseTransformer
        from fish_speech.models.vqgan.modules.firefly import FireflyArchitecture
        from fish_speech.tokenizer import FishTokenizer

        # Load codec (VQGAN/DAC)
        codec_path = self.checkpoint_path / "codec.pth"
        logger.info("Loading codec model from %s", codec_path)
        self._codec_model = FireflyArchitecture.from_pretrained(str(codec_path))
        self._codec_model = self._codec_model.to(self.device).eval()

        # Load LLaMA text-to-semantic model
        logger.info("Loading language model from %s", self.checkpoint_path)
        self._llama_model = BaseTransformer.from_pretrained(
            str(self.checkpoint_path)
        )
        self._llama_model = self._llama_model.to(self.device).eval()

        # Load tokenizer
        self._tokenizer = FishTokenizer.from_pretrained(
            str(self.checkpoint_path)
        )

        self._loaded = True
        logger.info("Fish Speech models loaded on %s", self.device)

    def encode_reference(self) -> np.ndarray:
        """Encode reference audio into VQ tokens for transfer over LoRa.

        Returns:
            np.ndarray of uint8, shape (num_codebooks, num_frames).
        """
        import torch
        import torchaudio

        self.load_models()

        audio, sr = torchaudio.load(str(self.reference_audio_path))
        if sr != SAMPLE_RATE:
            audio = torchaudio.functional.resample(audio, sr, SAMPLE_RATE)

        audio = audio.to(self.device)

        with torch.no_grad():
            # Encode audio to discrete VQ tokens
            tokens = self._codec_model.encode(audio.unsqueeze(0))
            # tokens shape: [batch, num_codebooks, num_frames] → squeeze batch
            tokens = tokens.squeeze(0)

        return tokens.cpu().numpy().astype(np.uint8)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize speech using local reference audio.

        Returns:
            (audio_array, sample_rate) tuple.
        """
        ref_tokens = self.encode_reference()
        return self.synthesize_with_latents(text, ref_tokens)

    def synthesize_with_latents(
        self, text: str, vq_tokens: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Synthesize speech using provided VQ tokens (voice cloning over LoRa).

        This is what enables "hear the sender's voice" on the receiver —
        the VQ tokens carry the sender's voice identity without needing
        the original audio file.

        Returns:
            (audio_array, sample_rate) tuple.
        """
        import torch

        self.load_models()

        from fish_speech.models.text2semantic.inference import generate

        ref_tokens = torch.from_numpy(vq_tokens).long().to(self.device)

        with torch.no_grad():
            # Generate semantic tokens from text conditioned on reference voice
            output_tokens = generate(
                model=self._llama_model,
                tokenizer=self._tokenizer,
                text=text,
                prompt_tokens=ref_tokens,
                device=self.device,
            )

            # Decode semantic tokens back to audio waveform
            audio = self._codec_model.decode(output_tokens.unsqueeze(0))
            audio = audio.squeeze().cpu().numpy()

        return audio, SAMPLE_RATE
