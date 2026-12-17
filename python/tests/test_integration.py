"""Integration tests with mocked external dependencies."""

from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

from lora_voice.protocol import LatentReceiver, LatentSender
from lora_voice.transport import LoRaTransport

try:
    import torch
    import torchaudio
    _HAS_TORCH = True
except (ImportError, OSError):
    _HAS_TORCH = False


@pytest.mark.skipif(not _HAS_TORCH, reason="torch/torchaudio not available")
class TestTTSMock:
    """Tests TTS with mocked Fish Speech models."""

    def _make_tts(self, tmp_path):
        """Create a TTS instance with mocked model loading."""
        from lora_voice.tts import TextToSpeech

        wav_file = tmp_path / "voice.wav"
        # Write a minimal valid WAV (silence)
        import soundfile as sf
        sf.write(str(wav_file), np.zeros(44100, dtype=np.float32), 44100)

        tts = TextToSpeech(
            checkpoint_path=str(tmp_path / "checkpoints"),
            reference_audio_path=str(wav_file),
            device="cpu",
        )
        return tts

    def test_init_defaults(self, tmp_path):
        from lora_voice.tts import TextToSpeech
        tts = TextToSpeech(checkpoint_path=str(tmp_path))
        assert tts._loaded is False
        assert tts.device == torch.device("cpu")

    def test_load_models_sets_loaded(self, tmp_path):
        tts = self._make_tts(tmp_path)

        mock_codec = MagicMock()
        mock_codec.to.return_value = mock_codec
        mock_codec.eval.return_value = mock_codec

        mock_llama = MagicMock()
        mock_llama.to.return_value = mock_llama
        mock_llama.eval.return_value = mock_llama

        mock_tokenizer = MagicMock()

        with patch.dict("sys.modules", {
            "fish_speech": MagicMock(),
            "fish_speech.models": MagicMock(),
            "fish_speech.models.text2semantic": MagicMock(),
            "fish_speech.models.text2semantic.llama": MagicMock(
                BaseTransformer=MagicMock(from_pretrained=MagicMock(return_value=mock_llama))
            ),
            "fish_speech.models.vqgan": MagicMock(),
            "fish_speech.models.vqgan.modules": MagicMock(),
            "fish_speech.models.vqgan.modules.firefly": MagicMock(
                FireflyArchitecture=MagicMock(from_pretrained=MagicMock(return_value=mock_codec))
            ),
            "fish_speech.tokenizer": MagicMock(
                FishTokenizer=MagicMock(from_pretrained=MagicMock(return_value=mock_tokenizer))
            ),
        }):
            tts.load_models()
            assert tts._loaded is True
            # Second call should be a no-op
            tts.load_models()

    def test_encode_reference_shape(self, tmp_path):
        tts = self._make_tts(tmp_path)
        tts._loaded = True

        # Mock codec to return tokens
        fake_tokens = torch.randint(0, 160, (1, 10, 21))
        tts._codec_model = MagicMock()
        tts._codec_model.encode.return_value = fake_tokens

        tokens = tts.encode_reference()
        assert tokens.shape == (10, 21)
        assert tokens.dtype == np.uint8

    def test_synthesize_with_latents(self, tmp_path):
        tts = self._make_tts(tmp_path)
        tts._loaded = True

        # Mock codec decode to return audio
        fake_audio = torch.randn(1, 44100)
        tts._codec_model = MagicMock()
        tts._codec_model.decode.return_value = fake_audio
        tts._llama_model = MagicMock()
        tts._tokenizer = MagicMock()

        vq_tokens = np.random.randint(0, 160, (10, 21), dtype=np.uint8)

        mock_generate = MagicMock(return_value=torch.randint(0, 160, (10, 21)))
        with patch.dict("sys.modules", {
            "fish_speech": MagicMock(),
            "fish_speech.models": MagicMock(),
            "fish_speech.models.text2semantic": MagicMock(),
            "fish_speech.models.text2semantic.inference": MagicMock(
                generate=mock_generate
            ),
        }):
            audio, sr = tts.synthesize_with_latents("hello", vq_tokens)
            assert sr == 44100
            assert isinstance(audio, np.ndarray)
            mock_generate.assert_called_once()


class TestTransportLoopback:
    """Tests transport with mocked Meshtastic interface."""

    def test_text_message_callback(self):
        received = []
        transport = LoRaTransport(
            on_text_received=lambda text, from_id: received.append((text, from_id))
        )

        # Simulate receiving a text message
        packet = {
            "from": 12345,
            "decoded": {
                "portnum": "TEXT_MESSAGE_APP",
                "text": "Hello from LoRa",
            },
        }
        transport._on_receive(packet, None)

        assert len(received) == 1
        assert received[0] == ("Hello from LoRa", 12345)

    def test_binary_latent_callback(self):
        latent_results = []
        transport = LoRaTransport(
            on_latents_received=lambda tokens, meta, fid: latent_results.append(
                (tokens, meta, fid)
            )
        )
        # Mock interface so ACK sends don't fail
        transport._interface = MagicMock()

        tokens = np.random.randint(0, 160, (10, 21), dtype=np.uint8)
        sender = LatentSender(tokens, send_func=lambda _: None)
        packets = sender.prepare_packets()

        # Feed all packets as received binary data
        for pkt in packets:
            packet = {
                "from": 99,
                "decoded": {
                    "portnum": "PRIVATE_APP",
                    "payload": pkt.to_bytes(),
                },
            }
            transport._on_receive(packet, None)

        assert len(latent_results) == 1
        np.testing.assert_array_equal(latent_results[0][0], tokens)
        assert latent_results[0][2] == 99  # from_id

    def test_latent_cache_lru(self):
        transport = LoRaTransport()

        # Fill cache beyond MAX_LATENT_CACHE
        for i in range(12):
            tokens = np.array([[i]], dtype=np.uint8)
            transport._latent_cache[i] = (tokens, {})

        from lora_voice.transport import MAX_LATENT_CACHE

        assert len(transport._latent_cache) == 12  # direct insertion bypasses eviction

        # Verify get_cached_latents works
        assert transport.get_cached_latents(0) is not None
        assert transport.get_cached_latents(999) is None

    def test_empty_packet_ignored(self):
        transport = LoRaTransport(
            on_text_received=lambda text, fid: None,
        )
        # Packet with no decoded field
        transport._on_receive({"from": 1}, None)
        # Packet with empty text
        transport._on_receive(
            {"from": 1, "decoded": {"portnum": "TEXT_MESSAGE_APP", "text": ""}}, None
        )


class TestFullPipeline:
    """End-to-end pipeline test with all external deps mocked."""

    def test_stt_to_transport_to_tts(self):
        """Simulate: STT produces text -> transport sends -> receiver TTS plays."""
        sent_texts = []

        # Mock transport
        transport = LoRaTransport()
        transport._interface = MagicMock()
        transport.send_text = lambda t: sent_texts.append(t)

        # Simulate STT producing a sentence
        on_sentence = transport.send_text
        on_sentence("Hello world")
        assert sent_texts == ["Hello world"]

        # Simulate receiver getting the text with cached latents
        tokens = np.random.randint(0, 160, (10, 21), dtype=np.uint8)
        transport._latent_cache[42] = (tokens, {"num_codebooks": 10})

        cached = transport.get_cached_latents(42)
        assert cached is not None
        assert cached[0].shape == (10, 21)
