package com.loravoice.tts

import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

/**
 * Fish Speech local TTS on Android.
 *
 * Two-stage pipeline:
 * 1. LLaMA (via llama.cpp) converts text + optional voice prompt tokens
 *    into semantic VQ token sequences
 * 2. VQGAN/DAC codec (via ONNX Runtime) decodes VQ tokens into audio waveform
 *
 * For voice cloning over LoRa, the receiver gets VQ tokens from the sender
 * and uses them as the voice prompt for LLaMA generation — the codec then
 * produces audio in the sender's voice timbre.
 *
 * Model files expected in [checkpointDir]:
 * - codec_encoder.onnx: audio waveform → VQ token indices
 * - codec_decoder.onnx: VQ token indices → audio waveform
 * - llama.gguf: Fish Speech LLaMA model (GGUF format for llama.cpp)
 * - tokenizer.json: text tokenizer vocabulary
 */
class TextToSpeech(
    private val checkpointDir: String,
    private val referenceAudioPath: String? = null,
    private val numCodebooks: Int = NUM_CODEBOOKS,
    private val vocabSize: Int = VOCAB_SIZE,
) {
    companion object {
        private const val TAG = "TextToSpeech"
        const val SAMPLE_RATE = 44100
        const val NUM_CODEBOOKS = 10
        const val VOCAB_SIZE = 160
        const val FRAME_RATE_HZ = 21
    }

    private var ortEnv: OrtEnvironment? = null
    private var encoderSession: OrtSession? = null
    private var decoderSession: OrtSession? = null
    private var llama: NativeLlama? = null
    private var textTokenizer: FishTokenizer? = null

    @Volatile
    private var loaded = false

    fun loadModels() {
        if (loaded) return

        ortEnv = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(2)
        }

        encoderSession = ortEnv?.createSession("$checkpointDir/codec_encoder.onnx", opts)
        decoderSession = ortEnv?.createSession("$checkpointDir/codec_decoder.onnx", opts)

        llama = NativeLlama().apply {
            load("$checkpointDir/llama.gguf", numThreads = 4)
        }

        textTokenizer = FishTokenizer("$checkpointDir/tokenizer.json")

        loaded = true
        Log.i(TAG, "Models loaded from $checkpointDir")
    }

    fun release() {
        llama?.release()
        encoderSession?.close()
        decoderSession?.close()
        ortEnv?.close()

        llama = null
        encoderSession = null
        decoderSession = null
        ortEnv = null
        loaded = false

        Log.i(TAG, "Released")
    }

    /**
     * Encode reference audio into VQ tokens for voice identity transfer.
     *
     * Reads the WAV file at [referenceAudioPath], runs it through the
     * VQGAN encoder to get quantized token indices.
     *
     * Returns flat uint8 array of shape [numCodebooks * numFrames],
     * row-major order: [cb0_frame0, cb0_frame1, ..., cb9_frameN].
     */
    fun encodeReference(): ByteArray {
        val encoder = encoderSession ?: throw IllegalStateException("Models not loaded")
        val env = ortEnv ?: throw IllegalStateException("ORT env not initialized")

        val audio = AudioIO.readWav(referenceAudioPath
            ?: throw IllegalArgumentException("No reference audio path"))

        // encoder input: float32[1, 1, num_samples]
        val audioTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(audio),
            longArrayOf(1, 1, audio.size.toLong()),
        )

        val result = encoder.run(mapOf("audio" to audioTensor))
        // encoder output: int64[1, num_codebooks, num_frames] — VQ indices
        val indices = result.first().value

        @Suppress("UNCHECKED_CAST")
        val tokenArray = indices as Array<Array<LongArray>>
        val frames = tokenArray[0][0].size
        val codebooks = tokenArray[0].size

        // flatten row-major: [cb0_frame0, cb0_frame1, ..., cbN_frameM]
        val flat = ByteArray(codebooks * frames)
        for (cb in 0 until codebooks) {
            for (f in 0 until frames) {
                flat[cb * frames + f] = tokenArray[0][cb][f].toByte()
            }
        }

        audioTensor.close()
        result.close()

        Log.i(TAG, "Encoded reference: ${codebooks}x$frames tokens (${flat.size} bytes)")
        return flat
    }

    /**
     * Get the dimensions of the encoded reference for protocol metadata.
     */
    fun encodeReferenceWithMetadata(): Triple<ByteArray, Int, Int> {
        val encoder = encoderSession ?: throw IllegalStateException("Models not loaded")
        val env = ortEnv ?: throw IllegalStateException("ORT env not initialized")

        val audio = AudioIO.readWav(referenceAudioPath
            ?: throw IllegalArgumentException("No reference audio path"))

        val audioTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(audio),
            longArrayOf(1, 1, audio.size.toLong()),
        )

        val result = encoder.run(mapOf("audio" to audioTensor))

        @Suppress("UNCHECKED_CAST")
        val tokenArray = result.first().value as Array<Array<LongArray>>
        val frames = tokenArray[0][0].size
        val codebooks = tokenArray[0].size

        val flat = ByteArray(codebooks * frames)
        for (cb in 0 until codebooks) {
            for (f in 0 until frames) {
                flat[cb * frames + f] = tokenArray[0][cb][f].toByte()
            }
        }

        audioTensor.close()
        result.close()

        return Triple(flat, codebooks, frames)
    }

    /**
     * Synthesize speech from text using the local reference audio.
     * Returns (audio samples as FloatArray, sample rate).
     */
    fun synthesize(text: String): Pair<FloatArray, Int> {
        val tokens = encodeReference()
        val frames = tokens.size / numCodebooks
        return synthesizeWithLatents(text, tokens, numCodebooks, frames)
    }

    /**
     * Synthesize speech using received VQ tokens as voice prompt.
     *
     * This is the key method for LoRa voice cloning — the receiver uses
     * VQ tokens received from the sender to generate speech in the sender's
     * voice without needing the original audio file.
     *
     * Pipeline:
     * 1. Tokenize text → text token IDs
     * 2. LLaMA generate: text tokens + voice VQ prompt → semantic VQ tokens
     * 3. Codec decode: VQ tokens → audio waveform
     */
    fun synthesizeWithLatents(
        text: String,
        vqTokens: ByteArray,
        codebooks: Int = NUM_CODEBOOKS,
        frames: Int = vqTokens.size / NUM_CODEBOOKS,
    ): Pair<FloatArray, Int> {
        val lm = llama ?: throw IllegalStateException("Models not loaded")
        val tok = textTokenizer ?: throw IllegalStateException("Tokenizer not loaded")
        val decoder = decoderSession ?: throw IllegalStateException("Models not loaded")
        val env = ortEnv ?: throw IllegalStateException("ORT env not initialized")

        // Step 1: tokenize text
        val textTokens = tok.encode(text)

        // Step 2: LLaMA generates semantic tokens
        // The prompt VQ tokens provide voice identity
        val promptTokens = IntArray(vqTokens.size) { vqTokens[it].toInt() and 0xFF }
        val generatedTokens = lm.generate(
            textTokens = textTokens,
            promptVqTokens = promptTokens,
            promptCodebooks = codebooks,
            promptFrames = frames,
            maxNewTokens = 2048,
            temperature = 0.7f,
            topP = 0.9f,
        )

        // Step 3: decode generated VQ tokens to audio
        // reshape generated tokens to [1, num_codebooks, num_gen_frames]
        val genFrames = generatedTokens.size / numCodebooks
        val tokenIndices = Array(1) { Array(numCodebooks) { cb ->
            LongArray(genFrames) { f ->
                generatedTokens[cb * genFrames + f].toLong()
            }
        }}

        val tokenTensor = OnnxTensor.createTensor(env, tokenIndices)
        val result = decoder.run(mapOf("indices" to tokenTensor))

        // decoder output: float32[1, 1, num_audio_samples]
        @Suppress("UNCHECKED_CAST")
        val audioOutput = result.first().value as Array<Array<FloatArray>>
        val audioSamples = audioOutput[0][0]

        tokenTensor.close()
        result.close()

        Log.i(TAG, "Synthesized ${audioSamples.size} samples (${"%.1f".format(
            audioSamples.size.toFloat() / SAMPLE_RATE
        )}s)")

        return Pair(audioSamples, SAMPLE_RATE)
    }
}
