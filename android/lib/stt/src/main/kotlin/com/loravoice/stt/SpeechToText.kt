package com.loravoice.stt

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import kotlinx.coroutines.*
import java.nio.FloatBuffer

/**
 * Moonshine STT via ONNX Runtime on Android.
 *
 * Captures 16 kHz mono PCM from the microphone via AudioRecord,
 * runs energy-based VAD to detect speech boundaries, and feeds
 * completed utterances through the Moonshine ONNX encoder-decoder
 * pipeline. Decoded text is delivered via [onSentence].
 *
 * The Moonshine model is split into three ONNX files:
 * - preprocess.onnx: audio waveform → mel features
 * - encode.onnx: mel features → encoder hidden states
 * - decode.onnx: encoder states + previous tokens → next token logits
 *
 * Model files must be placed in the app's assets or files directory
 * and the path passed as [modelDir].
 */
@SuppressLint("MissingPermission")
class SpeechToText(
    private val modelDir: String,
    private val onSentence: (String) -> Unit,
    private val sampleRate: Int = SAMPLE_RATE,
    private val energyThreshold: Float = ENERGY_THRESHOLD,
    private val silenceDurationMs: Long = SILENCE_DURATION_MS,
    private val maxUtteranceDurationMs: Long = MAX_UTTERANCE_MS,
) {
    companion object {
        private const val TAG = "SpeechToText"
        private const val SAMPLE_RATE = 16000
        private const val CHANNEL = AudioFormat.CHANNEL_IN_MONO
        private const val ENCODING = AudioFormat.ENCODING_PCM_FLOAT
        private const val ENERGY_THRESHOLD = 0.01f
        private const val SILENCE_DURATION_MS = 1500L
        private const val MAX_UTTERANCE_MS = 30_000L

        // Moonshine vocabulary — special tokens
        private const val SOT_TOKEN = 1    // start of transcript
        private const val EOT_TOKEN = 2    // end of transcript
        private const val MAX_DECODE_STEPS = 256
    }

    private var ortEnv: OrtEnvironment? = null
    private var preprocessSession: OrtSession? = null
    private var encodeSession: OrtSession? = null
    private var decodeSession: OrtSession? = null
    private var tokenizer: MoonshineTokenizer? = null

    private var audioRecord: AudioRecord? = null
    private var scope: CoroutineScope? = null

    @Volatile
    private var running = false

    fun start() {
        if (running) return

        ortEnv = OrtEnvironment.getEnvironment()
        loadModels()

        val bufferSize = maxOf(
            AudioRecord.getMinBufferSize(sampleRate, CHANNEL, ENCODING),
            sampleRate * 4 // 1 second buffer minimum (float = 4 bytes)
        )

        audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            CHANNEL,
            ENCODING,
            bufferSize,
        )

        running = true
        scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        scope?.launch { captureLoop(bufferSize) }
        audioRecord?.startRecording()

        Log.i(TAG, "Started capture at $sampleRate Hz, buffer=$bufferSize")
    }

    fun stop() {
        running = false
        audioRecord?.stop()
        audioRecord?.release()
        audioRecord = null

        scope?.cancel()
        scope = null

        preprocessSession?.close()
        encodeSession?.close()
        decodeSession?.close()
        ortEnv?.close()
        preprocessSession = null
        encodeSession = null
        decodeSession = null
        ortEnv = null

        Log.i(TAG, "Stopped")
    }

    private fun loadModels() {
        val env = ortEnv ?: return
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(2)
        }

        preprocessSession = env.createSession("$modelDir/preprocess.onnx", opts)
        encodeSession = env.createSession("$modelDir/encode.onnx", opts)
        decodeSession = env.createSession("$modelDir/decode.onnx", opts)
        tokenizer = MoonshineTokenizer("$modelDir/tokenizer.json")

        Log.i(TAG, "Loaded Moonshine ONNX models from $modelDir")
    }

    private suspend fun captureLoop(bufferSize: Int) {
        val readBuf = FloatArray(bufferSize / 4)
        val utterance = mutableListOf<Float>()
        var speechStarted = false
        var silenceStart = 0L
        val maxSamples = (sampleRate * maxUtteranceDurationMs / 1000).toInt()

        while (running) {
            val read = audioRecord?.read(readBuf, 0, readBuf.size, AudioRecord.READ_BLOCKING) ?: -1
            if (read <= 0) {
                delay(10)
                continue
            }

            val samples = readBuf.copyOfRange(0, read)
            val energy = rmsEnergy(samples)

            if (energy >= energyThreshold) {
                if (!speechStarted) {
                    speechStarted = true
                    Log.d(TAG, "Speech detected (energy=${"%.4f".format(energy)})")
                }
                silenceStart = 0L
                for (s in samples) utterance.add(s)
            } else if (speechStarted) {
                // accumulate silence samples to preserve natural trailing audio
                for (s in samples) utterance.add(s)

                if (silenceStart == 0L) {
                    silenceStart = System.currentTimeMillis()
                }
                val silenceMs = System.currentTimeMillis() - silenceStart
                if (silenceMs >= silenceDurationMs) {
                    processUtterance(utterance.toFloatArray())
                    utterance.clear()
                    speechStarted = false
                    silenceStart = 0L
                }
            }

            // hard cap on utterance length
            if (utterance.size >= maxSamples) {
                processUtterance(utterance.toFloatArray())
                utterance.clear()
                speechStarted = false
                silenceStart = 0L
            }
        }
    }

    private fun processUtterance(audio: FloatArray) {
        if (audio.isEmpty()) return

        try {
            val text = transcribe(audio)
            if (text.isNotBlank()) {
                Log.i(TAG, "Transcribed: $text")
                onSentence(text.trim())
            }
        } catch (e: Exception) {
            Log.e(TAG, "Transcription failed", e)
        }
    }

    /**
     * Run the Moonshine encoder-decoder pipeline on a float PCM waveform.
     *
     * 1. preprocess: raw audio → mel spectrogram features
     * 2. encode: mel features → encoder hidden states
     * 3. decode: autoregressive token generation until EOT or max steps
     * 4. detokenize: token IDs → text string
     */
    private fun transcribe(audio: FloatArray): String {
        val env = ortEnv ?: return ""
        val preprocess = preprocessSession ?: return ""
        val encode = encodeSession ?: return ""
        val decode = decodeSession ?: return ""
        val tok = tokenizer ?: return ""

        // Step 1: preprocess — audio waveform to mel features
        // Input: "args_0" float32[1, num_samples]
        val audioTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(audio),
            longArrayOf(1, audio.size.toLong()),
        )

        val prepResult = preprocess.run(mapOf("args_0" to audioTensor))
        val melTensor = prepResult.first().value as OnnxTensor
        audioTensor.close()

        // Step 2: encode — mel features to hidden states
        val encResult = encode.run(mapOf("args_0" to melTensor))
        val hiddenTensor = encResult.first().value as OnnxTensor
        melTensor.close()
        prepResult.close()

        // Step 3: decode — autoregressive generation
        val tokens = mutableListOf(SOT_TOKEN)

        for (step in 0 until MAX_DECODE_STEPS) {
            val tokenArray = Array(1) { IntArray(tokens.size) { tokens[it] } }
            val tokenTensor = OnnxTensor.createTensor(env, tokenArray)

            val seqLenArray = LongArray(1) { tokens.size.toLong() }
            val seqLenTensor = OnnxTensor.createTensor(env, seqLenArray)

            val decInputs = mutableMapOf<String, OnnxTensor>(
                "args_0" to tokenTensor,
                "args_1" to hiddenTensor,
                "args_2" to seqLenTensor,
            )

            val decResult = decode.run(decInputs)
            val logits = decResult.first().value as OnnxTensor

            // logits shape: [1, vocab_size] — take argmax of last position
            val logitsData = (logits.value as Array<FloatArray>)[0]
            val nextToken = argmax(logitsData)

            tokenTensor.close()
            seqLenTensor.close()
            decResult.close()

            if (nextToken == EOT_TOKEN) break
            tokens.add(nextToken)
        }

        hiddenTensor.close()
        encResult.close()

        // Step 4: detokenize — skip SOT token
        val outputTokens = if (tokens.size > 1) tokens.subList(1, tokens.size) else emptyList()
        return tok.decode(outputTokens.toIntArray())
    }

    private fun rmsEnergy(samples: FloatArray): Float {
        if (samples.isEmpty()) return 0f
        var sum = 0.0
        for (s in samples) sum += s * s
        return Math.sqrt(sum / samples.size).toFloat()
    }

    private fun argmax(arr: FloatArray): Int {
        var maxIdx = 0
        var maxVal = arr[0]
        for (i in 1 until arr.size) {
            if (arr[i] > maxVal) {
                maxVal = arr[i]
                maxIdx = i
            }
        }
        return maxIdx
    }
}
