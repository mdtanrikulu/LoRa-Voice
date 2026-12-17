package com.loravoice.tts

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.job
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/** Takes generated audio: mono samples from -1 to 1 at [SpeechEngine.SAMPLE_RATE]. May block to apply back-pressure. */
public fun interface AudioSink {
    public fun write(samples: FloatArray)
}

/**
 * Speaks text in a given voice with the ZONOS3-Mini engine.
 *
 * Holds more than a gigabyte of model data until [close]. Calls may come from any thread and run one after another.
 */
public class SpeechEngine private constructor(
    private var handle: Long,
    private val dispatcher: CoroutineDispatcher,
) : AutoCloseable {
    private val lock = ReentrantLock()

    @Volatile
    private var closing = false

    /**
     * Generates speech and hands it to [sink] piece by piece, on a background thread. Returns when everything has been
     * handed over. Cancelling the coroutine stops generation at the next piece.
     *
     * [text] has to be prepared with [SpeechText] if it comes from somebody else. [voice] is a speaker embedding.
     * With the same [seed], text and voice the audio is the same.
     *
     * @throws SpeechEngineException if generation fails or the engine is closed meanwhile.
     */
    public suspend fun speak(
        text: String,
        voice: FloatArray,
        seed: Int = 0,
        maxSeconds: Int = MAX_SECONDS,
        sink: AudioSink,
    ) {
        withContext(dispatcher) {
            val job = currentCoroutineContext().job
            try {
                lock.withLock {
                    checkOpen()
                    NativeTts.synthesize(handle, text.encodeToByteArray(), voice, seed, maxSeconds) { samples ->
                        if (!closing && job.isActive) sink.write(samples)
                        !closing && job.isActive
                    }
                }
            } catch (e: SpeechEngineException) {
                // Cancelling the coroutine makes the engine report CANCELLED, which is not a failure.
                ensureActive()
                throw e
            }
        }
    }

    /** Stops speech in progress and frees the model. Blocks until the engine has let go of it. */
    override fun close() {
        closing = true
        lock.withLock {
            if (handle != 0L) NativeTts.close(handle)
            handle = 0
        }
    }

    private fun checkOpen() {
        if (closing || handle == 0L) {
            throw SpeechEngineException(SpeechEngineException.Reason.CANCELLED, "the engine is closed")
        }
    }

    public companion object {
        /** Samples per second of generated audio. */
        public const val SAMPLE_RATE: Int = 44_100

        /**
         * The most the engine allows, and a bound on how long a hostile message can talk. 200 bytes of prose take about
         * 15 seconds, but 200 digits that are read out one by one take more than a minute.
         */
        public const val MAX_SECONDS: Int = 120

        private const val RECORDING_SAMPLE_RATE = 16_000

        /** Whether this phone can run the engine. Any other call fails if it cannot. */
        public fun isSupported(): Boolean = library.isSuccess

        /**
         * Loads the backbone and decoder files.
         *
         * @throws SpeechEngineException if the phone is not supported or a file cannot be used.
         */
        public suspend fun open(
            backbone: File,
            decoder: File,
            dispatcher: CoroutineDispatcher = Dispatchers.IO,
        ): SpeechEngine {
            var engine: SpeechEngine? = null
            try {
                withContext(dispatcher) {
                    library.getOrThrow()
                    val handle = NativeTts.open(backbone.utf8Path(), decoder.utf8Path(), threads = 0)
                    engine = SpeechEngine(handle, dispatcher)
                }
            } catch (e: CancellationException) {
                // Loading cannot be interrupted, and nobody else is left to free the model.
                engine?.close()
                throw e
            }
            return checkNotNull(engine)
        }

        /**
         * Computes the speaker embedding of a [recording] at 16 kHz. At least one second is needed and only the first
         * 60 seconds are used.
         *
         * @throws SpeechEngineException if the recording or the [encoder] file cannot be used.
         */
        public suspend fun embedSpeaker(
            encoder: File,
            recording: FloatArray,
            dispatcher: CoroutineDispatcher = Dispatchers.IO,
        ): FloatArray = withContext(dispatcher) {
            library.getOrThrow()
            NativeTts.embedSpeaker(encoder.utf8Path(), recording, RECORDING_SAMPLE_RATE)
        }

        private fun File.utf8Path() = path.encodeToByteArray()

        /** Loading is tried once. The outcome cannot change while the app runs. */
        private val library: Result<Unit> by lazy {
            runCatching {
                try {
                    System.loadLibrary("loravoice_tts")
                } catch (e: UnsatisfiedLinkError) {
                    // The app ships the library for 64-bit ARM only.
                    throw unsupported("the speech library does not load", e)
                }
                if (!NativeTts.isCpuSupported()) {
                    throw unsupported("the processor has no dot product or half precision instructions")
                }
                check(NativeTts.abiVersion() == NativeTts.ABI_VERSION) { "the speech library is of another version" }
                if (BuildConfig.DEBUG) NativeTts.setLogging(true)
            }
        }

        private fun unsupported(message: String, cause: Throwable? = null) =
            SpeechEngineException(SpeechEngineException.Reason.UNSUPPORTED_DEVICE, message, cause)
    }
}
