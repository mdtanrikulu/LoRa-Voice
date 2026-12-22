package com.loravoice.app.voice

import com.loravoice.stt.Microphone
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlin.math.abs

/**
 * Records a sample of the user's voice, in memory only.
 *
 * @param isOpen whether the microphone hears the user now, and not the phone's own loudspeaker.
 */
class VoiceRecorder(
    private val microphone: Microphone,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val isOpen: () -> Boolean,
) {
    /** @property level the loudest sample of the last moment, from 0 to 1. */
    data class Progress(val seconds: Int, val level: Float)

    /**
     * Records until [shouldStop] or for [MAX_SECONDS], and returns samples at [Microphone.SAMPLE_RATE]. The caller has
     * to overwrite them when done with them. Fails with [java.io.IOException] if the microphone does not work.
     */
    suspend fun record(shouldStop: () -> Boolean, onProgress: (Progress) -> Unit): FloatArray =
        withContext(dispatcher) {
            val samples = FloatArray(MAX_SECONDS * Microphone.SAMPLE_RATE)
            var size = 0
            try {
                microphone.open().use { recording ->
                    val chunk = FloatArray(Microphone.SAMPLE_RATE / CHUNKS_PER_SECOND)
                    while (size < samples.size && !shouldStop()) {
                        currentCoroutineContext().ensureActive()
                        recording.read(chunk)
                        if (!isOpen()) continue
                        chunk.copyInto(samples, size)
                        size += chunk.size
                        onProgress(Progress(size / Microphone.SAMPLE_RATE, chunk.maxOf { abs(it) }))
                    }
                }
                samples.copyOf(size)
            } finally {
                samples.fill(0f)
            }
        }

    companion object {
        /** Less than this gives a poor likeness. */
        const val MIN_SECONDS = 10

        /** The speaker encoder uses no more than this. */
        const val MAX_SECONDS = 60

        /** How often a second the progress is reported. */
        const val CHUNKS_PER_SECOND = 10
    }
}
