package com.loravoice.app.audio

import com.loravoice.protocol.HalfDuplexGate
import com.loravoice.tts.AudioSink
import com.loravoice.tts.SpeechEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.trySendBlocking
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.job
import kotlinx.coroutines.launch

/** Plays mono audio at 44.1 kHz. */
fun interface AudioOutput {
    fun open(): Playback

    interface Playback : AutoCloseable {
        /** Queues samples. Blocks while the device has enough. */
        fun write(samples: FloatArray)

        /** Waits until everything written has been heard. */
        suspend fun drain()

        /** Stops at once. */
        override fun close()
    }
}

/** Asks other apps to be quiet. */
interface AudioFocus {
    /** Returns false if the phone may not make sound now. Calls [onLost] when somebody else needs the loudspeaker. */
    fun request(onLost: () -> Unit): Boolean

    fun abandon()
}

/**
 * Plays speech while it is generated, and closes the microphone for as long as it can be heard.
 *
 * @param dispatcher runs one blocking thread per playback, apart from the one that generates.
 */
class Loudspeaker(
    private val output: AudioOutput,
    private val focus: AudioFocus,
    private val gate: HalfDuplexGate,
    private val dispatcher: CoroutineDispatcher,
) {
    private class FocusLost : CancellationException("another app needs the loudspeaker")

    /**
     * Plays what [generate] writes to its sink. Returns when the last sample has been heard, or false if the phone
     * may not make sound or had to stop.
     */
    suspend fun play(generate: suspend (AudioSink) -> Unit): Boolean {
        try {
            coroutineScope {
                val job = coroutineContext.job
                if (!focus.request { job.cancel(FocusLost()) }) throw FocusLost()
                val chunks = Channel<FloatArray>(QUEUED_CHUNKS)
                // Without this the generating thread could wait for ever for room in the queue.
                launch(dispatcher) { playAll(chunks) }.invokeOnCompletion { chunks.cancel() }
                generate { samples -> chunks.trySendBlocking(samples).getOrThrow() }
                chunks.close()
            }
            return true
        } catch (_: FocusLost) {
            return false
        } finally {
            focus.abandon()
        }
    }

    private suspend fun playAll(chunks: Channel<FloatArray>) {
        // Until the first samples exist nothing is audible, and the user can go on talking.
        val first = chunks.receiveCatching().getOrNull() ?: return
        gate.playbackStarted()
        try {
            output.open().use { playback ->
                playback.writeAll(first)
                for (samples in chunks) playback.writeAll(samples)
                playback.drain()
            }
        } finally {
            gate.playbackEnded()
        }
    }

    /** Writes small pieces, so that speech stops soon after it is cancelled. */
    private suspend fun AudioOutput.Playback.writeAll(samples: FloatArray) {
        for (start in samples.indices step PIECE_SAMPLES) {
            currentCoroutineContext().ensureActive()
            write(samples.copyOfRange(start, minOf(start + PIECE_SAMPLES, samples.size)))
        }
    }

    private companion object {
        /** A chunk is up to half a second. */
        const val QUEUED_CHUNKS = 16

        /** A tenth of a second. */
        const val PIECE_SAMPLES = SpeechEngine.SAMPLE_RATE / 10
    }
}
