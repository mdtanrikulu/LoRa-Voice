package com.loravoice.stt

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.coroutines.coroutineContext
import kotlin.math.abs

/**
 * Connects the microphone to a recogniser.
 *
 * Whether a piece of audio may be used is decided at the moment it is recorded. Recognition runs behind, so a check
 * there would come too late and let the phone hear its own loudspeaker (section 4.4 of the specification).
 *
 * @param onLevel gets the loudest sample of every piece of audio, from 0 to 1, and 0 when the microphone goes off.
 *   Called from another thread.
 * @param isOpen whether the microphone may be listened to now. Audio is thrown away while it returns false.
 */
public class Listener(
    private val microphone: Microphone,
    private val recognizer: SpeechRecognizer,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val onLevel: (Float) -> Unit = {},
    private val isOpen: () -> Boolean,
) {
    /**
     * Recognises while the flow is collected. The microphone is in use only while [wanted] is true. When it turns
     * false the microphone is released and what was said so far is completed, so that somebody who lets go of a talk
     * button keeps their last words. Every [HeardSpeech.Partial] is followed by a [HeardSpeech.Final] sooner or later.
     *
     * Calls [onMicrophone] when the microphone goes on and off, from another thread. Fails with
     * [java.io.IOException] if the microphone does not work. Collect it once at a time.
     */
    public fun listen(
        wanted: Flow<Boolean> = flowOf(true),
        onMicrophone: (isOn: Boolean) -> Unit = {},
    ): Flow<HeardSpeech> = channelFlow {
        // A null stands for missing audio, after which a new utterance begins.
        val recorded = Channel<FloatArray?>(QUEUED_CHUNKS)
        launch {
            // The end of an utterance that did not fit into the queue when the microphone went off.
            var owesEnd = false
            wanted.distinctUntilChanged().collectLatest { isWanted ->
                if (!isWanted) return@collectLatest
                if (owesEnd) recorded.send(null)
                try {
                    // Recording blocks its thread. In a coroutine of its own it leaves this one free to learn that
                    // the microphone is no longer wanted.
                    coroutineScope { launch { record(recorded, onMicrophone) } }
                } finally {
                    owesEnd = !recorded.trySend(null).isSuccess
                }
            }
        }
        // The last guess that no finished utterance has replaced yet.
        var guess: String? = null
        for (samples in recorded) {
            val heard = if (samples != null) recognizer.add(samples) else recognizer.finish()
            for (speech in heard) {
                guess = (speech as? HeardSpeech.Partial)?.text
                send(speech)
            }
            if (samples == null) {
                // A recogniser that ends an utterance without a word would leave the guess standing for ever.
                guess?.let { send(HeardSpeech.Final(it)) }
                guess = null
            }
        }
    }.flowOn(dispatcher)

    private suspend fun record(recorded: Channel<FloatArray?>, onMicrophone: (Boolean) -> Unit) {
        microphone.open().use { recording ->
            onMicrophone(true)
            try {
                // Whether audio was queued since the last break, and whether audio was lost since it was queued.
                var inUtterance = false
                var isMissing = false
                while (coroutineContext.isActive) {
                    val samples = FloatArray(CHUNK_SAMPLES)
                    val wasOpen = isOpen()
                    recording.read(samples)
                    onLevel(samples.maxOf { abs(it) }.coerceAtMost(1f))
                    val isUsable = wasOpen && isOpen()
                    if (!isUsable) isMissing = true
                    if (isMissing && inUtterance) inUtterance = !recorded.trySend(null).isSuccess
                    // If recognition is too slow for this phone, the queue is full and the newest audio is lost.
                    // Waiting would lose audio too, but inside the recorder where nobody notices the gap.
                    if (isUsable && !(isMissing && inUtterance)) {
                        isMissing = !recorded.trySend(samples).isSuccess
                        if (!isMissing) inUtterance = true
                    }
                }
            } finally {
                onLevel(0f)
                onMicrophone(false)
            }
        }
    }

    private companion object {
        /** 32 ms, the step of Moonshine's voice detector. */
        const val CHUNK_SAMPLES = 512

        /** About ten seconds. */
        const val QUEUED_CHUNKS = 320
    }
}
