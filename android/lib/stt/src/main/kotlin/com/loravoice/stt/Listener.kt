package com.loravoice.stt

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.coroutines.coroutineContext

/**
 * Connects the microphone to a recogniser.
 *
 * Whether a piece of audio may be used is decided at the moment it is recorded. Recognition runs behind, so a check
 * there would come too late and let the phone hear its own loudspeaker (section 4.4 of the specification).
 *
 * @param isOpen whether the microphone may be listened to now. Audio is thrown away while it returns false.
 */
public class Listener(
    private val microphone: Microphone,
    private val recognizer: SpeechRecognizer,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val isOpen: () -> Boolean,
) {
    /**
     * Records and recognises while the flow is collected, and releases the microphone afterwards. Calls [onStarted]
     * when the microphone is on. Fails with [java.io.IOException] if it does not work. Collect it once at a time.
     */
    public fun listen(onStarted: () -> Unit = {}): Flow<HeardSpeech> = channelFlow {
        // A null stands for missing audio, after which a new utterance begins.
        val recorded = Channel<FloatArray?>(QUEUED_CHUNKS)
        launch { record(recorded, onStarted) }
        for (samples in recorded) {
            val heard = if (samples != null) recognizer.add(samples) else recognizer.finish()
            heard.forEach { send(it) }
        }
    }.flowOn(dispatcher)

    private suspend fun record(recorded: Channel<FloatArray?>, onStarted: () -> Unit) {
        microphone.open().use { recording ->
            onStarted()
            // Whether audio was queued since the last break, and whether audio was lost since it was queued.
            var inUtterance = false
            var isMissing = false
            while (coroutineContext.isActive) {
                val samples = FloatArray(CHUNK_SAMPLES)
                val wasOpen = isOpen()
                recording.read(samples)
                val isUsable = wasOpen && isOpen()
                if (!isUsable) isMissing = true
                if (isMissing && inUtterance) inUtterance = !recorded.trySend(null).isSuccess
                // If recognition is too slow for this phone, the queue is full and the newest audio is lost. Waiting
                // would lose audio too, but inside the recorder where nobody notices the gap.
                if (isUsable && !(isMissing && inUtterance)) {
                    isMissing = !recorded.trySend(samples).isSuccess
                    if (!isMissing) inUtterance = true
                }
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
