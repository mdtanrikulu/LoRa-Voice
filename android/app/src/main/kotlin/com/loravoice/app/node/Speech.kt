package com.loravoice.app.node

import com.loravoice.stt.HeardSpeech
import kotlinx.coroutines.flow.Flow

/** The model that recognises speech in the language of the settings is not on this phone. */
class HearingModelMissingException : Exception("no speech recognition model for this language")

/** Listens to the user. */
fun interface Ear {
    /**
     * Uses the microphone while the flow is collected. Nothing that was recorded while the phone was speaking may come
     * out of it. Calls [onStarted] when the microphone is on, from any thread. Fails with an exception if listening is
     * not possible, with a [HearingModelMissingException] if only the model is missing.
     */
    fun listen(onStarted: () -> Unit): Flow<HeardSpeech>
}

/** Speaks to the user. */
interface Mouth {
    /** The text that will be spoken for [message], or null if there is nothing to say. */
    fun prepare(message: String): String?

    /**
     * Speaks prepared text with a speaker embedding and returns when it has been heard. Returns false if the phone may
     * not make sound now, for example during a call. Fails with an exception if speaking does not work.
     */
    suspend fun speak(text: String, voice: FloatArray): Boolean
}
