package com.loravoice.app.node

import com.loravoice.stt.HeardSpeech
import kotlinx.coroutines.flow.Flow

/** The model that recognises speech in the language of the settings is not on this phone. */
class HearingModelMissingException : Exception("no speech recognition model for this language")

/** Listens to the user. */
fun interface Ear {
    /**
     * Recognises speech while the flow is collected, with the microphone in use only while [wanted] is true. When it
     * turns false, what was said so far is completed: every [HeardSpeech.Partial] is followed by a
     * [HeardSpeech.Final]. Nothing that was recorded while the phone was speaking may come out of it.
     *
     * Calls [onMicrophone] when the microphone goes on and off, from any thread. Fails with an exception if listening
     * is not possible, with a [HearingModelMissingException] if only the model is missing.
     */
    fun listen(wanted: Flow<Boolean>, onMicrophone: (isOn: Boolean) -> Unit): Flow<HeardSpeech>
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
