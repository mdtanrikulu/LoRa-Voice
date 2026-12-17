package com.loravoice.stt

/** Speech that was recognised. */
public sealed interface HeardSpeech {
    public val text: String

    /** A guess while the person is still speaking. The next one replaces it. */
    public data class Partial(override val text: String) : HeardSpeech

    /** A finished utterance. */
    public data class Final(override val text: String) : HeardSpeech
}

/**
 * Turns a stream of audio into text. Not thread safe, except that [close] may be called at any time and then waits
 * for a call in progress.
 */
public interface SpeechRecognizer : AutoCloseable {
    /** Adds audio at [Microphone.SAMPLE_RATE] and reports what it completes. Takes a while. */
    public fun add(samples: FloatArray): List<HeardSpeech>

    /** Ends the current utterance, because no audio follows or some of it is missing, and reports the rest of it. */
    public fun finish(): List<HeardSpeech>

    override fun close()
}
