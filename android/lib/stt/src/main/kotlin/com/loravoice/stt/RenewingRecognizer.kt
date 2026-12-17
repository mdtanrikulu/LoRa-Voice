package com.loravoice.stt

/**
 * Starts a recogniser afresh from time to time, for one that remembers everything it has heard since the last
 * [finish] and goes through all of it on every update, as Moonshine does.
 *
 * It prefers to do so in silence. The new session then gets the end of that silence once more, since the voice
 * detector looks back by as much when somebody starts to speak. If nobody is silent for long enough it happens right
 * after an utterance, where what has been said since is recognised first and not repeated.
 */
internal class RenewingRecognizer(
    private val recognizer: SpeechRecognizer,
) : SpeechRecognizer {
    private val recent = ArrayDeque<FloatArray>()
    private var finals = 0
    private var isBetweenUtterances = true

    /** Audio without text since the last utterance ended. */
    private var silentSamples = 0

    override fun add(samples: FloatArray): List<HeardSpeech> {
        val heard = recognizer.add(samples)
        finals += heard.count { it is HeardSpeech.Final }
        if (heard.isNotEmpty()) {
            isBetweenUtterances = heard.last() is HeardSpeech.Final
            silentSamples = 0
        } else if (isBetweenUtterances) {
            silentSamples += samples.size
        }
        recent += samples
        while (recent.sumOf { it.size } - recent.first().size >= LOOK_BACK_SAMPLES) recent.removeFirst()

        val isDue = finals >= PREFERRED_FINALS && silentSamples >= SILENCE_SAMPLES
        val isOverdue = finals >= MOST_FINALS && heard.lastOrNull() is HeardSpeech.Final
        if (!isDue && !isOverdue) return heard
        val silence = recent.toList()
        val rest = finish()
        // Whatever is in the rest was in the recent audio too, and must not be heard twice.
        return if (isDue && rest.isEmpty()) heard + silence.flatMap(::add) else heard + rest
    }

    override fun finish(): List<HeardSpeech> {
        finals = 0
        silentSamples = 0
        isBetweenUtterances = true
        recent.clear()
        return recognizer.finish()
    }

    override fun close() = recognizer.close()

    internal companion object {
        const val PREFERRED_FINALS = 50
        const val MOST_FINALS = 100

        /** Text follows speech by about half a second, so a shorter silence might not be one. */
        const val SILENCE_SAMPLES = Microphone.SAMPLE_RATE * 3 / 2

        /** As much as Moonshine's voice detector looks back by default. */
        const val LOOK_BACK_SAMPLES = 8_192
    }
}
