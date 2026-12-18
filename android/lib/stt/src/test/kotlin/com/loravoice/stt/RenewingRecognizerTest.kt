package com.loravoice.stt

import com.loravoice.stt.HeardSpeech.Final
import com.loravoice.stt.HeardSpeech.Partial
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class RenewingRecognizerTest {
    /**
     * Audio is made of numbers: 0 is silence and others are words. Like Moonshine, it shows an utterance while it lasts,
     * ends it after a second of silence, and flushes it in [finish].
     */
    private class FakeMoonshine : SpeechRecognizer {
        val sessions = mutableListOf(mutableListOf<Float>())
        private val words = mutableListOf<Int>()
        private var silence = 0

        override fun add(samples: FloatArray): List<HeardSpeech> {
            sessions.last() += samples.first()
            val word = samples.first().toInt()
            if (word != 0) {
                silence = 0
                if (words.lastOrNull() != word) words += word
                return listOf(Partial(words.joinToString(" ")))
            }
            silence += samples.size
            return if (words.isNotEmpty() && silence >= Microphone.SAMPLE_RATE) finishWords() else emptyList()
        }

        override fun finish(): List<HeardSpeech> {
            sessions += mutableListOf<Float>()
            return if (words.isEmpty()) emptyList() else finishWords()
        }

        private fun finishWords() = listOf(Final(words.joinToString(" "))).also { words.clear() }

        override fun close() = Unit
    }

    private val moonshine = FakeMoonshine()
    private val recognizer = RenewingRecognizer(moonshine)

    private fun hear(word: Int, seconds: Double): List<String> =
        (1..(seconds * Microphone.SAMPLE_RATE / CHUNK).toInt())
            .flatMap { recognizer.add(FloatArray(CHUNK) { word.toFloat() }) }
            .filterIsInstance<Final>()
            .map { it.text }

    @Test
    fun `sessions stay short and every word is heard once`() {
        val heard = (1..220).flatMap { hear(it, seconds = 0.5) + hear(0, seconds = 3.0) }
        assertEquals((1..220).map(Int::toString), heard)
        assertEquals(5, moonshine.sessions.size)
        // The new session begins with the silence that the voice detector wants to look back at.
        val lookBack = RenewingRecognizer.LOOK_BACK_SAMPLES / CHUNK
        assertTrue(moonshine.sessions[1].take(lookBack).all { it == 0f })
    }

    @Test
    fun `it waits for silence, but not for ever`() {
        // The pauses end utterances but are too short to be sure that nobody has begun to speak again.
        val heard = (1..220).flatMap { hear(it, seconds = 0.5) + hear(0, seconds = 1.2) } + hear(0, seconds = 3.0)
        assertEquals((1..220).map(Int::toString), heard)
        assertEquals(3, moonshine.sessions.size)
    }

    @Test
    fun `words in progress are never cut off`() {
        for (word in 1..49) {
            hear(word, seconds = 0.5)
            hear(0, seconds = 3.0)
        }
        hear(50, seconds = 0.5)
        hear(0, seconds = 1.2)
        hear(51, seconds = 20.0)
        assertEquals(1, moonshine.sessions.size)
        assertEquals(listOf("51"), hear(0, seconds = 1.2))
    }

    @Test
    fun `a break in the audio begins a new count`() {
        for (word in 1..49) {
            hear(word, seconds = 0.5)
            hear(0, seconds = 3.0)
        }
        hear(50, seconds = 0.5)
        assertEquals(listOf<HeardSpeech>(Final("50")), recognizer.finish())
        hear(0, seconds = 5.0)
        assertEquals(2, moonshine.sessions.size)
    }

    private companion object {
        const val CHUNK = 512
    }
}
