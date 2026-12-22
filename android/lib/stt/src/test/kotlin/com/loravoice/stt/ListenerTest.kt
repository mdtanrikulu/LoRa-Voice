package com.loravoice.stt

import com.loravoice.stt.HeardSpeech.Final
import com.loravoice.stt.HeardSpeech.Partial
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.launchIn
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import java.io.IOException
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class ListenerTest {
    /** Delivers chunks whose samples are 1, 2, 3 and so on. [beforeRead] sees the number of the next chunk. */
    private class FakeMicrophone(private val beforeRead: (Int) -> Unit = {}) : Microphone {
        @Volatile
        var isClosed = false

        @Volatile
        var openings = 0

        // Goes on over all recordings, as time does.
        private var count = 0

        override fun open() = object : Microphone.Recording {
            init {
                openings++
                isClosed = false
            }

            override fun read(buffer: FloatArray) {
                beforeRead(++count)
                Thread.sleep(1)
                buffer.fill(count.toFloat())
            }

            override fun close() {
                isClosed = true
            }
        }
    }

    /** "Recognises" the numbers of the chunks in an utterance. */
    private class FakeRecognizer(private val work: () -> Unit = {}) : SpeechRecognizer {
        private val chunks = mutableListOf<Int>()

        override fun add(samples: FloatArray): List<HeardSpeech> {
            work()
            chunks += samples.first().toInt()
            return emptyList()
        }

        override fun finish(): List<HeardSpeech> =
            listOf(Final(chunks.joinToString(" "))).also { chunks.clear() }

        override fun close() = Unit
    }

    private fun listen(
        microphone: Microphone,
        recognizer: SpeechRecognizer = FakeRecognizer(),
        utterances: Int,
        isOpen: () -> Boolean,
    ): List<List<Int>> = runBlocking {
        withTimeout(10_000) {
            Listener(microphone, recognizer, isOpen = isOpen).listen().take(utterances).toList()
                .map { heard -> heard.text.split(" ").map(String::toInt) }
        }
    }

    @Test
    fun `nothing recorded while the loudspeaker plays is recognised`() {
        var chunk = 0
        val microphone = FakeMicrophone { chunk = it }
        val heard = listen(microphone, utterances = 2) { chunk !in 4..8 && chunk !in 12..14 }
        // The gate is read before and after recording, so a chunk that only touches playback is dropped as well.
        assertEquals(listOf(listOf(1, 2, 3), listOf(10, 11)), heard)
        assertTrue(microphone.isClosed)
    }

    @Test
    fun `a phone that is too slow loses audio but does not join what is left`() {
        val gate = CountDownLatch(1)
        val microphone = FakeMicrophone { if (it == 500) gate.countDown() }
        val heard = listen(microphone, FakeRecognizer { gate.await() }, utterances = 1) { true }
        assertEquals((1..heard.single().size).toList(), heard.single())
        assertTrue(heard.single().size < 400)
    }

    @Test
    fun `a broken microphone ends the flow and is released`() {
        val microphone = FakeMicrophone { if (it == 3) throw IOException("gone") }
        assertFailsWith<IOException> { listen(microphone, utterances = 1) { true } }
        assertTrue(microphone.isClosed)
    }

    @Test
    fun `the microphone is released when nobody listens any more`() = runBlocking {
        val microphone = FakeMicrophone()
        val heard = CopyOnWriteArrayList<HeardSpeech>()
        val job = Listener(microphone, FakeRecognizer()) { true }.listen().onEach { heard += it }.launchIn(this)
        delay(50)
        job.cancel()
        withTimeout(5_000) { while (!microphone.isClosed) delay(5) }
    }

    @Test
    fun `the microphone is used only while it is wanted and the last words are kept`() = runBlocking {
        val wanted = MutableStateFlow(false)
        val microphone = FakeMicrophone()
        val states = CopyOnWriteArrayList<Boolean>()
        val heard = CopyOnWriteArrayList<HeardSpeech>()
        val job = Listener(microphone, FakeRecognizer()) { true }.listen(wanted) { states += it }
            .onEach { heard += it }.launchIn(this)
        delay(50)
        assertEquals(0, microphone.openings)

        wanted.value = true
        withTimeout(5_000) { while (microphone.openings == 0) delay(5) }
        delay(50)
        wanted.value = false
        // Letting go ends the utterance, without waiting for a pause that the recogniser would notice.
        withTimeout(5_000) { while (heard.isEmpty()) delay(5) }
        assertTrue(microphone.isClosed)
        assertEquals(listOf(true, false), states.toList())
        val first = heard.single().text.split(" ").map(String::toInt)
        assertEquals((1..first.size).toList(), first)

        wanted.value = true
        withTimeout(5_000) { while (microphone.openings == 1) delay(5) }
        delay(50)
        wanted.value = false
        withTimeout(5_000) { while (heard.size == 1) delay(5) }
        // Nothing of the first time is heard again.
        assertTrue(heard[1].text.split(" ").first().toInt() > first.last())
        job.cancel()
    }

    @Test
    fun `a guess is completed when the recogniser ends without a word`() = runBlocking {
        val recognizer = object : SpeechRecognizer {
            override fun add(samples: FloatArray) = listOf(Partial("hello th"))

            override fun finish() = emptyList<HeardSpeech>()

            override fun close() = Unit
        }
        val wanted = MutableStateFlow(true)
        val heard = CopyOnWriteArrayList<HeardSpeech>()
        val job = Listener(FakeMicrophone(), recognizer) { true }.listen(wanted).onEach { heard += it }.launchIn(this)
        withTimeout(5_000) { while (heard.isEmpty()) delay(5) }
        wanted.value = false
        withTimeout(5_000) { while (heard.last() !is Final) delay(5) }
        assertEquals(Final("hello th"), heard.last())
        assertEquals(1, heard.count { it is Final })
        job.cancel()
    }

    @Test
    fun `the level follows the microphone and ends at zero`() = runBlocking {
        val levels = CopyOnWriteArrayList<Float>()
        val microphone = FakeMicrophone()
        val wanted = MutableStateFlow(true)
        val job = Listener(microphone, FakeRecognizer(), onLevel = { levels += it }) { true }.listen(wanted)
            .launchIn(this)
        withTimeout(5_000) { while (levels.size < 3) delay(5) }
        wanted.value = false
        withTimeout(5_000) { while (!microphone.isClosed) delay(5) }
        delay(20)
        // The fake samples are far louder than real ones can be.
        assertTrue(levels.dropLast(1).all { it == 1f })
        assertEquals(0f, levels.last())
        job.cancel()
    }
}
