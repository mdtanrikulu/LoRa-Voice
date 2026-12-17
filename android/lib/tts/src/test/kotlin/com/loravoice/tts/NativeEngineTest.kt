package com.loravoice.tts

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assume.assumeNotNull
import org.junit.Before
import java.io.File
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * Runs the real engine through the JNI binding on a desktop JVM. Skipped unless LORAVOICE_JNI_DIR names a directory
 * with the library built by `native/jni/CMakeLists.txt` and LORAVOICE_MODELS_DIR one with the files of
 * `core/models.json`.
 */
class NativeEngineTest {
    private lateinit var models: File

    private val backbone get() = models.resolve("backbone-ptq-out8.gguf")
    private val decoder get() = models.resolve("zac-keep2-q8.gguf")
    private val encoder get() = models.resolve("spk-encoder.gguf")

    @Before
    fun findLibraryAndModels() {
        assumeNotNull(System.getProperty("LORAVOICE_JNI_DIR"), System.getProperty("LORAVOICE_MODELS_DIR"))
        models = File(System.getProperty("LORAVOICE_MODELS_DIR")!!)
        assertTrue(SpeechEngine.isSupported())
    }

    private class Speech : AudioSink {
        val chunks = mutableListOf<FloatArray>()
        val samples get() = chunks.flatMap { it.asIterable() }

        override fun write(samples: FloatArray) {
            chunks += samples
        }
    }

    @Test
    fun `speaks, embeds its own speech, and speaks in that voice`() = runBlocking {
        SpeechEngine.open(backbone, decoder).use { engine ->
            val neutral = FloatArray(192) { if (it % 2 == 0) 0.05f else -0.05f }
            val first = Speech()
            engine.speak("The second team takes the river path.", neutral, seed = 1, sink = first)
            assertTrue(first.chunks.size > 1, "audio arrives in pieces")
            assertTrue(first.samples.size > SpeechEngine.SAMPLE_RATE, "more than a second of audio")
            assertTrue(first.samples.all { abs(it) <= 1f })
            assertTrue(sqrt(first.samples.sumOf { it.toDouble() * it } / first.samples.size) > 0.001, "not silent")

            val again = Speech()
            engine.speak("The second team takes the river path.", neutral, seed = 1, sink = again)
            assertContentEquals(first.samples.toFloatArray(), again.samples.toFloatArray())

            // 44.1 kHz audio taken for 16 kHz is a strange voice, but a valid recording.
            val embedding = SpeechEngine.embedSpeaker(encoder, first.samples.toFloatArray())
            assertEquals(192, embedding.size)
            assertTrue(embedding.all { it.isFinite() } && embedding.any { it != 0f })
            val second = Speech()
            engine.speak("Grüße, 今日は 😀.", embedding, maxSeconds = 2, sink = second)
            assertTrue(second.chunks.isNotEmpty())
        }
    }

    @Test
    fun `stops when the coroutine is cancelled and works afterwards`() = runBlocking {
        SpeechEngine.open(backbone, decoder).use { engine ->
            val started = CompletableDeferred<Unit>()
            val speech = Speech()
            val job = launch(Dispatchers.Default) {
                engine.speak(LONG_TEXT, FloatArray(192) { 0.05f }) {
                    speech.write(it)
                    started.complete(Unit)
                }
            }
            started.await()
            job.cancelAndJoin()
            assertTrue(speech.samples.size < 5 * SpeechEngine.SAMPLE_RATE)
            engine.speak("Still here.", FloatArray(192) { 0.05f }, maxSeconds = 2, sink = Speech())
        }
    }

    @Test
    fun `can be closed while it speaks`() = runBlocking {
        val engine = SpeechEngine.open(backbone, decoder)
        val started = CompletableDeferred<Unit>()
        val speaking = async(Dispatchers.Default) {
            runCatching { engine.speak(LONG_TEXT, FloatArray(192) { 0.05f }) { started.complete(Unit) } }
        }
        started.await()
        engine.close()
        val failure = speaking.await().exceptionOrNull() as SpeechEngineException
        assertEquals(SpeechEngineException.Reason.CANCELLED, failure.reason)
        engine.close()
        assertFailsWith<SpeechEngineException> { engine.speak("No.", FloatArray(192), sink = Speech()) }
        Unit
    }

    @Test
    fun `an exception from the sink reaches the caller`() = runBlocking {
        SpeechEngine.open(backbone, decoder).use { engine ->
            val failure = assertFailsWith<IllegalStateException> {
                engine.speak("Hello there.", FloatArray(192) { 0.05f }) { error("loudspeaker on fire") }
            }
            assertEquals("loudspeaker on fire", failure.message)
        }
    }

    @Test
    fun `the most extreme voice that a packet can carry does no harm`() =
        runBlocking {
            SpeechEngine.open(backbone, decoder).use { engine ->
                val extreme = Speech()
                engine.speak(
                    "Hello.",
                    FloatArray(192) {
                        if (it % 2 ==
                            0
                        ) {
                            1000f
                        } else {
                            -1000f
                        }
                    },
                    maxSeconds = 2,
                    sink = extreme,
                )
                assertTrue(extreme.samples.all { it.isFinite() && abs(it) <= 1f })

                val beyond =
                    assertFailsWith<SpeechEngineException> {
                        engine.speak("Hello.", FloatArray(192) { 1001f }, sink = Speech())
                    }
                assertEquals(SpeechEngineException.Reason.ARGUMENT, beyond.reason)
                engine.speak("Still here.", FloatArray(192) { 0.05f }, maxSeconds = 2, sink = Speech())
            }
        }

    @Test
    fun `failures say what is wrong`() = runBlocking {
        val missing = File("/nonexistent/mödel-😀.gguf")
        val noModel = assertFailsWith<SpeechEngineException> { SpeechEngine.open(missing, missing) }
        assertEquals(SpeechEngineException.Reason.MODEL, noModel.reason)
        assertTrue(noModel.message.orEmpty().contains(missing.path), noModel.message)

        val tooShort = assertFailsWith<SpeechEngineException> { SpeechEngine.embedSpeaker(encoder, FloatArray(100)) }
        assertEquals(SpeechEngineException.Reason.ARGUMENT, tooShort.reason)

        SpeechEngine.open(backbone, decoder).use { engine ->
            val wrongSize = assertFailsWith<SpeechEngineException> {
                engine.speak("Hello.", FloatArray(3), sink = Speech())
            }
            assertEquals(SpeechEngineException.Reason.ARGUMENT, wrongSize.reason)
            assertFailsWith<SpeechEngineException> { engine.speak("", FloatArray(192), sink = Speech()) }
        }
        Unit
    }

    private companion object {
        const val LONG_TEXT =
            "We have reached the north ridge and set up camp near the old hut. The weather is turning and we expect " +
                "snow before midnight. Please send the second team along the river path."
    }
}
