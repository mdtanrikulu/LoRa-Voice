package com.loravoice.app.voice

import com.loravoice.stt.Microphone
import kotlinx.coroutines.runBlocking
import org.junit.Test
import java.io.IOException
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class VoiceRecorderTest {
    /** Returns 1, 2, 3 and so on, one number per chunk. */
    private class CountingMicrophone : Microphone {
        var chunks = 0
        var isClosed = false

        override fun open() = object : Microphone.Recording {
            override fun read(buffer: FloatArray) = buffer.fill((++chunks).toFloat())

            override fun close() {
                isClosed = true
            }
        }
    }

    private val microphone = CountingMicrophone()

    @Test
    fun `records until told to stop`() = runBlocking {
        val seconds = mutableListOf<Int>()
        val samples = VoiceRecorder(microphone) { true }.record({ microphone.chunks == 125 }) { seconds += it.seconds }
        assertEquals(12.5, samples.size / 16_000.0)
        assertEquals((0..12).toList(), seconds.distinct())
        assertTrue(microphone.isClosed)
    }

    @Test
    fun `stops after a minute`() = runBlocking {
        assertEquals(60 * 16_000, VoiceRecorder(microphone) { true }.record({ false }) {}.size)
    }

    @Test
    fun `leaves out what the phone itself says`() = runBlocking {
        val recorder = VoiceRecorder(microphone) { microphone.chunks > 10 }
        val samples = recorder.record({ microphone.chunks == 20 }) {}
        assertEquals(1f * 11, samples.first())
        assertEquals(16_000, samples.size)
    }

    @Test
    fun `reports a missing microphone`() {
        val recorder = VoiceRecorder({ throw IOException("in use") }) { true }
        assertFailsWith<IOException> { runBlocking { recorder.record({ false }) {} } }
    }
}
