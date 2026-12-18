package com.loravoice.app.audio

import com.loravoice.protocol.HalfDuplexGate
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.Test
import java.io.IOException
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** In real time, because playback uses threads. */
class LoudspeakerTest {
    private val now = AtomicLong()
    private val gate = HalfDuplexGate { now.get() }
    private val focus = FakeFocus()
    private val output = FakeOutput()
    private val loudspeaker = Loudspeaker(output, focus, gate, Dispatchers.IO)

    private class FakeFocus : AudioFocus {
        var isAvailable = true
        var held = 0
        lateinit var lose: () -> Unit

        override fun request(onLost: () -> Unit): Boolean {
            if (isAvailable) held++
            lose = onLost
            return isAvailable
        }

        override fun abandon() {
            held = 0
        }
    }

    private inner class FakeOutput : AudioOutput {
        val samples = AtomicInteger()
        val started = CompletableDeferred<Unit>()
        var isGateOpenWhilePlaying = false
        var failure: IOException? = null
        var writeMillis = 0L
        var isClosed = false

        override fun open() = object : AudioOutput.Playback {
            override fun write(samples: FloatArray) {
                failure?.let { throw it }
                if (gate.isMicrophoneOpen()) isGateOpenWhilePlaying = true
                Thread.sleep(writeMillis)
                this@FakeOutput.samples.addAndGet(samples.size)
                started.complete(Unit)
            }

            override suspend fun drain() {
                if (gate.isMicrophoneOpen()) isGateOpenWhilePlaying = true
            }

            override fun close() {
                isClosed = true
            }
        }
    }

    private fun test(body: suspend () -> Unit) = runBlocking { withTimeout(20_000) { body() } }

    @Test
    fun `everything is played with the microphone closed until shortly after`() = test {
        val isOpenBeforeFirstSample = CompletableDeferred<Boolean>()
        assertTrue(
            loudspeaker.play { sink ->
                isOpenBeforeFirstSample.complete(gate.isMicrophoneOpen())
                repeat(40) { sink.write(FloatArray(10_000)) }
            },
        )
        assertTrue(isOpenBeforeFirstSample.await())
        assertEquals(400_000, output.samples.get())
        assertFalse(output.isGateOpenWhilePlaying)
        assertFalse(gate.isMicrophoneOpen())
        now.set(299)
        assertFalse(gate.isMicrophoneOpen())
        now.set(300)
        assertTrue(gate.isMicrophoneOpen())
        assertTrue(output.isClosed)
        assertEquals(0, focus.held)
    }

    @Test
    fun `nothing is generated without audio focus`() = test {
        focus.isAvailable = false
        assertFalse(loudspeaker.play { error("not allowed to make sound") })
        assertTrue(gate.isMicrophoneOpen())
    }

    @Test
    fun `a call stops speech`() = test {
        output.writeMillis = 5
        val caller = Dispatchers.Default
        withContext(caller) {
            launch {
                output.started.await()
                focus.lose()
            }
            assertFalse(
                loudspeaker.play { sink ->
                    withContext(Dispatchers.IO) { while (true) sink.write(FloatArray(44_100)) }
                },
            )
        }
        assertTrue(output.isClosed)
        now.set(300)
        assertTrue(gate.isMicrophoneOpen())
    }

    @Test
    fun `a failing output stops generation`() = test {
        output.failure = IOException("unplugged")
        assertFailsWith<IOException> {
            loudspeaker.play { sink -> withContext(Dispatchers.IO) { while (true) sink.write(FloatArray(44_100)) } }
        }
        now.set(300)
        assertTrue(gate.isMicrophoneOpen())
        assertEquals(0, focus.held)
    }

    @Test
    fun `a failing engine stops playback`() = test {
        assertFailsWith<IllegalStateException> {
            loudspeaker.play { sink ->
                sink.write(FloatArray(100))
                error("out of memory")
            }
        }
        now.set(300)
        assertTrue(gate.isMicrophoneOpen())
    }

    @Test
    fun `cancelling ends playback soon`() = test {
        output.writeMillis = 5
        withContext(Dispatchers.Default) {
            val playing = launch {
                loudspeaker.play { sink ->
                    sink.write(FloatArray(44_100))
                    delay(Long.MAX_VALUE)
                }
            }
            output.started.await()
            playing.cancelAndJoin()
        }
        assertTrue(output.isClosed)
        assertEquals(0, focus.held)
    }
}
