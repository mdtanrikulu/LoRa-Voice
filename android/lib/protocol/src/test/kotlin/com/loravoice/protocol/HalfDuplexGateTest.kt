package com.loravoice.protocol

import kotlin.test.Test
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class HalfDuplexGateTest {
    private var now = -5_000L
    private val gate = HalfDuplexGate { now }

    @Test
    fun `the microphone is open until something plays`() {
        assertTrue(gate.isMicrophoneOpen())
    }

    @Test
    fun `input is dropped during playback and 300 ms after`() {
        gate.playbackStarted()
        assertFalse(gate.isMicrophoneOpen())
        now += 60_000
        assertFalse(gate.isMicrophoneOpen())
        gate.playbackEnded()
        now += 299
        assertFalse(gate.isMicrophoneOpen())
        now += 1
        assertTrue(gate.isMicrophoneOpen())
    }

    @Test
    fun `overlapping playback keeps it closed until the last one ends`() {
        gate.playbackStarted()
        gate.playbackStarted()
        gate.playbackEnded()
        now += 10_000
        assertFalse(gate.isMicrophoneOpen())
        gate.playbackEnded()
        now += 300
        assertTrue(gate.isMicrophoneOpen())
    }

    @Test
    fun `an end without a start is a mistake`() {
        assertFailsWith<IllegalStateException> { gate.playbackEnded() }
    }
}
