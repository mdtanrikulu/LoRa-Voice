package com.loravoice.protocol

/**
 * The half-duplex rule, section 4.4 of the specification: microphone input is thrown away while the device plays
 * speech and for [tailMillis] after. Without it the device would transcribe its own loudspeaker and send the text
 * back, and two devices in one room would keep each other talking.
 *
 * Thread safe. [clock] returns milliseconds on a monotonic clock.
 */
public class HalfDuplexGate(private val tailMillis: Long = TAIL_MILLIS, private val clock: () -> Long) {
    private var playing = 0
    private var openAt: Long? = null

    /** Call before the first sample reaches the loudspeaker. */
    @Synchronized
    public fun playbackStarted() {
        playing++
    }

    /** Call when the last sample has been heard, not when it has been queued. */
    @Synchronized
    public fun playbackEnded() {
        check(playing > 0) { "playbackEnded without playbackStarted" }
        playing--
        openAt = clock() + tailMillis
    }

    /** Whether audio that the microphone delivers now may be used. */
    @Synchronized
    public fun isMicrophoneOpen(): Boolean = playing == 0 && openAt.let { it == null || clock() >= it }

    public companion object {
        public const val TAIL_MILLIS: Long = 300
    }
}
