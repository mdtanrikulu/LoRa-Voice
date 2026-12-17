package com.loravoice.app.audio

import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import com.loravoice.tts.SpeechEngine
import kotlinx.coroutines.delay
import java.io.IOException

private val SPEECH: AudioAttributes = AudioAttributes.Builder()
    .setUsage(AudioAttributes.USAGE_MEDIA)
    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
    .build()

/** The loudspeaker, or whatever the user connected instead. */
object PhoneAudioOutput : AudioOutput {
    private const val BUFFER_MILLIS = 500

    /** Samples counted as played are still on their way through the phone for about this long. */
    private const val OUTPUT_LATENCY_MILLIS = 100

    override fun open(): AudioOutput.Playback {
        val smallest = AudioTrack.getMinBufferSize(
            SpeechEngine.SAMPLE_RATE,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_FLOAT,
        )
        val wanted = SpeechEngine.SAMPLE_RATE * Float.SIZE_BYTES * BUFFER_MILLIS / 1000
        val track = try {
            AudioTrack.Builder()
                .setAudioAttributes(SPEECH)
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setSampleRate(SpeechEngine.SAMPLE_RATE)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                        .build(),
                )
                .setTransferMode(AudioTrack.MODE_STREAM)
                .setBufferSizeInBytes(maxOf(smallest, wanted))
                .build()
        } catch (e: UnsupportedOperationException) {
            throw IOException("the phone cannot play speech", e)
        }
        track.play()
        return TrackPlayback(track)
    }

    private class TrackPlayback(private val track: AudioTrack) : AudioOutput.Playback {
        private var written = 0L

        override fun write(samples: FloatArray) {
            var offset = 0
            while (offset < samples.size) {
                val count = track.write(samples, offset, samples.size - offset, AudioTrack.WRITE_BLOCKING)
                if (count <= 0) throw IOException("playback stopped (code $count)")
                offset += count
            }
            written += samples.size
        }

        override suspend fun drain() {
            // The position counts samples and is an unsigned 32-bit number. stop() resets it, but a stream plays what
            // it has after stop(). Very short speech would not even start without it.
            val heard = track.playbackHeadPosition.toUInt().toLong()
            track.stop()
            delay((written - heard) * 1000 / SpeechEngine.SAMPLE_RATE + OUTPUT_LATENCY_MILLIS)
        }

        override fun close() {
            track.pause()
            track.flush()
            track.release()
        }
    }
}

/** Pauses music and stops for calls. */
class PhoneAudioFocus(private val manager: AudioManager) : AudioFocus {
    private var current: AudioFocusRequest? = null

    @Synchronized
    override fun request(onLost: () -> Unit): Boolean {
        val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
            .setAudioAttributes(SPEECH)
            .setOnAudioFocusChangeListener { change -> if (endsSpeech(change)) onLost() }
            .build()
        val isGranted = manager.requestAudioFocus(request) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
        if (isGranted) current = request
        return isGranted
    }

    @Synchronized
    override fun abandon() {
        current?.let(manager::abandonAudioFocusRequest)
        current = null
    }

    internal companion object {
        /**
         * Whether speech has to stop. It goes on under a short sound such as that of a notification. Android does not
         * turn speech down then, as it does with music, but leaves the decision to the app.
         */
        fun endsSpeech(focusChange: Int): Boolean =
            focusChange == AudioManager.AUDIOFOCUS_LOSS || focusChange == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT
    }
}
