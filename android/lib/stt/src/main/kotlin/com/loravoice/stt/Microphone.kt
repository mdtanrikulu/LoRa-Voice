package com.loravoice.stt

import android.Manifest
import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.annotation.RequiresPermission
import java.io.IOException

/** Records mono audio at [SAMPLE_RATE]. */
public fun interface Microphone {
    /** Starts recording. Throws [IOException] if the microphone is not available. */
    public fun open(): Recording

    public interface Recording : AutoCloseable {
        /**
         * Fills [buffer] with samples from -1 to 1. Blocks until it is full. Audio that nobody reads is kept for a
         * fraction of a second only and then lost.
         */
        public fun read(buffer: FloatArray)

        /** Stops recording and releases the microphone. */
        override fun close()
    }

    public companion object {
        /** Samples per second. */
        public const val SAMPLE_RATE: Int = 16_000
    }
}

/** The microphone of the phone. */
public object PhoneMicrophone : Microphone {
    // Short, so that a late reader cannot get speech that was recorded while the loudspeaker was still playing after
    // the half-duplex pause has ended.
    private const val BUFFER_MILLIS = 200
    private const val BYTES_PER_SAMPLE = 2

    @RequiresPermission(Manifest.permission.RECORD_AUDIO)
    @SuppressLint("MissingPermission") // checked by the caller; AudioRecord fails to initialise without it
    override fun open(): Microphone.Recording {
        val smallest = AudioRecord.getMinBufferSize(
            Microphone.SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        if (smallest <= 0) throw IOException("the phone cannot record at ${Microphone.SAMPLE_RATE} Hz")
        val record = try {
            AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                Microphone.SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                maxOf(smallest, Microphone.SAMPLE_RATE * BYTES_PER_SAMPLE * BUFFER_MILLIS / 1000),
            )
        } catch (e: SecurityException) {
            throw IOException("the app may not use the microphone", e)
        }
        if (record.state != AudioRecord.STATE_INITIALIZED) {
            record.release()
            throw IOException("the microphone is not available")
        }
        record.startRecording()
        if (record.recordingState != AudioRecord.RECORDSTATE_RECORDING) {
            record.release()
            throw IOException("another app is using the microphone")
        }
        return PhoneRecording(record)
    }

    private class PhoneRecording(private val record: AudioRecord) : Microphone.Recording {
        private var samples = ShortArray(0)

        override fun read(buffer: FloatArray) {
            if (samples.size != buffer.size) samples = ShortArray(buffer.size)
            var filled = 0
            while (filled < samples.size) {
                val count = record.read(samples, filled, samples.size - filled)
                // Zero means that recording has stopped, which would otherwise make this loop spin.
                if (count <= 0) throw IOException("the microphone stopped working (code $count)")
                filled += count
            }
            for (index in buffer.indices) buffer[index] = samples[index] / 32768f
        }

        override fun close() {
            // Releasing stops as well, and unlike stop() does not fail if recording has ended already.
            record.release()
        }
    }
}
