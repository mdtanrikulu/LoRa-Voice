package com.loravoice.tts

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Minimal WAV file reader/writer.
 *
 * Handles 16-bit PCM and 32-bit float WAV files.
 * No external dependencies — pure JVM I/O.
 */
object AudioIO {

    /**
     * Read a WAV file and return float samples normalized to [-1, 1].
     * Supports 16-bit PCM (format 1) and 32-bit float (format 3).
     */
    fun readWav(path: String): FloatArray {
        val raf = RandomAccessFile(File(path), "r")

        // RIFF header
        val riff = ByteArray(4)
        raf.readFully(riff)
        require(String(riff) == "RIFF") { "Not a WAV file: $path" }
        raf.skipBytes(4) // file size

        val wave = ByteArray(4)
        raf.readFully(wave)
        require(String(wave) == "WAVE") { "Not a WAV file: $path" }

        // find fmt and data chunks
        var audioFormat = 0
        var numChannels = 0
        var sampleRate = 0
        var bitsPerSample = 0
        var dataBytes: ByteArray? = null

        while (raf.filePointer < raf.length()) {
            val chunkId = ByteArray(4)
            raf.readFully(chunkId)
            val chunkSize = readInt32LE(raf)
            val id = String(chunkId)

            when (id) {
                "fmt " -> {
                    audioFormat = readInt16LE(raf)
                    numChannels = readInt16LE(raf)
                    sampleRate = readInt32LE(raf)
                    raf.skipBytes(4) // byte rate
                    raf.skipBytes(2) // block align
                    bitsPerSample = readInt16LE(raf)
                    // skip any remaining fmt bytes
                    val remaining = chunkSize - 16
                    if (remaining > 0) raf.skipBytes(remaining)
                }
                "data" -> {
                    dataBytes = ByteArray(chunkSize)
                    raf.readFully(dataBytes)
                }
                else -> {
                    raf.skipBytes(chunkSize)
                }
            }
        }
        raf.close()

        val data = dataBytes ?: throw IllegalArgumentException("No data chunk in WAV: $path")

        return when {
            audioFormat == 1 && bitsPerSample == 16 -> {
                // PCM 16-bit signed → float
                val buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
                val numSamples = data.size / (2 * numChannels)
                FloatArray(numSamples) { i ->
                    // take first channel if stereo
                    val sample = buf.getShort(i * 2 * numChannels)
                    sample.toFloat() / 32768f
                }
            }
            audioFormat == 3 && bitsPerSample == 32 -> {
                // IEEE float 32-bit
                val buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
                val numSamples = data.size / (4 * numChannels)
                FloatArray(numSamples) { i ->
                    buf.getFloat(i * 4 * numChannels)
                }
            }
            else -> throw IllegalArgumentException(
                "Unsupported WAV format: audioFormat=$audioFormat, bits=$bitsPerSample"
            )
        }
    }

    /**
     * Write float samples to a 16-bit PCM WAV file.
     */
    fun writeWav(path: String, samples: FloatArray, sampleRate: Int) {
        val numSamples = samples.size
        val dataSize = numSamples * 2
        val fileSize = 44 + dataSize

        val buf = ByteBuffer.allocate(fileSize).order(ByteOrder.LITTLE_ENDIAN)

        // RIFF header
        buf.put("RIFF".toByteArray())
        buf.putInt(fileSize - 8)
        buf.put("WAVE".toByteArray())

        // fmt chunk
        buf.put("fmt ".toByteArray())
        buf.putInt(16)          // chunk size
        buf.putShort(1)         // PCM format
        buf.putShort(1)         // mono
        buf.putInt(sampleRate)
        buf.putInt(sampleRate * 2) // byte rate
        buf.putShort(2)         // block align
        buf.putShort(16)        // bits per sample

        // data chunk
        buf.put("data".toByteArray())
        buf.putInt(dataSize)
        for (s in samples) {
            val clamped = s.coerceIn(-1f, 1f)
            buf.putShort((clamped * 32767f).toInt().toShort())
        }

        File(path).writeBytes(buf.array())
    }

    private fun readInt16LE(raf: RandomAccessFile): Int {
        val b = ByteArray(2)
        raf.readFully(b)
        return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).short.toInt() and 0xFFFF
    }

    private fun readInt32LE(raf: RandomAccessFile): Int {
        val b = ByteArray(4)
        raf.readFully(b)
        return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).int
    }
}
