package com.loravoice.tts

/**
 * Receives audio while speech is generated, on the thread that called the engine. The array belongs to the receiver.
 */
internal fun interface AudioChunkListener {
    /** Returns whether to go on. Blocking here slows generation down to the speed of playback. */
    fun onChunk(samples: FloatArray): Boolean
}

/**
 * Functions of the `loravoice_tts` library. See `native/include/loravoice_tts.h` for their contracts and
 * `native/jni/loravoice_jni.cpp` for the other side. Strings are UTF-8 bytes. Failures throw [SpeechEngineException].
 */
internal object NativeTts {
    const val ABI_VERSION: Int = 1

    @JvmStatic
    external fun abiVersion(): Int

    /** Whether the processor has the instructions the engine is compiled for. Check before any other engine call. */
    @JvmStatic
    external fun isCpuSupported(): Boolean

    /** Sends the engine's diagnostics to the system log. They are discarded otherwise. */
    @JvmStatic
    external fun setLogging(enabled: Boolean)

    @JvmStatic
    external fun open(backbonePath: ByteArray, decoderPath: ByteArray, threads: Int): Long

    @JvmStatic
    external fun close(engine: Long)

    @JvmStatic
    external fun embedSpeaker(encoderPath: ByteArray, samples: FloatArray, sampleRate: Int): FloatArray

    @JvmStatic
    external fun synthesize(
        engine: Long,
        text: ByteArray,
        embedding: FloatArray?,
        seed: Int,
        maxSeconds: Int,
        listener: AudioChunkListener,
    )
}
