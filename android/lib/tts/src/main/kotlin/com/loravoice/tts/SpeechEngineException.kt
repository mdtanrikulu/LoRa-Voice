package com.loravoice.tts

/** The speech engine could not do what was asked. [message] is for developers, not for users. */
public class SpeechEngineException internal constructor(
    public val reason: Reason,
    message: String,
    cause: Throwable? = null,
) : Exception(message, cause) {
    public enum class Reason {
        /** A parameter is out of range, for example a recording that is too short. */
        ARGUMENT,

        /** A model file is missing, damaged or of another version. */
        MODEL,

        /** Inference failed, for example for lack of memory. */
        ENGINE,

        CANCELLED,

        /** This phone cannot run the engine at all. */
        UNSUPPORTED_DEVICE,
    }

    /** Called by the native library with an `lv_status` and a UTF-8 message. */
    @Suppress("unused")
    internal constructor(status: Int, message: ByteArray) : this(reasonOf(status), message.decodeToString())

    private companion object {
        fun reasonOf(status: Int) = when (status) {
            1 -> Reason.ARGUMENT
            2 -> Reason.MODEL
            4 -> Reason.CANCELLED
            else -> Reason.ENGINE
        }
    }
}
