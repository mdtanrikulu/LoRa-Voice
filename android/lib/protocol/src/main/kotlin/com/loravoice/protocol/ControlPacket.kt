package com.loravoice.protocol

import java.nio.ByteBuffer
import java.nio.ByteOrder

/** A packet on `PRIVATE_APP`, section 3 of the specification. */
public sealed interface ControlPacket {
    /** The packet as it goes over the radio. */
    public fun toByteArray(): ByteArray

    public companion object {
        internal const val MAGIC_0: Byte = 0x4C
        internal const val MAGIC_1: Byte = 0x56
        internal const val VERSION: Byte = 0x02
        internal const val TYPE_VOICE_PROFILE: Byte = 0x01
        internal const val TYPE_PROFILE_REQUEST: Byte = 0x02
        internal const val TYPE_PROFILE_STATUS: Byte = 0x03
        internal const val HEADER_SIZE: Int = 4

        /**
         * Reads a packet. Returns null for everything a receiver has to ignore: other applications share the port,
         * so unreadable payloads are normal and not an error.
         */
        public fun parse(payload: ByteArray): ControlPacket? {
            if (payload.size < HEADER_SIZE) return null
            if (payload[0] != MAGIC_0 || payload[1] != MAGIC_1 || payload[2] != VERSION) return null
            return when (payload[3]) {
                TYPE_VOICE_PROFILE -> VoiceProfile.parse(payload)
                TYPE_PROFILE_REQUEST -> ProfileRequest.parse(payload)
                TYPE_PROFILE_STATUS -> ProfileStatus.parse(payload)
                else -> null
            }
        }

        internal fun buffer(size: Int, type: Byte): ByteBuffer = ByteBuffer.allocate(size)
            .order(ByteOrder.LITTLE_ENDIAN)
            .put(MAGIC_0)
            .put(MAGIC_1)
            .put(VERSION)
            .put(type)

        internal fun reader(payload: ByteArray): ByteBuffer =
            ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN)
    }
}

/**
 * Asks a node for its voice profile.
 *
 * @property modelId the voice model the requester can use.
 * @property knownProfileId the profile the requester already holds, or 0.
 */
public data class ProfileRequest(val modelId: Int, val knownProfileId: Int) : ControlPacket {
    init {
        require(modelId in 0..0xFFFF) { "model id does not fit 16 bits" }
    }

    override fun toByteArray(): ByteArray = ControlPacket.buffer(SIZE, ControlPacket.TYPE_PROFILE_REQUEST)
        .putShort(modelId.toShort())
        .putShort(0)
        .putInt(knownProfileId)
        .array()

    internal companion object {
        const val SIZE = 12

        fun parse(payload: ByteArray): ProfileRequest? {
            if (payload.size != SIZE) return null
            val reader = ControlPacket.reader(payload)
            return ProfileRequest(reader.getShort(4).toInt() and 0xFFFF, reader.getInt(8))
        }
    }
}

/** Answers a request without sending a profile. */
public enum class ProfileStatus(private val code: Byte) : ControlPacket {
    /** The profile named in the request is current. */
    UNCHANGED(0x01),

    /** The node shares no profile for the requested model. */
    UNAVAILABLE(0x02),
    ;

    override fun toByteArray(): ByteArray =
        ControlPacket.buffer(SIZE, ControlPacket.TYPE_PROFILE_STATUS).put(code).array()

    internal companion object {
        const val SIZE = 8

        fun parse(payload: ByteArray): ProfileStatus? =
            if (payload.size == SIZE) entries.find { it.code == payload[4] } else null
    }
}
