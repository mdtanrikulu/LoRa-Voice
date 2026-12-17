package com.loravoice.protocol

import java.util.zip.CRC32

/**
 * How a person sounds: a speaker embedding, quantised and packed for the radio (section 3.1).
 *
 * This is biometric data. Do not log it, and do not store another person's profile without being asked to.
 */
public class VoiceProfile private constructor(private val packet: ByteArray) : ControlPacket {
    private val reader get() = ControlPacket.reader(packet)

    public val modelId: Int get() = reader.getShort(MODEL_OFFSET).toInt() and 0xFFFF

    public val dimension: Int get() = packet[DIMENSION_OFFSET].toInt() and 0xFF

    /** Checksum of the packet and name of the profile. It is not a signature. */
    public val id: Int get() = reader.getInt(VALUES_OFFSET + dimension)

    internal val scale: Float get() = reader.getFloat(SCALE_OFFSET)

    internal fun quantised(index: Int): Byte = packet[VALUES_OFFSET + index]

    /** The embedding to give to the synthesiser. Do not normalise it: its length carries information. */
    public fun embedding(): FloatArray {
        val scale = scale.toDouble()
        return FloatArray(dimension) { (quantised(it) * scale).toFloat() }
    }

    override fun toByteArray(): ByteArray = packet.copyOf()

    override fun equals(other: Any?): Boolean = other is VoiceProfile && packet.contentEquals(other.packet)

    override fun hashCode(): Int = packet.contentHashCode()

    override fun toString(): String = "VoiceProfile"

    public companion object {
        /** The largest dimension whose packet fits the 219 bytes that remain for a control packet. */
        public const val MAX_DIMENSION: Int = 203

        /** Real embeddings stay near 1. Far larger values crash the engine, so a forged profile could do that. */
        private const val MAX_VALUE = 1000f

        private const val MODEL_OFFSET = 4
        private const val ENCODING_OFFSET = 6
        private const val DIMENSION_OFFSET = 7
        private const val SCALE_OFFSET = 8
        private const val VALUES_OFFSET = 12
        private const val ENCODING_INT8: Byte = 0x01

        /**
         * Quantises [embedding]. Returns null if it cannot be represented: it is all zero, too quiet or too loud, has
         * a value that is not finite, or its checksum happens to be the reserved value 0. The user should record again
         * then.
         *
         * @throws IllegalArgumentException if [embedding] does not have the length of the model.
         */
        public fun encode(modelId: Int, embedding: FloatArray): VoiceProfile? {
            require(modelId in 1..0xFFFF) { "not a model id: $modelId" }
            require(embedding.size in 1..MAX_DIMENSION) { "an embedding has 1 to $MAX_DIMENSION values" }
            VoiceModels.dimensionOf(modelId)?.let {
                require(embedding.size == it) { "embeddings of model $modelId have $it values" }
            }
            if (!embedding.all { it.isFinite() }) return null

            // Widths and rounding follow the specification exactly. The same embedding has to give the same profile
            // id on every platform.
            val scale = (embedding.maxOf { kotlin.math.abs(it) }.toDouble() / 127.0).toFloat()
            if (!isUsable(scale)) return null
            val buffer = ControlPacket.buffer(OVERHEAD + embedding.size, ControlPacket.TYPE_VOICE_PROFILE)
                .putShort(modelId.toShort())
                .put(ENCODING_INT8)
                .put(embedding.size.toByte())
                .putFloat(scale)
            for (value in embedding) {
                buffer.put(Math.rint(value.toDouble() / scale).coerceIn(-127.0, 127.0).toInt().toByte())
            }
            val id = checksum(buffer.array())
            if (id == 0) return null
            return VoiceProfile(buffer.putInt(id).array())
        }

        /** Reads a profile packet, or returns null if it is not a valid one. */
        public fun parse(payload: ByteArray): VoiceProfile? {
            if (payload.size !in OVERHEAD + 1..OVERHEAD + MAX_DIMENSION) return null
            if (payload[0] != ControlPacket.MAGIC_0 || payload[1] != ControlPacket.MAGIC_1) return null
            if (payload[2] != ControlPacket.VERSION || payload[3] != ControlPacket.TYPE_VOICE_PROFILE) return null
            if (payload[ENCODING_OFFSET] != ENCODING_INT8) return null
            val profile = VoiceProfile(payload.copyOf())
            if (payload.size != OVERHEAD + profile.dimension) return null
            if (profile.modelId == 0) return null
            if (profile.dimension != (VoiceModels.dimensionOf(profile.modelId) ?: profile.dimension)) return null
            if (!isUsable(profile.scale)) return null
            if ((0 until profile.dimension).any { profile.quantised(it) == Byte.MIN_VALUE }) return null
            if (profile.id == 0 || profile.id != checksum(payload)) return null
            return profile
        }

        /** Whether the largest value that the scale can stand for is one that the synthesiser can take. */
        private fun isUsable(scale: Float): Boolean {
            val largest = (scale.toDouble() * 127.0).toFloat()
            return scale > 0f && largest <= MAX_VALUE
        }

        private fun checksum(packet: ByteArray): Int =
            CRC32().apply { update(packet, 0, packet.size - CHECKSUM_SIZE) }.value.toInt()
    }
}

private const val CHECKSUM_SIZE = 4

/** Bytes of a profile packet that are not embedding values. */
private const val OVERHEAD = 16
