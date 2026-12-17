package com.loravoice.protocol

import java.nio.ByteBuffer
import java.nio.ByteOrder

const val PROTOCOL_VERSION: Byte = 0x01
const val HEADER_SIZE = 13
const val MAX_MESHTASTIC_PAYLOAD = 233
const val MAX_PAYLOAD_SIZE = MAX_MESHTASTIC_PAYLOAD - HEADER_SIZE // 220
const val MAX_RETRIES = 3
const val START_METADATA_SIZE = 8

enum class MessageType(val value: Int) {
    LATENT_START(0x01),
    LATENT_CHUNK(0x02),
    LATENT_END(0x03),
    LATENT_ACK(0x04),
    LATENT_NACK(0x05),
    TEXT_MESSAGE(0x10);

    companion object {
        fun fromValue(value: Int): MessageType =
            entries.first { it.value == value }
    }
}

data class LatentPacket(
    val version: Byte = PROTOCOL_VERSION,
    val msgType: MessageType = MessageType.LATENT_CHUNK,
    val transferId: Long = 0,
    val seqNum: Int = 0,
    val totalChunks: Int = 0,
    val payload: ByteArray = ByteArray(0),
) {

    fun toBytes(): ByteArray {
        val crc = if (payload.isNotEmpty()) crcHqx(payload) else 0
        val buf = ByteBuffer.allocate(HEADER_SIZE + payload.size)
            .order(ByteOrder.LITTLE_ENDIAN)
        buf.put(version)
        buf.put(msgType.value.toByte())
        buf.putInt(transferId.toInt())
        buf.put(seqNum.toByte())
        buf.put(totalChunks.toByte())
        buf.putShort(payload.size.toShort())
        buf.putShort(crc.toShort())
        buf.put(0x00) // reserved
        buf.put(payload)
        return buf.array()
    }

    companion object {
        fun fromBytes(data: ByteArray): LatentPacket {
            if (data.size < HEADER_SIZE)
                throw IllegalArgumentException("Packet too short: ${data.size} < $HEADER_SIZE")

            val buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
            val version = buf.get()
            val msgType = buf.get().toInt() and 0xFF
            val transferId = buf.getInt().toLong() and 0xFFFFFFFFL
            val seqNum = buf.get().toInt() and 0xFF
            val totalChunks = buf.get().toInt() and 0xFF
            val payloadLen = buf.getShort().toInt() and 0xFFFF
            val crc = buf.getShort().toInt() and 0xFFFF
            buf.get() // reserved

            if (version != PROTOCOL_VERSION)
                throw IllegalArgumentException("Unknown protocol version: $version")

            val payload = ByteArray(payloadLen)
            if (data.size < HEADER_SIZE + payloadLen)
                throw IllegalArgumentException(
                    "Payload length mismatch: expected $payloadLen, got ${data.size - HEADER_SIZE}"
                )
            buf.get(payload)

            val actualCrc = if (payload.isNotEmpty()) crcHqx(payload) else 0
            if (actualCrc != crc)
                throw IllegalArgumentException(
                    "CRC mismatch: expected 0x${crc.toString(16).padStart(4, '0')}, " +
                        "got 0x${actualCrc.toString(16).padStart(4, '0')}"
                )

            return LatentPacket(
                version = version,
                msgType = MessageType.fromValue(msgType),
                transferId = transferId,
                seqNum = seqNum,
                totalChunks = totalChunks,
                payload = payload,
            )
        }
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is LatentPacket) return false
        return version == other.version && msgType == other.msgType &&
            transferId == other.transferId && seqNum == other.seqNum &&
            totalChunks == other.totalChunks && payload.contentEquals(other.payload)
    }

    override fun hashCode(): Int {
        var result = version.hashCode()
        result = 31 * result + msgType.hashCode()
        result = 31 * result + transferId.hashCode()
        result = 31 * result + seqNum
        result = 31 * result + totalChunks
        result = 31 * result + payload.contentHashCode()
        return result
    }
}
