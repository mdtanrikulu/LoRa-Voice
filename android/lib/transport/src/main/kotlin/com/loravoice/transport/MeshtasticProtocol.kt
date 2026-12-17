package com.loravoice.transport

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Minimal protobuf encoder/decoder for the Meshtastic message types we need.
 * Avoids a full protobuf dependency — only handles MeshPacket, Data, ToRadio, FromRadio.
 *
 * Wire format reference: https://protobuf.dev/programming-guides/encoding/
 */
object MeshtasticProtocol {

    data class ReceivedPacket(
        val fromId: Long,
        val portNum: Int,
        val payload: ByteArray,
    )

    // protobuf wire types
    private const val WIRE_VARINT = 0
    private const val WIRE_LEN = 2
    private const val WIRE_32 = 5

    /**
     * Build a MeshPacket protobuf message.
     *
     * MeshPacket {
     *   fixed32 from = 1;  // we don't set from — radio fills it
     *   fixed32 to = 2;
     *   Data decoded = 3 { PortNum portnum = 1; bytes payload = 2; }
     *   bool want_ack = 7;
     * }
     */
    fun buildMeshPacket(
        destId: Long,
        portNum: Int,
        payload: ByteArray,
        wantAck: Boolean = true,
    ): ByteArray {
        val out = ByteArrayOutputStream()

        // field 2: to (fixed32)
        out.writeTag(2, WIRE_32)
        out.writeFixed32(destId.toInt())

        // field 3: decoded (Data message, length-delimited)
        val dataMsg = ByteArrayOutputStream()
        // Data.portnum (field 1, varint)
        dataMsg.writeTag(1, WIRE_VARINT)
        dataMsg.writeVarint(portNum)
        // Data.payload (field 2, bytes)
        dataMsg.writeTag(2, WIRE_LEN)
        dataMsg.writeVarint(payload.size)
        dataMsg.write(payload)

        val dataMsgBytes = dataMsg.toByteArray()
        out.writeTag(3, WIRE_LEN)
        out.writeVarint(dataMsgBytes.size)
        out.write(dataMsgBytes)

        // field 7: want_ack (varint, bool)
        if (wantAck) {
            out.writeTag(7, WIRE_VARINT)
            out.writeVarint(1)
        }

        return out.toByteArray()
    }

    /**
     * Wrap a MeshPacket in a ToRadio envelope.
     * ToRadio { MeshPacket packet = 1; }
     */
    fun wrapToRadio(meshPacket: ByteArray): ByteArray {
        val out = ByteArrayOutputStream()
        out.writeTag(1, WIRE_LEN)
        out.writeVarint(meshPacket.size)
        out.write(meshPacket)
        return out.toByteArray()
    }

    /**
     * Parse a FromRadio message, extract the MeshPacket if present.
     * FromRadio { uint32 id = 1; MeshPacket packet = 2; ... }
     */
    fun parseFromRadio(data: ByteArray): ReceivedPacket? {
        val fields = parseFields(data)
        // field 2 = MeshPacket
        val meshPacketBytes = fields[2] ?: return null
        return parseMeshPacket(meshPacketBytes)
    }

    private fun parseMeshPacket(data: ByteArray): ReceivedPacket? {
        var fromId: Long = 0
        var portNum = 0
        var payload = ByteArray(0)

        val buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
        while (buf.hasRemaining()) {
            val tag = readVarint(buf).toInt()
            val fieldNum = tag shr 3
            val wireType = tag and 0x07

            when (wireType) {
                WIRE_VARINT -> {
                    val value = readVarint(buf)
                    // skip — we don't use varint fields from MeshPacket at top level
                }
                WIRE_32 -> {
                    val value = buf.getInt().toLong() and 0xFFFFFFFFL
                    when (fieldNum) {
                        1 -> fromId = value
                        2 -> {} // to
                    }
                }
                WIRE_LEN -> {
                    val len = readVarint(buf).toInt()
                    val bytes = ByteArray(len)
                    buf.get(bytes)
                    when (fieldNum) {
                        3 -> {
                            // Data message — parse portnum and payload
                            val dataFields = parseFields(bytes)
                            val pnBytes = dataFields[1]
                            if (pnBytes != null) {
                                portNum = readVarint(ByteBuffer.wrap(pnBytes)).toInt()
                            }
                            payload = dataFields[2] ?: ByteArray(0)
                        }
                    }
                }
                else -> break // unknown wire type
            }
        }

        if (payload.isEmpty() && portNum == 0) return null
        return ReceivedPacket(fromId, portNum, payload)
    }

    /**
     * Parse all fields from a protobuf message into a map of field_number -> raw bytes.
     * For varint fields, stores the varint bytes. For length-delimited, stores the content.
     */
    private fun parseFields(data: ByteArray): Map<Int, ByteArray> {
        val result = mutableMapOf<Int, ByteArray>()
        val buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)

        while (buf.hasRemaining()) {
            val tag: Int
            try {
                tag = readVarint(buf).toInt()
            } catch (_: Exception) {
                break
            }
            val fieldNum = tag shr 3
            val wireType = tag and 0x07

            when (wireType) {
                WIRE_VARINT -> {
                    val start = buf.position()
                    readVarint(buf) // consume
                    val end = buf.position()
                    val bytes = ByteArray(end - start)
                    data.copyInto(bytes, 0, start, end)
                    result[fieldNum] = bytes
                }
                WIRE_LEN -> {
                    val len = readVarint(buf).toInt()
                    if (buf.remaining() < len) break
                    val bytes = ByteArray(len)
                    buf.get(bytes)
                    result[fieldNum] = bytes
                }
                WIRE_32 -> {
                    if (buf.remaining() < 4) break
                    val bytes = ByteArray(4)
                    buf.get(bytes)
                    result[fieldNum] = bytes
                }
                1 -> { // 64-bit
                    if (buf.remaining() < 8) break
                    val bytes = ByteArray(8)
                    buf.get(bytes)
                    result[fieldNum] = bytes
                }
                else -> break
            }
        }
        return result
    }

    private fun readVarint(buf: ByteBuffer): Long {
        var result = 0L
        var shift = 0
        while (buf.hasRemaining()) {
            val b = buf.get().toInt() and 0xFF
            result = result or ((b.toLong() and 0x7F) shl shift)
            if (b and 0x80 == 0) return result
            shift += 7
            if (shift >= 64) throw IllegalArgumentException("Varint too long")
        }
        throw IllegalArgumentException("Truncated varint")
    }

    // extension helpers for encoding
    private fun ByteArrayOutputStream.writeTag(fieldNum: Int, wireType: Int) {
        writeVarint((fieldNum shl 3) or wireType)
    }

    private fun ByteArrayOutputStream.writeVarint(value: Int) {
        var v = value
        while (v and 0x7F.inv() != 0) {
            write((v and 0x7F) or 0x80)
            v = v ushr 7
        }
        write(v and 0x7F)
    }

    private fun ByteArrayOutputStream.writeFixed32(value: Int) {
        write(value and 0xFF)
        write((value shr 8) and 0xFF)
        write((value shr 16) and 0xFF)
        write((value shr 24) and 0xFF)
    }
}
