package com.loravoice.protocol

import com.google.gson.Gson
import com.google.gson.JsonObject
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import java.io.File

/**
 * Validates Kotlin protocol implementation against core/test-vectors.json.
 * Same vectors that the Python implementation must pass.
 */
class TestVectors {

    private lateinit var vectors: Map<String, JsonObject>

    @Before
    fun loadVectors() {
        // test-vectors.json is at repo_root/core/test-vectors.json
        // Gradle test CWD varies — try multiple relative paths from possible roots
        val paths = listOf(
            File("../core/test-vectors.json"),           // from android/
            File("../../core/test-vectors.json"),         // from android/lib/
            File("../../../core/test-vectors.json"),      // from android/lib/protocol/
            File("core/test-vectors.json"),               // from repo root
        )
        val file = paths.firstOrNull { it.exists() }
            ?: throw IllegalStateException(
                "test-vectors.json not found. CWD=${File(".").absolutePath}, tried: ${paths.map { it.absolutePath }}"
            )
        val root = Gson().fromJson(file.readText(), JsonObject::class.java)
        vectors = root.getAsJsonArray("vectors").associate {
            val obj = it.asJsonObject
            obj.get("name").asString to obj
        }
    }

    private fun hexToBytes(hex: String): ByteArray {
        if (hex.isEmpty()) return ByteArray(0)
        return hex.chunked(2).map { it.toInt(16).toByte() }.toByteArray()
    }

    private fun ByteArray.toHex(): String = joinToString("") { "%02x".format(it) }

    @Test
    fun emptyAck() {
        val v = vectors["empty_ack"]!!
        val input = v.getAsJsonObject("input")
        val pkt = LatentPacket(
            version = input.get("version").asByte,
            msgType = MessageType.fromValue(input.get("msg_type").asInt),
            transferId = input.get("transfer_id").asLong,
            seqNum = input.get("seq_num").asInt,
            totalChunks = input.get("total_chunks").asInt,
            payload = hexToBytes(input.get("payload_hex").asString),
        )
        val raw = pkt.toBytes()
        assertEquals(v.get("expected_bytes_hex").asString, raw.toHex())
        assertEquals(v.get("expected_length").asInt, raw.size)
    }

    @Test
    fun chunkHello() {
        val v = vectors["chunk_hello"]!!
        val input = v.getAsJsonObject("input")
        val payload = hexToBytes(input.get("payload_hex").asString)
        val pkt = LatentPacket(
            version = input.get("version").asByte,
            msgType = MessageType.fromValue(input.get("msg_type").asInt),
            transferId = input.get("transfer_id").asLong,
            seqNum = input.get("seq_num").asInt,
            totalChunks = input.get("total_chunks").asInt,
            payload = payload,
        )
        val raw = pkt.toBytes()
        assertEquals(v.get("expected_bytes_hex").asString, raw.toHex())
        assertEquals(v.get("expected_length").asInt, raw.size)
        assertEquals(v.get("expected_crc16").asInt, crcHqx(payload))
    }

    @Test
    fun nackSeq5() {
        val v = vectors["nack_seq5"]!!
        val input = v.getAsJsonObject("input")
        val pkt = LatentPacket(
            version = input.get("version").asByte,
            msgType = MessageType.fromValue(input.get("msg_type").asInt),
            transferId = input.get("transfer_id").asLong,
            seqNum = input.get("seq_num").asInt,
            totalChunks = input.get("total_chunks").asInt,
            payload = hexToBytes(input.get("payload_hex").asString),
        )
        val raw = pkt.toBytes()
        assertEquals(v.get("expected_bytes_hex").asString, raw.toHex())
        assertEquals(v.get("expected_length").asInt, raw.size)
    }

    @Test
    fun startMetadata() {
        val v = vectors["start_metadata"]!!
        val input = v.getAsJsonObject("input")
        val meta = LatentMetadata(
            numCodebooks = input.get("num_codebooks").asInt,
            numFrames = input.get("num_frames").asInt,
            vocabSize = input.get("vocab_size").asInt,
            frameRateHz = input.get("frame_rate_hz").asInt,
        )
        val encoded = encodeStartMetadata(meta)
        assertEquals(v.get("expected_bytes_hex").asString, encoded.toHex())

        val decoded = decodeStartMetadata(encoded)
        assertEquals(meta, decoded)
    }

    @Test
    fun crcValid() {
        val v = vectors["crc_valid"]!!
        val payload = hexToBytes(v.getAsJsonObject("input").get("payload_hex").asString)
        assertEquals(v.get("expected_crc16").asInt, crcHqx(payload))
    }

    @Test
    fun crcCorruptedDiffers() {
        val valid = vectors["crc_valid"]!!
        val corrupted = vectors["crc_corrupted"]!!

        val payload = hexToBytes(corrupted.getAsJsonObject("input").get("payload_hex").asString)
        assertEquals(corrupted.get("expected_crc16").asInt, crcHqx(payload))
        assertNotEquals(valid.get("expected_crc16").asInt, corrupted.get("expected_crc16").asInt)
    }

    @Test
    fun maxPayload() {
        val v = vectors["max_payload"]!!
        val input = v.getAsJsonObject("input")
        val payload = hexToBytes(input.get("payload_hex").asString)
        assertEquals(MAX_PAYLOAD_SIZE, payload.size)

        val pkt = LatentPacket(
            version = input.get("version").asByte,
            msgType = MessageType.fromValue(input.get("msg_type").asInt),
            transferId = input.get("transfer_id").asLong,
            seqNum = input.get("seq_num").asInt,
            totalChunks = input.get("total_chunks").asInt,
            payload = payload,
        )
        val raw = pkt.toBytes()
        assertEquals(v.get("expected_bytes_hex").asString, raw.toHex())
        assertEquals(v.get("expected_length").asInt, raw.size)
        assertEquals(v.get("expected_crc16").asInt, crcHqx(payload))
    }

    @Test
    fun fullTransferRoundtrip() {
        val v = vectors["full_transfer_10x21"]!!
        val packets = v.getAsJsonArray("packets")

        // verify each packet matches expected bytes
        for (pktJson in packets) {
            val obj = pktJson.asJsonObject
            val raw = hexToBytes(obj.get("bytes_hex").asString)
            val pkt = LatentPacket.fromBytes(raw)
            assertEquals(obj.get("seq_num").asInt, pkt.seqNum)
            assertEquals(obj.get("msg_type").asInt, pkt.msgType.value)
            assertEquals(obj.get("payload_length").asInt, pkt.payload.size)

            // re-serialize must produce identical bytes
            assertArrayEquals(raw, pkt.toBytes())
        }
    }
}
