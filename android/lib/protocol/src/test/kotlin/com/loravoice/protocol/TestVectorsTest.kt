package com.loravoice.protocol

import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonPrimitive
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Section 8 of the specification, points 1 and 2. */
class TestVectorsTest {
    private val vectors = Contract.load("test-vectors.json")

    @Test
    fun `every section of the file is tested`() {
        val tested = setOf(
            "profiles",
            "unencodable_embeddings",
            "foreign_profiles",
            "requests",
            "statuses",
            "lenient",
            "invalid_packets",
            "splits",
        )
        assertEquals(tested, vectors.keys - setOf("\$schema", "protocol_version"))
        tested.forEach { assertTrue(vectors.array(it).isNotEmpty(), it) }
    }

    @Test
    fun `profiles encode and decode byte for byte`() {
        for (vector in vectors.objects("profiles")) {
            val name = vector.string("name")
            val profile = VoiceProfile.encode(vector.long("model_id").toInt(), vector.floats("embedding_f32le_hex"))
            assertNotNull(profile, name)
            assertEquals(vector.floats("scale_f32le_hex").single(), profile.scale, name)
            assertEquals(
                vector.array("quantised").map { it.jsonPrimitive.int },
                (0 until profile.dimension).map { profile.quantised(it).toInt() },
                name,
            )
            assertEquals(vector.long("profile_id").toInt(), profile.id, name)
            assertContentEquals(vector.hex("packet_hex"), profile.toByteArray(), name)

            val parsed = assertIs<VoiceProfile>(ControlPacket.parse(vector.hex("packet_hex")), name)
            assertEquals(profile, parsed, name)
            assertContentEquals(bits(vector.floats("decoded_f32le_hex")), bits(parsed.embedding()), name)
        }
    }

    @Test
    fun `embeddings that cannot be represented are refused`() {
        for (vector in vectors.objects("unencodable_embeddings")) {
            val embedding = vector.floats("embedding_f32le_hex")
            assertNull(VoiceProfile.encode(VoiceModels.ZONOS3_MINI, embedding), vector.string("name"))
        }
    }

    @Test
    fun `profiles of unknown models parse`() {
        for (vector in vectors.objects("foreign_profiles")) {
            val profile = assertIs<VoiceProfile>(ControlPacket.parse(vector.hex("packet_hex")), vector.string("name"))
            assertEquals(vector.long("model_id").toInt(), profile.modelId)
            assertEquals(vector.long("profile_id").toInt(), profile.id)
            assertContentEquals(bits(vector.floats("decoded_f32le_hex")), bits(profile.embedding()))
        }
    }

    @Test
    fun `requests build and parse`() {
        for (vector in vectors.objects("requests")) {
            val request = ProfileRequest(vector.long("model_id").toInt(), vector.long("known_profile_id").toInt())
            assertContentEquals(vector.hex("packet_hex"), request.toByteArray(), vector.string("name"))
            assertEquals(request, ControlPacket.parse(vector.hex("packet_hex")), vector.string("name"))
        }
    }

    @Test
    fun `statuses build and parse`() {
        for (vector in vectors.objects("statuses")) {
            val status = status(vector.long("status"))
            assertContentEquals(vector.hex("packet_hex"), status.toByteArray(), vector.string("name"))
            assertEquals(status, ControlPacket.parse(vector.hex("packet_hex")), vector.string("name"))
        }
    }

    @Test
    fun `reserved bytes are ignored`() {
        for (vector in vectors.objects("lenient")) {
            val expected = when (val type = vector.string("type")) {
                "PROFILE_REQUEST" -> {
                    ProfileRequest(vector.long("model_id").toInt(), vector.long("known_profile_id").toInt())
                }

                "PROFILE_STATUS" -> {
                    status(vector.long("status"))
                }

                else -> {
                    error("no test for $type")
                }
            }
            assertEquals(expected, ControlPacket.parse(vector.hex("packet_hex")), vector.string("name"))
        }
    }

    @Test
    fun `invalid packets are ignored`() {
        for (vector in vectors.objects("invalid_packets")) {
            assertNull(ControlPacket.parse(vector.hex("packet_hex")), vector.string("name"))
        }
    }

    @Test
    fun `text splits as given`() {
        for (vector in vectors.objects("splits")) {
            assertEquals(
                vector.array("messages").map { it.jsonPrimitive.content },
                TextMessages.split(vector.string("text"), vector.long("limit").toInt()),
                vector.string("name"),
            )
        }
    }

    private fun status(code: Long) = when (code) {
        1L -> ProfileStatus.UNCHANGED
        2L -> ProfileStatus.UNAVAILABLE
        else -> error("no test for status $code")
    }

    private fun bits(values: FloatArray) = IntArray(values.size) { values[it].toRawBits() }
}
