package com.loravoice.protocol

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ControlPacketTest {
    private val random = Random(7)

    private fun embedding() = FloatArray(192) { random.nextFloat() * 2 - 1 }

    private fun profile() = assertNotNull(VoiceProfile.encode(VoiceModels.ZONOS3_MINI, embedding()))

    @Test
    fun `random bytes never crash the parser and never parse as a profile`() {
        repeat(20_000) {
            val payload = random.nextBytes(random.nextInt(0, 240))
            byteArrayOf(0x4C, 0x56, 0x02, random.nextInt(0, 5).toByte())
                .copyInto(payload, endIndex = minOf(4, payload.size))
            assertTrue(ControlPacket.parse(payload) !is VoiceProfile)
        }
    }

    @Test
    fun `every single bit flip in a profile is noticed`() {
        val packet = profile().toByteArray()
        for (bit in 0 until packet.size * 8) {
            val damaged = packet.copyOf()
            damaged[bit / 8] = (damaged[bit / 8].toInt() xor (1 shl (bit % 8))).toByte()
            assertNull(ControlPacket.parse(damaged), "bit $bit")
        }
    }

    @Test
    fun `quantising a decoded profile again gives the same profile`() {
        repeat(200) {
            val profile = profile()
            assertEquals(profile, VoiceProfile.encode(profile.modelId, profile.embedding()))
        }
    }

    @Test
    fun `quantising is off by at most half a step`() {
        val original = embedding()
        val profile = assertNotNull(VoiceProfile.encode(VoiceModels.ZONOS3_MINI, original))
        profile.embedding().forEachIndexed { index, value ->
            assertEquals(original[index], value, profile.scale * 0.5001f)
        }
    }

    @Test
    fun `the packet of a profile cannot be changed from outside`() {
        val profile = profile()
        val id = profile.id
        profile.toByteArray().fill(0)
        val source = profile.toByteArray()
        val parsed = assertNotNull(VoiceProfile.parse(source))
        source.fill(0)
        assertEquals(id, profile.id)
        assertEquals(id, parsed.id)
    }

    @Test
    fun `profiles of unregistered models use any dimension that fits`() {
        val largest = assertNotNull(VoiceProfile.encode(0x8001, FloatArray(VoiceProfile.MAX_DIMENSION) { 1f }))
        assertEquals(219, largest.toByteArray().size)
        assertEquals(largest, ControlPacket.parse(largest.toByteArray()))
        assertFailsWith<IllegalArgumentException> { VoiceProfile.encode(0x8001, FloatArray(204) { 1f }) }
        assertFailsWith<IllegalArgumentException> { VoiceProfile.encode(1, FloatArray(191) { 1f }) }
    }

    @Test
    fun `a voice does not end up in logs by accident`() {
        assertEquals("VoiceProfile", profile().toString())
    }

    @Test
    fun `node numbers are written the way Meshtastic writes them`() {
        assertEquals("!0a0a0a0a", NodeId(168430090).toString())
        assertEquals("!ffffffff", NodeId.BROADCAST.toString())
        assertEquals(NodeId(0xDEADBEEF.toInt()), NodeId.parse(" !deadbeef"))
        listOf("", "!", "!123", "!xxxxxxxx", "!+1234567", "!123456789").forEach { assertNull(NodeId.parse(it), it) }
    }
}
