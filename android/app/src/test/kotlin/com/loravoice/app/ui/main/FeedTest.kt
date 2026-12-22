package com.loravoice.app.ui.main

import com.loravoice.app.node.ChatMessage
import com.loravoice.app.node.KnownVoice
import com.loravoice.protocol.NodeId
import com.loravoice.protocol.VoiceModels
import com.loravoice.protocol.VoiceProfile
import org.junit.Test
import kotlin.test.assertEquals

class FeedTest {
    private val voice = VoiceProfile.encode(
        VoiceModels.ZONOS3_MINI,
        FloatArray(VoiceModels.dimensionOf(VoiceModels.ZONOS3_MINI)!!) { (it % 7 - 3) * 0.1f },
    )!!
    private val anna = NodeId(1)
    private val ben = NodeId(2)

    private fun message(id: Long, from: NodeId? = anna) = ChatMessage(id, from, "text $id", delivery = null)

    private fun keys(messages: List<ChatMessage>, voices: Map<NodeId, KnownVoice>) =
        feedOf(messages, voices).map { it.key }

    @Test
    fun `a voice is shown where it arrived`() {
        val messages = listOf(message(1), message(2), message(3))
        assertEquals(listOf("m1", "m2", "m3"), keys(messages, emptyMap()))
        // It arrived when message 2 was the newest one.
        assertEquals(listOf("m1", "m2", "v1", "m3"), keys(messages, mapOf(anna to KnownVoice(voice, since = 2))))
        assertEquals(listOf("m1", "m2", "m3", "v1"), keys(messages, mapOf(anna to KnownVoice(voice, since = 3))))
    }

    @Test
    fun `a voice from before the conversation comes first`() {
        val messages = listOf(message(5), message(6))
        assertEquals(listOf("v1", "m5", "m6"), keys(messages, mapOf(anna to KnownVoice(voice, since = 0))))
        assertEquals(listOf("v2"), keys(emptyList(), mapOf(ben to KnownVoice(voice, since = 0))))
    }

    @Test
    fun `voices that arrive together keep one order`() {
        val voices = mapOf(ben to KnownVoice(voice, since = 1), anna to KnownVoice(voice, since = 1))
        assertEquals(listOf("m1", "v1", "v2", "m2"), keys(listOf(message(1), message(2)), voices))
    }

    @Test
    fun `the size of a text is counted in bytes`() {
        assertEquals(0, bytesOf(""))
        assertEquals(5, bytesOf("hello"))
        // Letters outside the Latin alphabet take two to four bytes each.
        assertEquals(7, bytesOf("grüße"))
        assertEquals(6, bytesOf("你好"))
        assertEquals(4, bytesOf("😀"))
    }
}
