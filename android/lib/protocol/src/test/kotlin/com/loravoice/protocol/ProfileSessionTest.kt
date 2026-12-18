package com.loravoice.protocol

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** What the shared scenarios leave to the implementation. */
class ProfileSessionTest {
    private val me = NodeId(1)

    private fun profile(value: Float) =
        assertNotNull(VoiceProfile.encode(VoiceModels.ZONOS3_MINI, FloatArray(192) { if (it == 0) 1f else value }))

    private fun ProfileSession.learn(node: NodeId, profile: VoiceProfile, now: Long) {
        assertNotNull(onText(node, now) { 500 })
        onPacket(node, me, profile.toByteArray(), now + 1_000)
        assertEquals(profile, voiceOf(node, now + 1_000))
    }

    @Test
    fun `the voice not spoken with for the longest time goes first`() {
        val session = ProfileSession(me, VoiceModels.ZONOS3_MINI, maxProfiles = 2)
        session.learn(NodeId(10), profile(0.1f), 0)
        session.learn(NodeId(11), profile(0.2f), 10)
        session.voiceOf(NodeId(10), 15)
        // Hearing from a node is not speaking with its voice.
        session.onText(NodeId(11), 16) { 500 }
        session.learn(NodeId(12), profile(0.3f), 20)
        assertNotNull(session.voiceOf(NodeId(10), 30))
        assertNull(session.voiceOf(NodeId(11), 30))
        assertNotNull(session.voiceOf(NodeId(12), 30))
    }

    @Test
    fun `showing a voice is not speaking with it`() {
        val session = ProfileSession(me, VoiceModels.ZONOS3_MINI, maxProfiles = 2)
        session.learn(NodeId(10), profile(0.1f), 0)
        session.learn(NodeId(11), profile(0.2f), 10)
        assertEquals(profile(0.1f), session.knownVoiceOf(NodeId(10), 15))
        assertNull(session.knownVoiceOf(NodeId(99), 15))
        session.learn(NodeId(12), profile(0.3f), 20)
        // The voice of node 10 was only looked at since, so it is still the one to go.
        assertNull(session.knownVoiceOf(NodeId(10), 30))
        assertNotNull(session.knownVoiceOf(NodeId(11), 30))
    }

    @Test
    fun `invented nodes neither grow memory nor push out voices`() {
        val session = ProfileSession(me, VoiceModels.ZONOS3_MINI, maxProfiles = 1, maxNodes = 4)
        session.learn(NodeId(10), profile(0.1f), 0)
        repeat(50) { assertNotNull(session.onText(NodeId(200 + it), 1) { 500 }) }
        assertNotNull(session.voiceOf(NodeId(10), 2))
        // Node 200 was forgotten, so it counts as new. A remembered one has to wait.
        assertNotNull(session.onText(NodeId(200), 2) { 500 })
        assertNull(session.onText(NodeId(249), 2) { 500 })
    }

    @Test
    fun `a node with nothing pending is forgotten first`() {
        val session = ProfileSession(me, VoiceModels.ZONOS3_MINI, maxProfiles = 1, maxNodes = 2)
        val hour = 3_600_000L
        // Asked long ago, and still within the third retry delay.
        for (at in listOf(0L, hour, 2 * hour)) assertNotNull(session.onText(NodeId(10), at) { 500 })
        val request = ProfileRequest(VoiceModels.ZONOS3_MINI, 0).toByteArray()
        assertNotNull(session.onPacket(NodeId(11), me, request, 2 * hour + 1).send)
        // The reply interval of node 11 is over, so it makes room although it was heard later than node 10.
        assertNotNull(session.onText(NodeId(12), 3 * hour) { 500 })
        assertNull(session.onText(NodeId(10), 3 * hour) { 500 })
    }

    @Test
    fun `jitter is drawn only for a request`() {
        val session = ProfileSession(me, VoiceModels.ZONOS3_MINI)
        session.onText(NodeId(10), 0) { 500 }
        session.onText(NodeId(10), 1) { error("nothing to send") }
    }

    @Test
    fun `a voice is expected until the reply or the end of the window`() {
        val session = ProfileSession(me, VoiceModels.ZONOS3_MINI)
        val ann = NodeId(10)
        assertFalse(session.isExpectingVoiceOf(ann, 0))
        session.onText(ann, 0) { 500 }
        assertTrue(session.isExpectingVoiceOf(ann, 900_500))
        assertFalse(session.isExpectingVoiceOf(ann, 900_501))
        session.onPacket(ann, me, ProfileStatus.UNAVAILABLE.toByteArray(), 1_000)
        assertFalse(session.isExpectingVoiceOf(ann, 1_001))
    }
}
