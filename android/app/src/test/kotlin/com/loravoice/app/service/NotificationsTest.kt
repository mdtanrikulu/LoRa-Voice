package com.loravoice.app.service

import com.loravoice.app.R
import com.loravoice.app.node.FakeMesh
import com.loravoice.app.node.FakeRadio
import com.loravoice.app.node.HostState
import com.loravoice.app.node.SharedVoice
import com.loravoice.app.node.VoiceNode
import com.loravoice.app.node.testVoice
import com.loravoice.protocol.NodeId
import com.loravoice.radio.RadioProblem
import com.loravoice.radio.RadioState
import kotlinx.coroutines.flow.flowOf
import org.junit.Test
import kotlin.test.assertEquals

class NotificationsTest {
    private val radio = FakeRadio(NodeId(1), FakeMesh())
    private val node = VoiceNode(radio, ear = null, mouth = null, testVoice(0), flowOf(SharedVoice()), clock = { 0 })
    private val running = HostState.Running(node, radio, canSpeak = true)

    private fun text(radio: RadioState?, host: HostState = running, isHandsFree: Boolean = false) =
        Notifications.nodeText(host, radio, isHandsFree)

    @Test
    fun `a radio that has failed is not called connecting`() {
        assertEquals(R.string.status_radio_unreachable, text(RadioState.Failed(RadioProblem.UNREACHABLE)))
        assertEquals(R.string.status_radio_firmware, text(RadioState.Failed(RadioProblem.FIRMWARE_TOO_OLD)))
        assertEquals(R.string.status_radio_reconnecting, text(RadioState.Reconnecting))
        assertEquals(R.string.status_radio_connecting, text(RadioState.Connecting))
    }

    @Test
    fun `a connected node says whether the microphone stays on`() {
        val connected = RadioState.Connected(NodeId(1), emptyList())
        assertEquals(R.string.notification_running, text(connected))
        assertEquals(R.string.notification_hands_free, text(connected, isHandsFree = true))
        assertEquals(R.string.status_starting, text(null, HostState.Starting))
    }
}
