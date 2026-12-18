package com.loravoice.app.node

import com.loravoice.protocol.NodeId
import com.loravoice.radio.Delivery
import com.loravoice.radio.MeshMessage
import com.loravoice.radio.MeshRadio
import com.loravoice.radio.RadioNode
import com.loravoice.radio.RadioProblem
import com.loravoice.radio.RadioState
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class RadioTrialTest {
    /** A radio that does what the test says. */
    private class Radio : MeshRadio {
        val asked = mutableListOf<String>()
        var disconnects = 0

        override val state = MutableStateFlow<RadioState>(RadioState.Disconnected)
        override val incoming = MutableSharedFlow<MeshMessage>()
        override val nodes = MutableStateFlow<Map<NodeId, RadioNode>>(emptyMap())
        override var channel = 0

        override fun connect(address: String) {
            asked += address
            state.value = RadioState.Connecting
        }

        override suspend fun disconnect() {
            disconnects++
            state.value = RadioState.Disconnected
        }

        override suspend fun sendText(text: String, to: NodeId?): Delivery = error("a trial sends nothing")

        override suspend fun sendControl(to: NodeId, payload: ByteArray): Delivery = error("a trial sends nothing")
    }

    @Test
    fun `a radio that answers is let go of again`() = runTest {
        val radio = Radio()
        val trial = async { RadioTrial { radio }.run("AA:BB") }
        runCurrent()
        assertEquals(listOf("AA:BB"), radio.asked)
        assertTrue(trial.isActive)

        val connected = RadioState.Connected(NodeId(7), emptyList())
        radio.state.value = connected
        assertEquals(connected, trial.await())
        assertEquals(1, radio.disconnects)
    }

    @Test
    fun `a radio that cannot be used is reported and let go of`() = runTest {
        val radio = Radio()
        val trial = async { RadioTrial { radio }.run("AA:BB") }
        runCurrent()
        // Losing the connection on the way is not the end. The radio tries again by itself.
        radio.state.value = RadioState.Reconnecting
        runCurrent()
        assertTrue(trial.isActive)

        radio.state.value = RadioState.Failed(RadioProblem.FIRMWARE_TOO_OLD)
        assertEquals(RadioState.Failed(RadioProblem.FIRMWARE_TOO_OLD), trial.await())
        assertEquals(1, radio.disconnects)
    }

    @Test
    fun `giving up lets go of the radio`() = runTest {
        val radio = Radio()
        val trial = launch { RadioTrial { radio }.run("AA:BB") }
        runCurrent()
        trial.cancelAndJoin()
        assertEquals(1, radio.disconnects)
    }
}
