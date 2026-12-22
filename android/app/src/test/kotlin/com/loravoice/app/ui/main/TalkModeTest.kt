package com.loravoice.app.ui.main

import com.loravoice.app.node.HostState
import com.loravoice.app.node.SoundState
import com.loravoice.app.node.TalkState
import com.loravoice.protocol.NodeId
import com.loravoice.radio.RadioProblem
import com.loravoice.radio.RadioState
import org.junit.Test
import kotlin.test.assertEquals

class TalkModeTest {
    private val connected = RadioState.Connected(NodeId(1), emptyList())

    private fun node(
        radio: RadioState = connected,
        sound: SoundState = SoundState(),
        talk: TalkState = TalkState(),
        canListen: Boolean = true,
    ) = MainState(node = NodeView(radio, sound, talk, canSpeak = true, canListen = canListen))

    @Test
    fun `without a node the button starts one`() {
        assertEquals(TalkMode.STOPPED, talkModeOf(MainState()))
        val failed = HostState.Failed(HostState.Failed.Reason.MODELS_MISSING)
        assertEquals(TalkMode.STOPPED, talkModeOf(MainState(host = failed)))
        assertEquals(TalkMode.WAITING, talkModeOf(MainState(host = HostState.Starting)))
    }

    @Test
    fun `nothing can be said until the radio is connected`() {
        val states = listOf(
            RadioState.Disconnected,
            RadioState.Connecting,
            RadioState.Reconnecting,
            RadioState.Failed(RadioProblem.UNREACHABLE),
        )
        for (radio in states) {
            // Not even with the microphone locked on: what is said then would go nowhere.
            assertEquals(TalkMode.WAITING, talkModeOf(node(radio, talk = TalkState(isHandsFree = true))), "$radio")
        }
    }

    @Test
    fun `the button says what the microphone does`() {
        assertEquals(TalkMode.IDLE, talkModeOf(node()))
        assertEquals(TalkMode.HELD, talkModeOf(node(talk = TalkState(isHeld = true))))
        assertEquals(TalkMode.HANDS_FREE, talkModeOf(node(talk = TalkState(isHandsFree = true))))
        // Holding the button of a microphone that is locked on changes nothing that the user has to know.
        assertEquals(TalkMode.HELD, talkModeOf(node(talk = TalkState(isHeld = true, isHandsFree = true))))
    }

    @Test
    fun `while a message is spoken the button offers to answer`() {
        val speaking = SoundState(speakingFor = NodeId(2), speaking = 4)
        assertEquals(TalkMode.ANSWER, talkModeOf(node(sound = speaking)))
        // Speech is cut off as soon as the button is held, and the screen may be a moment ahead of the speaker.
        assertEquals(TalkMode.HELD, talkModeOf(node(sound = speaking, talk = TalkState(isHeld = true))))
    }

    @Test
    fun `without the microphone the button asks for it`() {
        assertEquals(TalkMode.NO_MICROPHONE, talkModeOf(node(canListen = false)))
        assertEquals(TalkMode.WAITING, talkModeOf(node(RadioState.Reconnecting, canListen = false)))
    }
}
