package com.loravoice.app.ui.main

import com.loravoice.app.node.SoundState
import com.loravoice.app.node.TalkState
import com.loravoice.protocol.NodeId
import com.loravoice.radio.RadioNode
import com.loravoice.radio.RadioState
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class PeopleTest {
    private val ann = NodeId(0x11111111)
    private val bob = NodeId(0x22222222)
    private val carol = NodeId(0x33333333)
    private val relay = NodeId(0x44444444)

    private fun state(isLicensed: Boolean = false, target: NodeId? = null, vararg people: RadioNode) = MainState(
        node = NodeView(
            radio = RadioState.Connected(NodeId(1), emptyList(), isLicensed),
            sound = SoundState(),
            talk = TalkState(),
            canSpeak = true,
            canListen = true,
        ),
        people = people.associateBy { it.id },
        target = target,
    )

    @Test
    fun `the radio heard last comes first, and one that reads no messages not at all`() {
        val people = peopleOf(
            state(
                people = arrayOf(
                    RadioNode(ann, "Ann", lastHeard = 100),
                    RadioNode(bob, "Bob", lastHeard = 300),
                    RadioNode(carol, null),
                    RadioNode(relay, "Relay", lastHeard = 400, takesMessages = false),
                ),
            ),
        )
        assertEquals(listOf(bob, ann, carol), people.map { it.id })
    }

    @Test
    fun `whom the user talks to is in the list whatever the radio says`() {
        val forgotten = peopleOf(state(target = bob, people = arrayOf(RadioNode(ann, "Ann", lastHeard = 100))))
        assertEquals(listOf(ann, bob), forgotten.map { it.id })
        assertNull(forgotten.last().name)

        val silent = RadioNode(relay, "Relay", takesMessages = false)
        assertEquals(listOf(relay), peopleOf(state(target = relay, people = arrayOf(silent))).map { it.id })
    }

    @Test
    fun `words for one node are private only if the radio has the key of that node`() {
        val known = RadioNode(ann, "Ann", hasKey = true)
        val unknown = RadioNode(bob, "Bob")
        assertEquals(Privacy.ENCRYPTED, state(people = arrayOf(known, unknown)).privacyOf(ann))
        assertEquals(Privacy.NO_KEY, state(people = arrayOf(known, unknown)).privacyOf(bob))
        assertEquals(Privacy.NO_KEY, state(people = arrayOf(known)).privacyOf(carol))
    }

    @Test
    fun `a licensed radio encrypts nothing, with or without keys`() {
        val licensed = state(isLicensed = true, people = arrayOf(RadioNode(ann, "Ann", hasKey = true)))
        assertEquals(Privacy.OPEN, licensed.privacyOf(ann))
        assertEquals(Privacy.OPEN, licensed.privacyOf(bob))
    }

    @Test
    fun `how long ago a radio was heard is told only when the clocks agree`() {
        val now = 1_800_000_000_000L

        fun heard(seconds: Long?) = RadioNode(ann, "Ann", lastHeard = seconds).heardAgo(now)
        assertEquals(60_000, heard(1_800_000_000 - 60))
        // The clock of the radio is a little ahead.
        assertEquals(0, heard(1_800_000_000 + 30))
        assertNull(heard(null))
        // A radio that was never told the time counts from when it was switched on.
        assertNull(heard(4_000))
        assertNull(heard(1_800_000_000 + 3_600))
    }
}
