package com.loravoice.app.node

import com.loravoice.app.node.ChatMessage.DeliveryState
import com.loravoice.protocol.NodeId
import com.loravoice.protocol.ProfileRequest
import com.loravoice.protocol.ProfileStatus
import com.loravoice.protocol.ProfileTiming
import com.loravoice.protocol.Sharing
import com.loravoice.protocol.VoiceProfile
import com.loravoice.radio.MeshMessage
import com.loravoice.radio.RadioState
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.currentTime
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Test
import kotlin.random.Random
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** One node, or several over a fake mesh, in virtual time. */
@OptIn(ExperimentalCoroutinesApi::class)
class VoiceNodeTest {
    private val mesh = FakeMesh()
    private val neutral = testVoice(0)

    private inner class Person(
        scope: TestScope,
        val id: NodeId,
        voice: VoiceProfile? = null,
        sharing: Sharing = Sharing.Nobody,
        canSpeak: Boolean = true,
        canListen: Boolean = true,
        millisPerMessage: Long? = 1_000,
        handsFree: Boolean = true,
    ) {
        val radio = FakeRadio(id, mesh)
        val ear = FakeEar()
        val mouth = FakeMouth({ scope.currentTime }, millisPerMessage)
        val shared = MutableStateFlow(SharedVoice(voice, sharing))
        val node = VoiceNode(
            radio = radio,
            ear = ear.takeIf { canListen },
            mouth = mouth.takeIf { canSpeak },
            neutralVoice = neutral,
            sharedVoice = shared,
            clock = { scope.currentTime },
            random = Random(id.raw),
        )

        init {
            // Most tests are about what happens to speech, and none of them should need a finger on a button.
            node.setHandsFree(handsFree)
            scope.backgroundScope.launch { node.run() }
        }
    }

    private fun VoiceProfile.values() = embedding().toList()

    private suspend fun Person.hear(text: String, from: NodeId = BOB) =
        radio.incoming.emit(MeshMessage.Text(from, text, isDirect = false))

    @Test
    fun `two people talk in each other's voices`() = runTest {
        val annsVoice = testVoice(1)
        val bobsVoice = testVoice(2)
        val ann = Person(this, ANN, annsVoice, Sharing.Everyone)
        val bob = Person(this, BOB, bobsVoice, Sharing.Only(setOf(ANN)))
        runCurrent()
        ann.ear.say("hello bob")
        advanceTimeBy(20_000)
        bob.ear.say("hello ann")
        advanceTimeBy(20_000)

        // Both held the first message until the voice had arrived.
        assertEquals(listOf("hello bob"), bob.mouth.texts)
        assertEquals(annsVoice.values(), bob.mouth.spoken.single().voice)
        assertEquals(listOf("hello ann"), ann.mouth.texts)
        assertEquals(bobsVoice.values(), ann.mouth.spoken.single().voice)
        assertEquals(6, mesh.sent.size)
        assertEquals(DeliveryState.HEARD, ann.node.messages.value.first().delivery)
        assertEquals(listOf(null, BOB), ann.node.messages.value.map { it.from })
    }

    @Test
    fun `a lost profile means a neutral voice until a later request succeeds`() = runTest {
        val annsVoice = testVoice(1)
        val ann = Person(this, ANN, annsVoice, Sharing.Everyone)
        val bob = Person(this, BOB)
        runCurrent()
        mesh.isLost = { message, _ -> message.packet is VoiceProfile }
        ann.ear.say("one")
        advanceTimeBy(60_000)
        assertEquals(neutral.values(), bob.mouth.spoken.single().voice)

        // Within the retry delay nothing is asked.
        mesh.isLost = { _, _ -> false }
        ann.ear.say("two")
        advanceTimeBy(60_000)
        assertEquals(1, mesh.sent.count { it.packet is ProfileRequest })

        advanceTimeBy(300_000)
        ann.ear.say("three")
        advanceTimeBy(60_000)
        ann.ear.say("four")
        advanceTimeBy(60_000)
        assertEquals(listOf("one", "two", "three", "four"), bob.mouth.texts)
        assertEquals(annsVoice.values(), bob.mouth.spoken.last().voice)
    }

    @Test
    fun `over a lossy mesh everything that arrives is spoken once, in order, and nothing echoes`() = runTest {
        val dice = Random(7)
        mesh.isLost = { _, _ -> dice.nextInt(100) < 30 }
        val people = listOf(ANN, BOB).mapIndexed { index, id ->
            Person(this, id, testVoice(index + 1), Sharing.Everyone)
        }
        runCurrent()
        repeat(60) { round ->
            people[round % 2].ear.say("message $round")
            advanceTimeBy(45_000)
        }
        advanceTimeBy(60_000)
        for ((person, other) in listOf(people[0] to people[1], people[1] to people[0])) {
            val received = person.node.messages.value.filter { it.from == other.id }.map { it.text }
            assertEquals(received, person.mouth.texts)
            assertTrue(received.size in 15..29, "30 were sent, and ${received.size} arrived")
            // With this much loss the voice still gets through in three quarters of an hour.
            assertEquals(other.shared.value.profile?.values(), person.mouth.spoken.last().voice)
        }
        assertEquals(60, mesh.sent.count { it.text != null })
    }

    @Test
    fun `the first message waits ten seconds for a voice and not longer`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.hear("first")
        me.hear("second")
        advanceTimeBy(9_999)
        assertEquals(emptyList(), me.mouth.spoken)
        advanceTimeBy(5_000)
        assertEquals(listOf("first", "second"), me.mouth.texts)
        assertEquals(10_000, me.mouth.spoken.first().at)
        assertEquals(neutral.values(), me.mouth.spoken.first().voice)
    }

    @Test
    fun `a refusal ends the wait at once`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.hear("first")
        advanceTimeBy(4_000)
        me.radio.incoming.emit(MeshMessage.Control(BOB, ANN, ProfileStatus.UNAVAILABLE.toByteArray()))
        runCurrent()
        assertEquals(4_000, me.mouth.spoken.single().at)
    }

    @Test
    fun `one waiting for a voice does not hold up others`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.hear("bob 1")
        me.radio.incoming.emit(MeshMessage.Control(BOB, ANN, testVoice(2).toByteArray()))
        advanceTimeBy(5_000)
        me.hear("carol", from = CAROL)
        me.hear("bob 2")
        advanceTimeBy(2_000)
        assertEquals(listOf("bob 1", "bob 2"), me.mouth.texts)
        advanceTimeBy(10_000)
        assertEquals("carol", me.mouth.texts.last())
    }

    @Test
    fun `a reply that comes early cancels the request`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.hear("hi")
        advanceTimeBy(100)
        me.radio.incoming.emit(MeshMessage.Control(BOB, ANN, testVoice(2).toByteArray()))
        advanceTimeBy(20_000)
        assertEquals(emptyList(), mesh.sent)
        assertEquals(testVoice(2).values(), me.mouth.spoken.single().voice)
    }

    @Test
    fun `turning sharing off withdraws the voice at the next request`() = runTest {
        val me = Person(this, ANN, testVoice(1), Sharing.Everyone)
        runCurrent()
        val request = MeshMessage.Control(BOB, ANN, ProfileRequest(1, 0).toByteArray())
        me.radio.incoming.emit(request)
        advanceTimeBy(300_000)
        me.shared.value = SharedVoice(testVoice(1), Sharing.Nobody)
        runCurrent()
        assertEquals(1, mesh.sent.size)
        me.radio.incoming.emit(request)
        advanceTimeBy(10_000)
        assertEquals(testVoice(1).id, (mesh.sent[0].packet as VoiceProfile).id)
        assertEquals(ProfileStatus.UNAVAILABLE, mesh.sent[1].packet)
    }

    @Test
    fun `nothing is spoken while the user talks`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.hear("one")
        advanceTimeBy(9_500)
        me.ear.begin("well")
        runCurrent()
        assertEquals("well", me.node.sound.value.heard)
        advanceTimeBy(1_500)
        assertEquals(emptyList(), me.mouth.spoken)
        me.ear.say("well then")
        runCurrent()
        assertEquals(listOf("one"), me.mouth.texts)
        assertNull(me.node.sound.value.heard)
        assertEquals(BOB, me.node.sound.value.speakingFor)
    }

    @Test
    fun `speech that never ends does not block messages for ever`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.ear.begin("hm")
        me.hear("one")
        advanceTimeBy(15_000)
        assertEquals(listOf("one"), me.mouth.texts)
    }

    @Test
    fun `the microphone is off until the user asks for it`() = runTest {
        val me = Person(this, ANN, handsFree = false)
        runCurrent()
        assertEquals(0, me.ear.microphones)
        assertFalse(me.node.sound.value.isListening)

        me.node.setTalking(true)
        runCurrent()
        assertEquals(1, me.ear.microphones)
        assertTrue(me.node.sound.value.isListening)
        me.ear.begin("on my")
        runCurrent()
        assertEquals("on my", me.node.sound.value.heard)

        // Letting go sends what was begun, without waiting for a pause.
        me.node.setTalking(false)
        runCurrent()
        assertEquals(0, me.ear.microphones)
        assertFalse(me.node.sound.value.isListening)
        assertNull(me.node.sound.value.heard)
        assertEquals(listOf("on my"), me.node.messages.value.map { it.text })

        me.node.setHandsFree(true)
        runCurrent()
        assertEquals(1, me.ear.microphones)
        // The button changes nothing while the microphone stays on anyway.
        me.node.setTalking(true)
        me.node.setTalking(false)
        runCurrent()
        assertEquals(1, me.ear.microphones)
        me.node.setHandsFree(false)
        runCurrent()
        assertEquals(0, me.ear.microphones)
    }

    @Test
    fun `holding the button cuts the speaker off and keeps it quiet`() = runTest {
        val me = Person(this, ANN, handsFree = false, millisPerMessage = 5_000)
        runCurrent()
        me.hear("one")
        me.hear("two")
        advanceTimeBy(11_000)
        assertEquals(listOf("one"), me.mouth.texts)
        val one = me.node.messages.value.first()
        assertEquals(one.id, me.node.sound.value.speaking)

        me.node.setTalking(true)
        runCurrent()
        assertNull(me.node.sound.value.speaking)
        assertNull(me.node.sound.value.speakingFor)
        advanceTimeBy(60_000)
        assertEquals(listOf("one"), me.mouth.texts)

        // What was cut off is not repeated by itself, and what waited follows.
        me.node.setTalking(false)
        runCurrent()
        assertEquals(listOf("one", "two"), me.mouth.texts)
        assertFalse(me.node.messages.value.any { it.isUnspoken })
    }

    @Test
    fun `a message is spoken again on request, before the ones that wait`() = runTest {
        val me = Person(this, ANN, millisPerMessage = 1_000)
        runCurrent()
        me.hear("one")
        advanceTimeBy(15_000)
        assertEquals(listOf("one"), me.mouth.texts)
        val one = me.node.messages.value.single()
        assertEquals(ChatMessage.SpokenVoice.NEUTRAL, one.voice)

        me.hear("two")
        me.node.speakAgain(one.id)
        // Asking twice does not speak it twice.
        me.node.speakAgain(one.id)
        me.node.speakAgain(-1)
        advanceTimeBy(15_000)
        assertEquals(listOf("one", "one", "two"), me.mouth.texts)

        // The user's own messages are not spoken.
        me.node.send("mine")
        runCurrent()
        me.node.speakAgain(me.node.messages.value.last().id)
        advanceTimeBy(15_000)
        assertEquals(3, me.mouth.spoken.size)
    }

    @Test
    fun `a voice that arrives is shown, and no longer when it is gone`() = runTest {
        val bobsVoice = testVoice(2)
        val ann = Person(this, ANN)
        val bob = Person(this, BOB, bobsVoice, Sharing.Everyone)
        runCurrent()
        assertEquals(emptyMap(), ann.node.voices.value)
        bob.ear.say("hello ann")
        advanceTimeBy(30_000)

        val heard = ann.node.messages.value.single()
        assertEquals(KnownVoice(bobsVoice, since = heard.id), ann.node.voices.value[BOB])
        assertEquals(ChatMessage.SpokenVoice.THEIRS, heard.voice)
        // Nobody asked for the voice of Ann, and she shares none.
        assertEquals(emptyMap(), bob.node.voices.value)

        // A voice that is not confirmed for too long is forgotten, and the next message tells.
        mesh.isLost = { _, _ -> true }
        advanceTimeBy(ProfileTiming.PROFILE_MAX_AGE)
        ann.hear("anyone", from = BOB)
        advanceTimeBy(30_000)
        assertEquals(emptyMap(), ann.node.voices.value)
        assertEquals(ChatMessage.SpokenVoice.NEUTRAL, ann.node.messages.value.last().voice)
    }

    @Test
    fun `pausing stops the microphone and the speaker`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        assertTrue(me.node.sound.value.isListening)
        me.node.setPaused(true)
        runCurrent()
        assertEquals(0, me.ear.microphones)
        assertFalse(me.node.sound.value.isListening)
        me.hear("wait")
        advanceTimeBy(30_000)
        assertEquals(emptyList(), me.mouth.spoken)
        me.node.setPaused(false)
        runCurrent()
        assertEquals(1, me.ear.microphones)
        assertEquals(listOf("wait"), me.mouth.texts)
    }

    @Test
    fun `failures are shown and overcome`() = runTest {
        val me = Person(this, ANN)
        me.ear.failures = 1
        me.mouth.failures = 1
        runCurrent()
        assertEquals(SoundProblem.LISTENING_FAILED, me.node.sound.value.problem)
        advanceTimeBy(VoiceNode.RETRY_LISTENING + 1)
        assertTrue(me.node.sound.value.isListening)
        assertNull(me.node.sound.value.problem)

        me.hear("one")
        advanceTimeBy(11_000)
        assertEquals(SoundProblem.SPEAKING_FAILED, me.node.sound.value.problem)
        me.hear("two")
        advanceTimeBy(2_000)
        assertEquals(listOf("two"), me.mouth.texts)
        assertNull(me.node.sound.value.problem)
    }

    @Test
    fun `a missing model is not taken for a broken microphone`() = runTest {
        val me = Person(this, ANN)
        me.ear.isModelMissing = true
        runCurrent()
        assertEquals(SoundProblem.HEARING_MODEL_MISSING, me.node.sound.value.problem)
        me.ear.isModelMissing = false
        advanceTimeBy(VoiceNode.RETRY_LISTENING + 1)
        assertTrue(me.node.sound.value.isListening)
        assertNull(me.node.sound.value.problem)
    }

    @Test
    fun `a message to this node alone is marked`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.radio.incoming.emit(MeshMessage.Text(BOB, "psst", isDirect = true))
        me.hear("all of you")
        runCurrent()
        assertEquals(listOf(true, false), me.node.messages.value.map { it.isDirect })
    }

    @Test
    fun `messages wait while the phone may not speak, and the radio goes on`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.mouth.isBlocked = true
        me.hear("one")
        advanceTimeBy(60_000)
        me.hear("two")
        me.node.send("busy")
        runCurrent()
        assertTrue(me.node.sound.value.isBlocked)
        assertNull(me.node.sound.value.speakingFor)
        assertTrue(me.mouth.attempts in 10..12, "${me.mouth.attempts} attempts")
        assertEquals("busy", mesh.sent.last().text)

        me.mouth.isBlocked = false
        advanceTimeBy(VoiceNode.RETRY_SPEAKING + 2_500)
        assertEquals(listOf("one", "two"), me.mouth.texts)
        assertFalse(me.node.sound.value.isBlocked)
        assertTrue(me.node.messages.value.none { it.isUnspoken })
    }

    @Test
    fun `a message that a call interrupts is repeated`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.hear("one")
        advanceTimeBy(10_500)
        me.mouth.isBlocked = true
        advanceTimeBy(20_000)
        me.mouth.isBlocked = false
        advanceTimeBy(VoiceNode.RETRY_SPEAKING + 1_000)
        assertEquals(listOf("one", "one"), me.mouth.texts)
        advanceTimeBy(60_000)
        assertEquals(2, me.mouth.spoken.size)
    }

    @Test
    fun `messages that waited too long are marked and not spoken`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.mouth.isBlocked = true
        me.hear("old")
        advanceTimeBy(200_000)
        me.hear("new")
        advanceTimeBy(VoiceNode.MAX_DELAY - 200_000 + VoiceNode.RETRY_SPEAKING)
        assertEquals(listOf(true, false), me.node.messages.value.map { it.isUnspoken })
        me.mouth.isBlocked = false
        advanceTimeBy(VoiceNode.RETRY_SPEAKING + 2_000)
        assertEquals(listOf("new"), me.mouth.texts)

        me.mouth.isBlocked = true
        me.hear("last")
        advanceTimeBy(VoiceNode.MAX_DELAY + VoiceNode.RETRY_SPEAKING)
        assertTrue(me.node.messages.value.last().isUnspoken)
        assertFalse(me.node.sound.value.isBlocked)
    }

    @Test
    fun `the queue stays bounded while the phone may not speak`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.mouth.isBlocked = true
        repeat(40) {
            me.hear("message $it")
            advanceTimeBy(1_000)
        }
        me.mouth.isBlocked = false
        advanceTimeBy(60_000)
        assertEquals((20..39).map { "message $it" }, me.mouth.texts)
        assertEquals(20, me.node.messages.value.count { it.isUnspoken })
    }

    @Test
    fun `a message that cannot be prepared does not end the node`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.mouth.preparationFailures = 1
        me.hear("one")
        advanceTimeBy(11_000)
        assertEquals(SoundProblem.SPEAKING_FAILED, me.node.sound.value.problem)
        assertTrue(me.node.messages.value.single().isUnspoken)
        me.hear("two")
        advanceTimeBy(2_000)
        assertEquals(listOf("two"), me.mouth.texts)
    }

    @Test
    fun `a message without connection is not sent`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.radio.state.value = RadioState.Reconnecting
        me.node.send("anyone?")
        runCurrent()
        assertEquals(DeliveryState.NOT_SENT, me.node.messages.value.single().delivery)
        me.radio.state.value = RadioState.Connected(ANN, emptyList())
        me.node.send("alone?")
        runCurrent()
        assertEquals(DeliveryState.SENDING, me.node.messages.value.last().delivery)
        advanceTimeBy(2_000)
        assertEquals(DeliveryState.NOT_CONFIRMED, me.node.messages.value.last().delivery)
    }

    @Test
    fun `long speech becomes several messages in order`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        val text = (1..80).joinToString(" ") { "word$it" }
        me.node.send(text + "\uD800")
        advanceTimeBy(10_000)
        val parts = mesh.sent.mapNotNull { it.text }
        assertTrue(parts.size > 1 && parts.all { it.encodeToByteArray().size <= 200 })
        assertTrue(parts.joinToString(" ").startsWith(text))
    }

    @Test
    fun `a node that cannot speak asks for no voices but shares its own`() = runTest {
        val me = Person(this, ANN, testVoice(1), Sharing.Everyone, canSpeak = false)
        runCurrent()
        me.hear("hi")
        advanceTimeBy(60_000)
        assertEquals(emptyList(), mesh.sent)
        assertEquals("hi", me.node.messages.value.single().text)
        me.radio.incoming.emit(MeshMessage.Control(BOB, ANN, ProfileRequest(1, 0).toByteArray()))
        advanceTimeBy(2_000)
        assertTrue(mesh.sent.single().packet is VoiceProfile)
    }

    @Test
    fun `without a microphone everything else works`() = runTest {
        val me = Person(this, ANN, canListen = false)
        runCurrent()
        assertFalse(me.node.canListen)
        me.node.send("typed")
        me.hear("heard")
        advanceTimeBy(12_000)
        assertEquals("typed", mesh.sent.first().text)
        assertEquals(listOf("heard"), me.mouth.texts)
    }

    @Test
    fun `a backlog keeps the newest messages`() = runTest {
        val me = Person(this, ANN, millisPerMessage = null)
        runCurrent()
        repeat(40) { me.hear("message $it") }
        advanceTimeBy(10_001)
        me.mouth.release.complete(Unit)
        advanceTimeBy(1_000)
        assertEquals(VoiceNode.MAX_UNSPOKEN, me.mouth.spoken.size)
        assertEquals("message 39", me.mouth.texts.last())
    }

    @Test
    fun `control characters are not shown, and own or impossible messages are ignored`() = runTest {
        val me = Person(this, ANN)
        runCurrent()
        me.hear("a\u0007b‮c")
        me.hear("me", from = ANN)
        me.hear("nobody", from = NodeId(0))
        me.hear("everybody", from = NodeId.BROADCAST)
        me.hear("\u0000")
        runCurrent()
        val shown = me.node.messages.value.single().text
        assertFalse(shown.any { it == '\u0007' || it == '‮' })
    }

    @Test
    fun `messages that waited in the radio are not lost`() = runTest {
        val me = Person(this, ANN)
        me.radio.state.value = RadioState.Connecting
        runCurrent()
        me.hear("too early to know who I am")
        runCurrent()
        me.radio.state.value = RadioState.Connected(ANN, emptyList())
        me.hear("in time")
        runCurrent()
        assertEquals(listOf("in time"), me.node.messages.value.map { it.text })
    }

    private companion object {
        val ANN = NodeId(0x0A0A0A0A)
        val BOB = NodeId(0x11111111)
        val CAROL = NodeId(0x22222222)
    }
}
