package com.loravoice.radio

import com.loravoice.protocol.NodeId
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import okio.ByteString.Companion.encodeUtf8
import okio.ByteString.Companion.toByteString
import org.junit.Test
import org.meshtastic.proto.Data
import org.meshtastic.proto.FromRadio
import org.meshtastic.proto.MeshPacket
import org.meshtastic.proto.NodeInfo
import org.meshtastic.proto.PortNum
import org.meshtastic.proto.Routing
import org.meshtastic.proto.ToRadio
import org.meshtastic.proto.User
import org.meshtastic.sdk.Frame
import org.meshtastic.sdk.RadioTransport
import org.meshtastic.sdk.TransportIdentity
import org.meshtastic.sdk.testing.FakeRadioTransport
import org.meshtastic.sdk.testing.toFrame
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource

/** Runs the real SDK against its fake transport, in real time since the SDK has threads of its own. */
class MeshtasticRadioTest {
    private val transport = FakeRadioTransport(
        identity = TransportIdentity("fake:radio"),
        autoHandshake = true,
        nodeNum = ME,
        autoQueueStatus = true,
    )
    private val sent = CopyOnWriteArrayList<Frame>()
    private val released = AtomicInteger()

    /** The fake has a list of sent frames too, but it cannot be read while the SDK sends. */
    private inner class Recorder : RadioTransport by transport {
        override suspend fun send(frame: Frame) {
            sent += frame
            transport.send(frame)
        }
    }

    private class Connection(val radio: MeshtasticRadio, val messages: Channel<MeshMessage>)

    private fun test(body: suspend Connection.() -> Unit) = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default)
        try {
            withTimeout(30_000) {
                val radio = MeshtasticRadio(scope) { RadioLink(Recorder()) { released.incrementAndGet() } }
                val messages = Channel<MeshMessage>(Channel.UNLIMITED)
                scope.launch(start = CoroutineStart.UNDISPATCHED) { radio.incoming.collect { messages.send(it) } }
                radio.connect("address")
                radio.state.first { it is RadioState.Connected }
                Connection(radio, messages).body()
            }
        } finally {
            scope.cancel()
        }
    }

    private fun receive(
        port: PortNum,
        payload: ByteArray,
        from: Int = ANN,
        to: Int = BROADCAST,
        channel: Int = 0,
        isEncryptedForMe: Boolean = false,
        emoji: Int = 0,
    ) = transport.injectPacket(
        MeshPacket.Builder().also {
            it.id = nextId++
            it.from = from
            it.to = to
            it.channel = channel
            it.pki_encrypted = isEncryptedForMe
            it.decoded = Data.Builder().also { data ->
                data.portnum = port
                data.payload = payload.toByteString()
                data.emoji = emoji
            }.build()
        }.build(),
    )

    private fun receiveText(text: String, from: Int = ANN, to: Int = BROADCAST, channel: Int = 0, emoji: Int = 0) =
        receive(PortNum.TEXT_MESSAGE_APP, text.encodeToByteArray(), from, to, channel, emoji = emoji)

    private fun learnNode(
        node: Int,
        name: String,
        hasKey: Boolean,
        change: NodeInfo.Builder.(User.Builder) -> Unit = {},
    ) = transport.injectFrame(
        FromRadio.Builder().also {
            it.node_info = NodeInfo.Builder().also { info ->
                info.num = node
                val user = User.Builder().also { user ->
                    user.id = NodeId(node).toString()
                    user.long_name = name
                    if (hasKey) user.public_key = ByteArray(32) { 7 }.toByteString()
                }
                info.change(user)
                info.user = user.build()
            }.build()
        }.build().toFrame(),
    )

    private suspend fun sentOn(port: PortNum): MeshPacket {
        while (true) {
            sent.mapNotNull { ToRadio.ADAPTER.decode(it.bytes.toByteArray().drop(FRAME_HEADER).toByteArray()).packet }
                .find { it.decoded?.portnum == port }
                ?.let { return it }
            delay(10)
        }
    }

    @Test
    fun `a connection tells the node number and ends on request`() = test {
        assertEquals(NodeId(ME), assertIs<RadioState.Connected>(radio.state.value).localNode)
        radio.disconnect()
        assertEquals(RadioState.Disconnected, radio.state.value)
        assertEquals(1, released.get())
        assertFailsWith<RadioException> { radio.sendText("too late") }
    }

    @Test
    fun `a new connection closes the one before`() = test {
        radio.connect("other address")
        while (released.get() == 0) delay(10)
        radio.state.first { it is RadioState.Connected }
        assertEquals(1, released.get())
    }

    @Test
    fun `text goes to everyone on the configured channel and wants a confirmation`() = test {
        radio.channel = 2
        radio.sendText("grüß dich")
        val packet = sentOn(PortNum.TEXT_MESSAGE_APP)
        assertEquals(BROADCAST, packet.to)
        assertEquals(2, packet.channel)
        assertTrue(packet.want_ack)
        assertEquals("grüß dich".encodeUtf8(), packet.decoded?.payload)
    }

    @Test
    fun `text for one node goes to that node alone`() = test {
        radio.channel = 2
        radio.sendText("psst", NodeId(ANN))
        val packet = sentOn(PortNum.TEXT_MESSAGE_APP)
        assertEquals(ANN, packet.to)
        assertEquals(2, packet.channel)
        assertTrue(packet.want_ack)
        assertEquals("psst".encodeUtf8(), packet.decoded?.payload)
    }

    @Test
    fun `texts keep the distance that the firmware demands, and control packets pass them`() = test {
        coroutineScope {
            val start = TimeSource.Monotonic.markNow()
            launch { radio.sendText("one") }
            sentOn(PortNum.TEXT_MESSAGE_APP)
            val second = launch { radio.sendText("two") }
            radio.sendControl(NodeId(ANN), byteArrayOf(1))
            assertTrue(second.isActive)
            second.join()
            assertTrue(start.elapsedNow() >= 2.seconds)
        }
    }

    @Test
    fun `a radio that never answered is not called lost`() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default)
        try {
            val radio = MeshtasticRadio(scope) {
                val unreachable = object : RadioTransport by transport {
                    override suspend fun connect(): Unit = throw IllegalStateException("out of range")
                }
                RadioLink(unreachable) {}
            }
            val states = CopyOnWriteArrayList<RadioState>()
            scope.launch(start = CoroutineStart.UNDISPATCHED) { radio.state.collect { states += it } }
            radio.connect("address")
            delay(5_000)
            assertFalse(RadioState.Reconnecting in states, states.toString())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun `control packets go to one node on the configured channel`() = test {
        radio.channel = 3
        radio.sendControl(NodeId(ANN), byteArrayOf(1, 2, 3))
        val packet = sentOn(PortNum.PRIVATE_APP)
        assertEquals(ANN, packet.to)
        assertEquals(3, packet.channel)
        assertTrue(packet.want_ack)
        assertContentEquals(byteArrayOf(1, 2, 3), packet.decoded?.payload?.toByteArray())
    }

    @Test
    fun `the outcome of a message is reported`() = test {
        coroutineScope {
            val heard = radio.sendText("one")
            val outcome = async { heard.await() }
            transport.injectRoutingAck(sentOn(PortNum.TEXT_MESSAGE_APP).id, fromNode = ANN)
            assertEquals(Delivery.Outcome.HEARD, outcome.await())

            val refused = radio.sendControl(NodeId(ANN), byteArrayOf(1))
            val refusal = async { refused.await() }
            transport.injectRoutingError(
                sentOn(PortNum.PRIVATE_APP).id,
                Routing.Error.PKI_SEND_FAIL_PUBLIC_KEY,
            )
            assertEquals(Delivery.Outcome.NO_KEY, refusal.await())
        }
    }

    @Test
    fun `a text for one node tells when that node has it`() = test {
        coroutineScope {
            val delivery = radio.sendText("psst", NodeId(ANN))
            val outcome = async { delivery.await() }
            transport.injectRoutingAck(sentOn(PortNum.TEXT_MESSAGE_APP).id, fromNode = ANN)
            assertEquals(Delivery.Outcome.RECEIVED, outcome.await())
            delivery.awaitReceiver()
        }
    }

    @Test
    fun `a text that another node passed on is heard, and received only when its receiver says so`() = test {
        coroutineScope {
            val delivery = radio.sendText("psst", NodeId(ANN))
            val id = sentOn(PortNum.TEXT_MESSAGE_APP).id
            val outcome = async { delivery.await() }
            val received = async { delivery.awaitReceiver() }
            // The radio heard somebody repeat the message, and says so in its own name.
            transport.injectRoutingAck(id, fromNode = ME)
            assertEquals(Delivery.Outcome.HEARD, outcome.await())
            assertTrue(received.isActive)
            // Somebody else's word does not count either.
            transport.injectRoutingAck(id, fromNode = BOB)
            delay(200)
            assertTrue(received.isActive)
            transport.injectRoutingAck(id, fromNode = ANN)
            received.await()
        }
    }

    @Test
    fun `a text for a node without a known key is refused, which is told apart from silence`() = test {
        coroutineScope {
            val delivery = radio.sendText("psst", NodeId(ANN))
            val outcome = async { delivery.await() }
            transport.injectRoutingError(sentOn(PortNum.TEXT_MESSAGE_APP).id, Routing.Error.PKI_SEND_FAIL_PUBLIC_KEY)
            assertEquals(Delivery.Outcome.NO_KEY, outcome.await())
        }
    }

    @Test
    fun `only messages on the configured channel arrive`() = test {
        radio.channel = 1
        receiveText("elsewhere", channel = 0)
        receiveText("here", channel = 1)
        assertEquals(MeshMessage.Text(NodeId(ANN), "here", isDirect = false), messages.receive())
    }

    @Test
    fun `messages encrypted for this node arrive whatever the channel`() = test {
        radio.channel = 1
        receive(PortNum.TEXT_MESSAGE_APP, "psst".encodeToByteArray(), to = ME, isEncryptedForMe = true)
        assertEquals(MeshMessage.Text(NodeId(ANN), "psst", isDirect = true), messages.receive())
        receive(PortNum.PRIVATE_APP, byteArrayOf(9), to = ME, isEncryptedForMe = true)
        val control = assertIs<MeshMessage.Control>(messages.receive())
        assertEquals(NodeId(ANN), control.from)
        assertEquals(NodeId(ME), control.to)
        assertContentEquals(byteArrayOf(9), control.payload)
    }

    @Test
    fun `a control packet without encryption counts only while the key of the sender is unknown`() = test {
        receive(PortNum.PRIVATE_APP, byteArrayOf(1), to = ME)
        assertContentEquals(byteArrayOf(1), assertIs<MeshMessage.Control>(messages.receive()).payload)

        learnNode(ANN, "Ann", hasKey = true)
        radio.nodes.first { it[NodeId(ANN)]?.name == "Ann" }
        receive(PortNum.PRIVATE_APP, byteArrayOf(2), to = ME)
        receive(PortNum.PRIVATE_APP, byteArrayOf(3), to = ME, isEncryptedForMe = true)
        assertContentEquals(byteArrayOf(3), assertIs<MeshMessage.Control>(messages.receive()).payload)
    }

    @Test
    fun `what nobody said to this node is left out`() = test {
        receiveText("for another node", to = BOB)
        receiveText("from nobody", from = 0)
        receiveText("from everybody", from = BROADCAST)
        receiveText("👍", emoji = 1)
        receiveText("")
        receive(PortNum.TEXT_MESSAGE_APP, byteArrayOf(0xFF.toByte()))
        receive(PortNum.POSITION_APP, byteArrayOf())
        receiveText("real")
        assertEquals("real", assertIs<MeshMessage.Text>(messages.receive()).text)
    }

    @Test
    fun `other nodes are known as the radio knows them`() = test {
        learnNode(BOB, "Bob", hasKey = false)
        assertEquals(RadioNode(NodeId(BOB), "Bob"), radio.nodes.first { NodeId(BOB) in it }[NodeId(BOB)])

        learnNode(ANN, "Ann", hasKey = true) {
            last_heard = 1_800_000_000
            hops_away = 2
        }
        val ann = RadioNode(NodeId(ANN), "Ann", lastHeard = 1_800_000_000, hops = 2, hasKey = true)
        assertEquals(ann, radio.nodes.first { NodeId(ANN) in it }[NodeId(ANN)])

        learnNode(CAROL, " ", hasKey = true) { user -> user.is_unmessagable = true }
        val carol = RadioNode(NodeId(CAROL), name = null, hasKey = true, takesMessages = false)
        assertEquals(carol, radio.nodes.first { NodeId(CAROL) in it }[NodeId(CAROL)])
    }

    @Test
    fun `this radio and nodes that it ignores are not among the others`() = test {
        learnNode(ME, "Me", hasKey = true)
        learnNode(BOB, "Bob", hasKey = true) { is_ignored = true }
        learnNode(ANN, "Ann", hasKey = true)
        assertEquals(setOf(NodeId(ANN)), radio.nodes.first { NodeId(ANN) in it }.keys)
    }

    @Test
    fun `a licensed radio says that it is one`() = test {
        assertFalse(assertIs<RadioState.Connected>(radio.state.value).isLicensed)
        learnNode(ME, "Me", hasKey = false) { user -> user.is_licensed = true }
        radio.state.first { (it as? RadioState.Connected)?.isLicensed == true }
    }

    @Test
    fun `a lost connection is set up again`() = test {
        transport.simulateError(IllegalStateException("out of range"))
        radio.state.first { it == RadioState.Reconnecting }
        assertFailsWith<RadioException> { radio.sendText("out of range") }
        radio.state.first { it is RadioState.Connected }
        receiveText("back")
        assertEquals("back", assertIs<MeshMessage.Text>(messages.receive()).text)
        radio.sendText("me too")
        sentOn(PortNum.TEXT_MESSAGE_APP)
    }

    private companion object {
        const val ME = 0x0A0A0A0A
        const val ANN = 0x11111111
        const val BOB = 0x22222222
        const val CAROL = 0x33333333
        const val BROADCAST = -1

        /** Two magic bytes and the length come before every message. */
        const val FRAME_HEADER = 4
        var nextId = 1_000
    }
}
