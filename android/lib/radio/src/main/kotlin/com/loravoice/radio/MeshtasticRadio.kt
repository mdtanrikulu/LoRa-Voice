package com.loravoice.radio

import com.loravoice.protocol.NodeId
import com.loravoice.protocol.TextMessages
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import org.meshtastic.proto.Channel
import org.meshtastic.proto.MeshPacket
import org.meshtastic.proto.NodeInfo
import org.meshtastic.proto.PortNum
import org.meshtastic.proto.Routing
import org.meshtastic.sdk.AutoReconnectConfig
import org.meshtastic.sdk.ChannelIndex
import org.meshtastic.sdk.ConnectionState
import org.meshtastic.sdk.InMemoryStorageProvider
import org.meshtastic.sdk.MeshEvent
import org.meshtastic.sdk.MeshtasticException
import org.meshtastic.sdk.MessageHandle
import org.meshtastic.sdk.RadioClient
import org.meshtastic.sdk.RadioTransport
import org.meshtastic.sdk.SendBuilder
import org.meshtastic.sdk.SendFailure
import org.meshtastic.sdk.SendOutcome
import org.meshtastic.sdk.nodeMap
import org.meshtastic.sdk.send
import org.meshtastic.sdk.transport.ble.BleResilience
import org.meshtastic.sdk.transport.ble.BleTransport
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeMark
import kotlin.time.TimeSource

/** A connection that has not been opened yet. [release] frees it for good. */
internal class RadioLink(val transport: RadioTransport, val release: () -> Unit)

/** [MeshRadio] on the Meshtastic SDK. */
public class MeshtasticRadio internal constructor(
    private val scope: CoroutineScope,
    private val open: (address: String) -> RadioLink,
) : MeshRadio {
    private val mutableState = MutableStateFlow<RadioState>(RadioState.Disconnected)
    override val state: StateFlow<RadioState> = mutableState.asStateFlow()

    private val mutableIncoming = MutableSharedFlow<MeshMessage>(extraBufferCapacity = INCOMING_BUFFER)
    override val incoming: SharedFlow<MeshMessage> = mutableIncoming.asSharedFlow()

    private val mutableNodes = MutableStateFlow<Map<NodeId, RadioNode>>(emptyMap())
    override val nodes: StateFlow<Map<NodeId, RadioNode>> = mutableNodes.asStateFlow()

    /** A node said itself that it has a message of this radio. */
    private data class Confirmation(val message: Int, val by: NodeId)

    /** The latest of them. The SDK reports them apart from the outcome of a message. */
    private val confirmations = MutableStateFlow<List<Confirmation>>(emptyList())

    @Volatile
    override var channel: Int = 0
        set(value) {
            require(value in 0..ChannelIndex.MAX_CHANNEL_INDEX) { "no such channel: $value" }
            field = value
        }

    @Volatile
    private var nodesWithKey: Set<NodeId> = emptySet()

    @Volatile
    private var client: RadioClient? = null

    /** Whether the radio at the current address has answered before. */
    @Volatile
    private var wasConnected = false
    private var session: Job? = null

    /** Held by whoever sends a text. Others wait in the order in which they came. */
    private val textTurn = Mutex()
    private var nextText: TimeMark? = null

    override fun connect(address: String) {
        synchronized(this) {
            val previous = session
            session = scope.launch {
                previous?.cancelAndJoin()
                run(address)
            }
        }
    }

    override suspend fun disconnect() {
        val ending = synchronized(this) { session.also { session = null } }
        ending?.cancelAndJoin()
    }

    override suspend fun sendText(text: String, to: NodeId?): Delivery = textTurn.withLock {
        nextText?.let { delay(-it.elapsedNow()) }
        try {
            send(to) {
                text(text)
                to?.let { to(it.sdk()) }
                channel(ChannelIndex(this@MeshtasticRadio.channel))
            }
        } finally {
            nextText = TimeSource.Monotonic.markNow() + TEXT_INTERVAL
        }
    }

    override suspend fun sendControl(to: NodeId, payload: ByteArray): Delivery = send(to) {
        data(PortNum.PRIVATE_APP, payload)
        to(to.sdk())
        channel(ChannelIndex(this@MeshtasticRadio.channel))
    }

    private suspend fun send(receiver: NodeId?, message: SendBuilder.() -> Unit): Delivery {
        val connected = client?.takeIf { state.value is RadioState.Connected }
            ?: throw RadioException("the radio is not connected")
        val handle = guarded {
            connected.send {
                message()
                wantAck()
            }
        }
        return Sent(handle, receiver)
    }

    private inner class Sent(private val handle: MessageHandle, private val receiver: NodeId?) : Delivery {
        override suspend fun await(): Delivery.Outcome = when (val outcome = handle.await()) {
            is SendOutcome.Failure -> {
                val error = (outcome.reason as? SendFailure.Other)?.routingError
                if (error in KEY_ERRORS) Delivery.Outcome.NO_KEY else Delivery.Outcome.UNCONFIRMED
            }

            // The SDK calls a message a success when anybody confirmed it. Who it was comes on another path, at
            // about the same time.
            else -> {
                val isReceived = receiver != null && withTimeoutOrNull(CONFIRMATION_GRACE) { awaitReceiver() } != null
                if (isReceived) Delivery.Outcome.RECEIVED else Delivery.Outcome.HEARD
            }
        }

        override suspend fun awaitReceiver() {
            if (receiver == null) awaitCancellation()
            val wanted = Confirmation(handle.id.raw, receiver)
            confirmations.first { wanted in it }
        }
    }

    private suspend fun run(address: String) {
        mutableState.value = RadioState.Connecting
        wasConnected = false
        val link = open(address)
        val client = RadioClient.Builder()
            .transport(link.transport)
            // Nothing of the mesh is written to disk. The radio sends its list of nodes on every connection.
            .storage(InMemoryStorageProvider())
            .autoReconnect(RECONNECT)
            .build()
        try {
            coroutineScope {
                // Collectors have to be in place before the connection, since the SDK does not replay packets.
                val watchers = launch(start = CoroutineStart.UNDISPATCHED) { watch(client) }
                try {
                    // Set first, because whoever sees the state change may send at once.
                    this@MeshtasticRadio.client = client
                    client.connect()
                    // From here on the SDK reconnects by itself, and the state says how it is going.
                } catch (_: MeshtasticException) {
                    // The connection state has the reason already.
                }
                watchers.join()
            }
        } finally {
            this.client = null
            withContext(NonCancellable) {
                client.disconnect()
                link.release()
            }
            mutableNodes.value = emptyMap()
            confirmations.value = emptyList()
            nodesWithKey = emptySet()
            mutableState.value = RadioState.Disconnected
        }
    }

    private suspend fun watch(client: RadioClient) = coroutineScope {
        launch(start = CoroutineStart.UNDISPATCHED) {
            client.packets.collect { packet -> receive(packet, client)?.let { mutableIncoming.emit(it) } }
        }
        launch(start = CoroutineStart.UNDISPATCHED) {
            combine(client.nodeMap(), client.ownNode) { nodes, own -> nodes to own?.num }.collect { (nodes, own) ->
                nodesWithKey = nodes.filterValues { it.hasKey() }.keys.mapTo(mutableSetOf()) { NodeId(it.raw) }
                mutableNodes.value = nodes.values.filter { it.num != own }.mapNotNull(::nodeOf).associateBy { it.id }
            }
        }
        launch(start = CoroutineStart.UNDISPATCHED) {
            client.events.collect { event ->
                // The radio makes up a confirmation of its own when it hears another node pass a message on.
                if (event is MeshEvent.RoutingReport && event.error == Routing.Error.NONE && !event.fromLocalRadio) {
                    val confirmation = Confirmation(event.requestId.raw, NodeId(event.from.raw))
                    confirmations.update { (it + confirmation).takeLast(MAX_CONFIRMATIONS) }
                }
            }
        }
        launch(start = CoroutineStart.UNDISPATCHED) {
            combine(client.connection, client.ownNode, client.channels) { connection, node, channels ->
                stateOf(connection, node, channels.orEmpty())
            }.collect { state -> state?.let { mutableState.value = it } }
        }
    }

    private fun NodeInfo.hasKey() = user?.public_key?.size == PUBLIC_KEY_SIZE

    private fun nodeOf(node: NodeInfo): RadioNode? {
        val id = NodeId(node.num)
        // The radio drops what a node sends that its user told it to ignore, so there is nobody to show.
        if (!id.isNode || node.is_ignored) return null
        return RadioNode(
            id = id,
            name = node.user?.long_name?.takeIf { it.isNotBlank() },
            lastHeard = node.last_heard.toUInt().toLong().takeIf { it > 0 },
            hops = node.hops_away?.takeIf { it >= 0 },
            hasKey = node.hasKey(),
            takesMessages = node.user?.is_unmessagable != true,
        )
    }

    private fun stateOf(connection: ConnectionState, node: NodeInfo?, channels: List<Channel>): RadioState? =
        when (connection) {
            ConnectionState.Connected -> {
                wasConnected = true
                node?.let {
                    RadioState.Connected(
                        localNode = NodeId(it.num),
                        channels = channels.mapNotNull(::describe),
                        isLicensed = it.user?.is_licensed == true,
                    )
                }
            }

            is ConnectionState.Failed -> {
                RadioState.Failed(
                    if (connection.cause is MeshtasticException.FirmwareTooOld) {
                        RadioProblem.FIRMWARE_TOO_OLD
                    } else {
                        RadioProblem.UNREACHABLE
                    },
                )
            }

            is ConnectionState.Reconnecting, is ConnectionState.DeviceSleeping -> {
                if (wasConnected) RadioState.Reconnecting else RadioState.Connecting
            }

            // Setting up, for the first time or again: whatever was shown before still holds.
            else -> {
                null
            }
        }

    private fun describe(channel: Channel): RadioChannel? {
        if (channel.role == Channel.Role.DISABLED) return null
        val name = channel.settings?.name?.takeIf { it.isNotBlank() }
        return RadioChannel(channel.index, name, channel.role == Channel.Role.PRIMARY)
    }

    private fun receive(packet: MeshPacket, client: RadioClient): MeshMessage? {
        val data = packet.decoded ?: return null
        val from = NodeId(packet.from)
        val to = NodeId(packet.to)
        if (!from.isNode) return null
        val isDirect = to != NodeId.BROADCAST
        if (isDirect && to.raw != client.ownNode.value?.num) return null
        // Firmware marks messages encrypted for this node alone as channel 0, whichever channel is in use.
        if (!packet.pki_encrypted && packet.channel != channel) return null
        return when (data.portnum) {
            // A reaction is an emoji stuck to an earlier message, not something somebody said.
            PortNum.TEXT_MESSAGE_APP -> if (data.emoji != 0) {
                null
            } else {
                TextMessages.decode(data.payload.toByteArray())?.let { MeshMessage.Text(from, it, isDirect) }
            }

            PortNum.PRIVATE_APP -> if (!packet.pki_encrypted && from in nodesWithKey) {
                null
            } else {
                MeshMessage.Control(from, to, data.payload.toByteArray())
            }

            else -> null
        }
    }

    private inline fun <T> guarded(action: () -> T): T = try {
        action()
    } catch (e: CancellationException) {
        throw e
    } catch (e: MeshtasticException) {
        throw RadioException("the radio did not take the message", e)
    }

    private fun NodeId.sdk() = org.meshtastic.sdk.NodeId(raw)

    public companion object {
        private const val INCOMING_BUFFER = 64
        private const val PUBLIC_KEY_SIZE = 32
        private const val MAX_CONFIRMATIONS = 256

        /** How long the news of who confirmed a message may lag behind the news that somebody did. */
        private val CONFIRMATION_GRACE = 1.seconds

        /** What a radio answers when it lacks the key of the receiver, or the receiver that of the radio. */
        private val KEY_ERRORS = setOf(
            Routing.Error.PKI_SEND_FAIL_PUBLIC_KEY,
            Routing.Error.PKI_UNKNOWN_PUBKEY,
            Routing.Error.PKI_FAILED,
        )

        /** Firmware refuses a text within two seconds of the last one. */
        private val TEXT_INTERVAL = 2.5.seconds

        // As the SDK's integration guide advises for Bluetooth: the radio needs about three seconds to notice that a
        // phone is gone.
        private val RECONNECT = AutoReconnectConfig(
            initialBackoff = 3.seconds,
            maxBackoff = 30.seconds,
            stableAfter = 5.seconds,
            jitter = 0.0,
        )

        /** A radio on Bluetooth Low Energy. The connection lives in [scope]. Addresses come from [BleRadioScanner]. */
        public fun overBluetooth(scope: CoroutineScope): MeshtasticRadio = MeshtasticRadio(scope) { address ->
            val transport = BleTransport(
                address,
                BleResilience(autoConnectFallback = true, refreshGattCacheAfterFailures = 6),
            )
            RadioLink(transport, transport::shutdown)
        }
    }
}
