package com.loravoice.radio

import com.loravoice.protocol.NodeId
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow

/** A Meshtastic radio, reduced to what LoRa-Voice needs (section 2 of the specification). */
public interface MeshRadio {
    public val state: StateFlow<RadioState>

    /**
     * Messages for this node that arrived on the chosen channel or were encrypted for it alone. A control packet that
     * lacks this encryption is left out if the radio knows the public key of its sender, because anybody on the channel
     * could have sent it in that name. Collect it before [connect]. There is no replay, and several
     * collectors each get every message.
     */
    public val incoming: Flow<MeshMessage>

    /**
     * The other nodes that the radio knows of. What they say about themselves is untrusted: anyone can choose any
     * name. Where they are is left out on purpose, since nothing here needs it.
     */
    public val nodes: StateFlow<Map<NodeId, RadioNode>>

    /** The channel to send and receive on. */
    public var channel: Int

    /**
     * Connects to the radio with this address and stays connected, also through interruptions, until [disconnect].
     * Returns at once; watch [state]. An earlier connection is closed first.
     */
    public fun connect(address: String)

    public suspend fun disconnect()

    /**
     * Hands a text of at most 200 UTF-8 bytes to the radio: for everyone on the channel, or for [to] alone. The
     * radio encrypts a text for one node with the public key of that node by itself, and refuses it later, which
     * [Delivery.await] reports, if it does not know the key. Messages go out in the order of these calls, and at
     * least two and a half seconds apart, since the firmware refuses faster ones. So this may take a while.
     *
     * @throws RadioException if the radio is not connected or refuses the message at once.
     */
    public suspend fun sendText(text: String, to: NodeId? = null): Delivery

    /**
     * Sends a control packet to one node. The radio encrypts it with the public key of that node by itself, and
     * refuses it later, which [Delivery.await] reports, if it does not know the key.
     *
     * @throws RadioException if the radio is not connected or refuses the message at once.
     */
    public suspend fun sendControl(to: NodeId, payload: ByteArray): Delivery
}

/** What became of a sent message. */
public interface Delivery {
    /** Waits for the first news of the message. */
    public suspend fun await(): Outcome

    /**
     * Waits until the node that the message was for has confirmed it itself. That can be later than [await], when
     * the first news was that another node passed the message on. It does not return if it never happens, and never
     * for a message to everyone, so whoever waits has to decide for how long.
     */
    public suspend fun awaitReceiver()

    public enum class Outcome {
        /** The node that the message was for confirmed it. */
        RECEIVED,

        /**
         * Another node confirmed or repeated the message. For a message to everyone that means one node heard it,
         * not that everyone did.
         */
        HEARD,

        /** No node reported hearing it. */
        UNCONFIRMED,

        /** The radio lacks the public key of the receiver, or the receiver that of this radio. Nobody got it. */
        NO_KEY,
    }
}

public class RadioException(message: String, cause: Throwable? = null) : Exception(message, cause)

public sealed interface RadioState {
    public data object Disconnected : RadioState

    /** Connecting for the first time, for as long as it takes. */
    public data object Connecting : RadioState

    /**
     * @property isLicensed the radio runs as a licensed amateur station. Its firmware encrypts nothing then, not
     *   even a message for one node.
     */
    public data class Connected(
        val localNode: NodeId,
        val channels: List<RadioChannel>,
        val isLicensed: Boolean = false,
    ) : RadioState

    /** The connection was lost and is being set up again. */
    public data object Reconnecting : RadioState

    /** Trying again will not help before the user does something. */
    public data class Failed(val problem: RadioProblem) : RadioState
}

public enum class RadioProblem {
    /** The radio's firmware is older than this app can talk to. */
    FIRMWARE_TOO_OLD,

    /** The radio cannot be reached or does not answer properly. */
    UNREACHABLE,
}

/** @property name as set on the radio, or null for a channel without a name of its own. */
public data class RadioChannel(val index: Int, val name: String?, val isPrimary: Boolean)

/**
 * Another node as the radio knows it.
 *
 * @property name the name the node gives itself, or null if it gives none. Anyone can choose any name.
 * @property lastHeard when the radio last heard the node, in seconds since 1970 by the clock of the radio, or null
 *   if it does not know.
 * @property hops how many radios passed the last packet of the node on, 0 if it came directly, or null if unknown.
 * @property hasKey the radio knows the public key of the node, which it needs to send to that node alone.
 * @property takesMessages false for a node that says nobody reads what it receives, a repeater for example.
 */
public data class RadioNode(
    val id: NodeId,
    val name: String?,
    val lastHeard: Long? = null,
    val hops: Int? = null,
    val hasKey: Boolean = false,
    val takesMessages: Boolean = true,
)

public sealed interface MeshMessage {
    public val from: NodeId

    /** The text of an ordinary Meshtastic message. It is untrusted. */
    public data class Text(
        override val from: NodeId,
        val text: String,
        /** Addressed to this node alone. */
        val isDirect: Boolean,
    ) : MeshMessage

    /** A payload on the port that LoRa-Voice shares with other applications. It may be anything. */
    public class Control(override val from: NodeId, public val to: NodeId, public val payload: ByteArray) :
        MeshMessage
}
