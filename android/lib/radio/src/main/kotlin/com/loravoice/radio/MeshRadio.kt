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

    /** The names other nodes give themselves. Anyone can choose any name. */
    public val nodeNames: StateFlow<Map<NodeId, String>>

    /** The channel to send and receive on. */
    public var channel: Int

    /**
     * Connects to the radio with this address and stays connected, also through interruptions, until [disconnect].
     * Returns at once; watch [state]. An earlier connection is closed first.
     */
    public fun connect(address: String)

    public suspend fun disconnect()

    /**
     * Hands a text of at most 200 UTF-8 bytes to the radio, for everyone on the channel. Messages go out in the order
     * of these calls, and at least two and a half seconds apart, since the firmware refuses faster ones. So this may
     * take a while.
     *
     * @throws RadioException if the radio is not connected or refuses the message.
     */
    public suspend fun sendText(text: String): Delivery

    /**
     * Sends a control packet to one node. The radio encrypts it with the public key of that node by itself, and
     * refuses it later, which [Delivery.await] reports, if it does not know the key.
     *
     * @throws RadioException if the radio is not connected or refuses the message at once.
     */
    public suspend fun sendControl(to: NodeId, payload: ByteArray): Delivery
}

/** What became of a sent message. */
public fun interface Delivery {
    /**
     * Waits for the outcome. True if another node confirmed or repeated the message. For a broadcast that means one
     * node heard it, not that everyone did.
     */
    public suspend fun await(): Boolean
}

public class RadioException(message: String, cause: Throwable? = null) : Exception(message, cause)

public sealed interface RadioState {
    public data object Disconnected : RadioState

    /** Connecting for the first time, for as long as it takes. */
    public data object Connecting : RadioState

    public data class Connected(val localNode: NodeId, val channels: List<RadioChannel>) : RadioState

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
