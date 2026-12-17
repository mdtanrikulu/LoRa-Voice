package com.loravoice.protocol

/** A Meshtastic node number. It is an unsigned 32-bit value held in an [Int]. */
@JvmInline
public value class NodeId(public val raw: Int) {
    /** Whether a node can have this number. 0 and the broadcast address cannot be senders. */
    public val isNode: Boolean get() = raw != 0 && this != BROADCAST

    /** The form Meshtastic shows to users, for example `!1a2b3c4d`. */
    override fun toString(): String = "!" + raw.toUInt().toString(16).padStart(8, '0')

    public companion object {
        public val BROADCAST: NodeId = NodeId(-1)

        /** Reads the form written by [toString]. The exclamation mark is optional. */
        public fun parse(text: String): NodeId? {
            val digits = text.trim().removePrefix("!")
            // The length alone would let a plus sign through.
            if (digits.length != 8 || !digits.all { it in '0'..'9' || it.lowercaseChar() in 'a'..'f' }) return null
            return NodeId(digits.toUInt(16).toInt())
        }
    }
}
