package com.loravoice.app.ui.main

import com.loravoice.app.node.ChatMessage
import com.loravoice.app.node.KnownVoice
import com.loravoice.protocol.NodeId

/** A line of the conversation as it is shown. */
sealed interface FeedItem {
    /** Tells the items of one conversation apart. */
    val key: String

    data class Message(val message: ChatMessage) : FeedItem {
        override val key: String get() = "m${message.id}"
    }

    /** The voice of [node] arrived at this point. */
    data class VoiceArrived(val node: NodeId) : FeedItem {
        override val key: String get() = "v${node.raw}"
    }
}

/**
 * The messages, oldest first, with a notice where the voice of a node arrived. The notice of a voice that is older
 * than every message that is left comes first.
 */
fun feedOf(messages: List<ChatMessage>, voices: Map<NodeId, KnownVoice>): List<FeedItem> {
    val arrivals = voices.entries.sortedWith(compareBy({ it.value.since }, { it.key.raw.toUInt() }))
    val feed = ArrayList<FeedItem>(messages.size + arrivals.size)
    var next = 0
    for (message in messages) {
        while (next < arrivals.size && arrivals[next].value.since < message.id) {
            feed += FeedItem.VoiceArrived(arrivals[next++].key)
        }
        feed += FeedItem.Message(message)
    }
    while (next < arrivals.size) feed += FeedItem.VoiceArrived(arrivals[next++].key)
    return feed
}

/** How many bytes a text takes on the air. The limit of a message is in bytes, and letters differ in size. */
fun bytesOf(text: String): Int = text.encodeToByteArray().size
