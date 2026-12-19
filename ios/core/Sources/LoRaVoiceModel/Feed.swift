import LoRaVoiceNode
import LoRaVoiceProtocol

/// A line of the conversation as it is shown.
public enum FeedItem: Equatable, Identifiable, Sendable {
    case message(ChatMessage)
    /// The voice of this node arrived at this point.
    case voiceArrived(NodeId)

    /// Tells the items of one conversation apart.
    public var id: String {
        switch self {
        case .message(let message): return "m\(message.id)"
        case .voiceArrived(let node): return "v\(node.raw)"
        }
    }
}

public enum Feed {
    /// The messages, oldest first, with a notice where the voice of a node arrived. The notice of a voice that is
    /// older than every message that is left comes first.
    public static func items(_ messages: [ChatMessage], voices: [NodeId: KnownVoice]) -> [FeedItem] {
        let arrivals = voices.sorted { ($0.value.since, $0.key.raw) < ($1.value.since, $1.key.raw) }
        var feed: [FeedItem] = []
        var next = 0
        for message in messages {
            while next < arrivals.count, arrivals[next].value.since < message.id {
                feed.append(.voiceArrived(arrivals[next].key))
                next += 1
            }
            feed.append(.message(message))
        }
        feed += arrivals[next...].map { .voiceArrived($0.key) }
        return feed
    }

    /// How much of a message a text of this many bytes fills, from 0 to 1. It starts again with every message
    /// that the text fills.
    public static func share(ofMessage bytes: Int) -> Double {
        let rest = bytes % TextMessages.maxTextBytes
        return bytes > 0 && rest == 0 ? 1 : Double(rest) / Double(TextMessages.maxTextBytes)
    }
}
