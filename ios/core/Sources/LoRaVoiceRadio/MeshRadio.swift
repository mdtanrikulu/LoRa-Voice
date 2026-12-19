import LoRaVoiceProtocol

/// How far the connection to a Meshtastic radio is.
public enum RadioState: Equatable, Sendable {
    case disconnected

    /// Connecting for the first time, for as long as it takes.
    case connecting

    /// - Parameter isLicensed: the radio runs as a licensed amateur station. Its firmware encrypts nothing then, not
    ///   even a message for one node.
    case connected(localNode: NodeId, channels: [RadioChannel], isLicensed: Bool = false)

    /// The connection was lost and is being set up again.
    case reconnecting

    /// Trying again will not help before the user does something.
    case failed(RadioProblem)

    /// The number of the radio's own node, as long as it is connected.
    public var localNode: NodeId? {
        if case .connected(let node, _, _) = self {
            return node
        }
        return nil
    }
}

public enum RadioProblem: Equatable, Sendable {
    /// The radio's firmware is older than this app can talk to.
    case firmwareTooOld

    /// The radio cannot be reached or does not answer properly.
    case unreachable
}

public struct RadioChannel: Equatable, Sendable {
    public let index: Int
    /// As set on the radio, or nil for a channel without a name of its own.
    public let name: String?
    public let isPrimary: Bool

    public init(index: Int, name: String?, isPrimary: Bool) {
        self.index = index
        self.name = name
        self.isPrimary = isPrimary
    }
}

/// Another node as the radio knows it. What it says about itself is untrusted: anyone can choose any name. Where
/// it is, is left out on purpose, since nothing here needs it.
public struct RadioNode: Equatable, Sendable {
    public let id: NodeId
    /// The name the node gives itself, or nil if it gives none.
    public let name: String?
    /// When the radio last heard the node, in seconds since 1970 by the clock of the radio, or nil if it does not
    /// know.
    public let lastHeard: Int64?
    /// How many radios passed the last packet of the node on, 0 if it came directly, or nil if unknown.
    public let hops: Int?
    /// The radio knows the public key of the node, which it needs to send to that node alone.
    public let hasKey: Bool
    /// False for a node that says nobody reads what it receives, a repeater for example.
    public let takesMessages: Bool

    public init(
        id: NodeId,
        name: String?,
        lastHeard: Int64? = nil,
        hops: Int? = nil,
        hasKey: Bool = false,
        takesMessages: Bool = true
    ) {
        self.id = id
        self.name = name
        self.lastHeard = lastHeard
        self.hops = hops
        self.hasKey = hasKey
        self.takesMessages = takesMessages
    }
}

/// What a radio received for this node: on the chosen channel, or encrypted for it alone (section 2 of the
/// specification).
public enum MeshMessage: Equatable, Sendable {
    /// The text of an ordinary Meshtastic message. It is untrusted.
    ///
    /// - Parameter isDirect: addressed to this node alone.
    case text(from: NodeId, text: String, isDirect: Bool)

    /// A payload on the port that LoRa-Voice shares with other applications. It may be anything.
    case control(from: NodeId, to: NodeId, payload: [UInt8])

    public var from: NodeId {
        switch self {
        case .text(let from, _, _), .control(let from, _, _):
            return from
        }
    }
}

/// A message may hold what somebody said, or their voice. Neither ends up in logs by accident: none of the ways to
/// print a message shows more than who sent it and how long it is.
extension MeshMessage: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public var description: String {
        switch self {
        case .text(let from, let text, let isDirect):
            return "text of \(text.utf8.count) bytes from \(from)\(isDirect ? ", to this node alone" : "")"
        case .control(let from, let to, let payload):
            return "control packet of \(payload.count) bytes from \(from) to \(to)"
        }
    }

    public var debugDescription: String {
        description
    }

    public var customMirror: Mirror {
        Mirror(self, children: [])
    }
}

/// What became of a message that the radio took.
public enum DeliveryOutcome: Equatable, Sendable {
    /// The node that the message was for confirmed it.
    case received

    /// Another node confirmed or repeated the message. For a message to everyone that means one node heard it, not
    /// that everyone did.
    case heard

    /// No node reported hearing it.
    case unconfirmed

    /// The radio lacks the public key of the receiver, or the receiver that of this radio. Nobody got it.
    case noKey
}
