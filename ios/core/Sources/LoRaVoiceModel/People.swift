import LoRaVoiceProtocol
import LoRaVoiceRadio

/// Who can read what the user says to one node.
public enum Privacy: Equatable, Sendable {
    /// Only that node: the radio encrypts it with the key of that node.
    case encrypted
    /// Everyone on the channel: a licensed amateur station does not encrypt. The message is still for one node.
    case open
    /// Nobody, because nothing goes out: the radio does not know the key of that node.
    case noKey
}

public enum People {
    static let clockSlack: Int64 = 5 * 60_000
    static let maxAge: Int64 = 30 * 24 * 3_600_000

    /// The nodes that the user can talk to alone: those that read messages, the ones heard last first. The node
    /// that the user talks to is among them even if the radio has forgotten it, since it must be possible to see
    /// and to leave it.
    public static func list(_ nodes: [NodeId: RadioNode], target: NodeId?) -> [RadioNode] {
        var people = nodes.values.filter { $0.takesMessages || $0.id == target }
        if let target, nodes[target] == nil {
            people.append(RadioNode(id: target, name: nil))
        }
        return people.sorted {
            ($0.lastHeard ?? 0, $1.id.raw) > ($1.lastHeard ?? 0, $0.id.raw)
        }
    }

    /// What becomes of words for one node alone, as far as the radio can tell before it tries.
    public static func privacy(of node: NodeId, nodes: [NodeId: RadioNode], isLicensed: Bool) -> Privacy {
        if isLicensed {
            return .open
        }
        return nodes[node]?.hasKey == true ? .encrypted : .noKey
    }

    /// How long ago the radio heard a node, in milliseconds, or nil if it does not know or its clock disagrees
    /// with the one of the phone. A radio without the time counts from when it was switched on, which looks like
    /// decades ago.
    public static func heardAgo(_ node: RadioNode, nowMillis: Int64) -> Int64? {
        guard let heard = node.lastHeard else {
            return nil
        }
        let ago = nowMillis - heard * 1_000
        return (-clockSlack...maxAge).contains(ago) ? max(0, ago) : nil
    }
}
