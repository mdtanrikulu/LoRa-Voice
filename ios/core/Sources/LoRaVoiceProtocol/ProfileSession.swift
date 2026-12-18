// SPDX-License-Identifier: GPL-3.0-or-later

/// Who may have the user's voice.
public enum Sharing: Equatable, Sendable {
    case nobody
    case everyone
    case only(Set<NodeId>)

    public func allows(_ node: NodeId) -> Bool {
        switch self {
        case .nobody: return false
        case .everyone: return true
        case .only(let nodes): return nodes.contains(node)
        }
    }
}

/// A control packet to send to one node at `atMillis`, on the clock the caller uses.
public struct OutgoingPacket: Equatable, Sendable {
    public let to: NodeId
    public let packet: ControlPacket
    public let atMillis: Int64

    public init(to: NodeId, packet: ControlPacket, atMillis: Int64) {
        self.to = to
        self.packet = packet
        self.atMillis = atMillis
    }
}

/// What an event makes the node do.
public struct Reaction: Equatable, Sendable {
    public var send: OutgoingPacket?
    /// Do not send the request to this node that an earlier event scheduled.
    public var cancelRequestTo: NodeId?

    public init(send: OutgoingPacket? = nil, cancelRequestTo: NodeId? = nil) {
        self.send = send
        self.cancelRequestTo = cancelRequestTo
    }

    static let none = Reaction()
}

/// The constants of section 4.1, in milliseconds where they are times.
public enum ProfileTiming {
    public static let minRequestJitter: Int64 = 500
    public static let maxRequestJitter: Int64 = 3_000
    public static let replyWindow: Int64 = 900_000
    public static let unavailableHold: Int64 = 3_600_000
    public static let profileFresh: Int64 = 86_400_000
    public static let profileMaxAge: Int64 = 604_800_000
    public static let replyInterval: Int64 = 240_000
    public static let budget = 60
    public static let budgetPeriod: Int64 = 3_600_000
    static let retryDelays: [Int64] = [300_000, 900_000, 86_400_000]
}

/// Profile exchange, section 4 of the specification, as a state machine: events and the time go in, packets come out.
///
/// It has no clock, radio or randomness of its own and is not thread safe. Times are milliseconds on a monotonic clock
/// that keeps running while the device sleeps, and must not go backwards.
///
/// Memory stays bounded however many node numbers are seen on the mesh, since anyone can invent them: at most
/// `maxProfiles` voices and the state of `maxNodes` nodes are kept.
public final class ProfileSession {
    private let localNode: NodeId
    private let modelId: UInt16
    private let maxProfiles: Int
    private let maxNodes: Int

    /// The user's own profile, or nil if there is none.
    public var ownProfile: VoiceProfile?
    /// Off until the user turns it on.
    public var sharing: Sharing

    private final class Peer {
        var profile: VoiceProfile?
        var confirmedAt: Int64 = 0
        /// Order in which the voices were last spoken with.
        var lastSpoken: Int64 = 0
        var unanswered = 0
        var requestedAt: Int64 = 0
        var windowEnd: Int64?
        var holdEnd: Int64?
        var repliedAt: Int64?
        /// Order in which the nodes were last heard from.
        var heard: UInt64 = 0
    }

    /// Counts packets sent in the last ``ProfileTiming/budgetPeriod``, and those scheduled.
    private struct Budget {
        private var times: [Int64] = []

        mutating func isUsedUp(_ now: Int64) -> Bool {
            times.removeAll { now - $0 >= ProfileTiming.budgetPeriod }
            return times.count >= ProfileTiming.budget
        }

        mutating func spend(_ at: Int64) {
            times.append(at)
        }

        mutating func takeBack(_ at: Int64) {
            if let index = times.firstIndex(of: at) {
                times.remove(at: index)
            }
        }
    }

    private var peers: [NodeId: Peer] = [:]
    private var heard: UInt64 = 0
    private var requests = Budget()
    private var replies = Budget()
    private var spoken: Int64 = 0

    /// - Parameter modelId: the voice model this node uses.
    /// - Precondition: `maxProfiles` is at least 1 and less than `maxNodes`.
    public init(
        localNode: NodeId,
        modelId: UInt16,
        ownProfile: VoiceProfile? = nil,
        sharing: Sharing = .nobody,
        maxProfiles: Int = 64,
        maxNodes: Int = 1024
    ) {
        precondition(maxProfiles >= 1 && maxProfiles < maxNodes, "maxProfiles must be at least 1 and less than maxNodes")
        self.localNode = localNode
        self.modelId = modelId
        self.ownProfile = ownProfile
        self.sharing = sharing
        self.maxProfiles = maxProfiles
        self.maxNodes = maxNodes
    }

    /// A text message from `from` arrived, and this node is able to speak it. Returns the request to send, if one is
    /// due. `jitterMillis` is called only then and has to return a random value from
    /// ``ProfileTiming/minRequestJitter`` to ``ProfileTiming/maxRequestJitter``.
    public func onText(from: NodeId, nowMillis now: Int64, jitterMillis: () -> Int64) -> OutgoingPacket? {
        guard isRemote(from) else {
            return nil
        }
        let peer = peer(from, now)
        let profile = currentProfile(peer, now)
        if profile != nil, now - peer.confirmedAt < ProfileTiming.profileFresh {
            return nil
        }
        if let holdEnd = peer.holdEnd, now < holdEnd {
            return nil
        }
        if peer.unanswered > 0 {
            if now - peer.requestedAt < ProfileTiming.retryDelays[peer.unanswered - 1] {
                return nil
            }
            if peer.unanswered == ProfileTiming.retryDelays.count {
                peer.unanswered = 0
            }
        }
        if requests.isUsedUp(now) {
            return nil
        }
        let sendAt = now + jitterMillis()
        requests.spend(sendAt)
        peer.unanswered += 1
        peer.requestedAt = sendAt
        peer.windowEnd = sendAt + ProfileTiming.replyWindow
        let request = ProfileRequest(modelId: modelId, knownProfileId: profile?.id ?? 0)
        return OutgoingPacket(to: from, packet: .profileRequest(request), atMillis: sendAt)
    }

    /// A payload arrived on the control port.
    public func onPacket(from: NodeId, to: NodeId, payload: [UInt8], nowMillis now: Int64) -> Reaction {
        guard isRemote(from), to == localNode else {
            return .none
        }
        switch ControlPacket.parse(payload) {
        case nil:
            return .none
        case .profileRequest(let request):
            return Reaction(send: answer(from, request, now))
        case .voiceProfile(let profile):
            return onReply(from, profile: profile, status: nil, now)
        case .profileStatus(let status):
            return onReply(from, profile: nil, status: status, now)
        }
    }

    /// The voice to speak a message from `node` with, or nil for the neutral voice. Counts as a use of it.
    public func voice(of node: NodeId, nowMillis now: Int64) -> VoiceProfile? {
        guard let peer = hear(node), let profile = currentProfile(peer, now) else {
            return nil
        }
        spoken += 1
        peer.lastSpoken = spoken
        return profile
    }

    /// The voice of `node` if one is known, for showing it. Unlike ``voice(of:nowMillis:)`` this is not a use of the
    /// voice, and it changes nothing about which nodes and voices are forgotten first.
    public func knownVoice(of node: NodeId, nowMillis now: Int64) -> VoiceProfile? {
        // Not through hear(_:), which would count as hearing from the node.
        peers[node].flatMap { currentProfile($0, now) }
    }

    /// Whether a request to `node` is outstanding and no voice of it is known, so that one may arrive soon.
    public func isExpectingVoice(of node: NodeId, nowMillis now: Int64) -> Bool {
        guard let peer = hear(node) else {
            return false
        }
        return currentProfile(peer, now) == nil && isWindowOpen(peer, now)
    }

    private func answer(_ from: NodeId, _ request: ProfileRequest, _ now: Int64) -> OutgoingPacket? {
        let peer = peer(from, now)
        if let repliedAt = peer.repliedAt, now - repliedAt < ProfileTiming.replyInterval {
            return nil
        }
        if replies.isUsedUp(now) {
            return nil
        }
        replies.spend(now)
        peer.repliedAt = now
        let reply: ControlPacket
        if let profile = ownProfile, profile.modelId == request.modelId, sharing.allows(from) {
            reply = profile.id == request.knownProfileId ? .profileStatus(.unchanged) : .voiceProfile(profile)
        } else {
            reply = .profileStatus(.unavailable)
        }
        return OutgoingPacket(to: from, packet: reply, atMillis: now)
    }

    /// A reply is either a profile or a status.
    private func onReply(_ from: NodeId, profile: VoiceProfile?, status: ProfileStatus?, _ now: Int64) -> Reaction {
        guard let peer = hear(from) else {
            return .none
        }
        guard isWindowOpen(peer, now) else {
            return .none
        }
        if let profile, profile.modelId != modelId {
            return .none
        }
        if status == .unchanged, currentProfile(peer, now) == nil {
            return .none
        }
        let isScheduled = peer.unanswered > 0 && now < peer.requestedAt
        if isScheduled {
            requests.takeBack(peer.requestedAt)
        }
        peer.windowEnd = nil
        peer.unanswered = 0
        if let profile {
            peer.profile = profile
            peer.confirmedAt = now
            spoken += 1
            peer.lastSpoken = spoken
            evictProfiles()
        } else if status == .unchanged {
            peer.confirmedAt = now
        } else {
            peer.profile = nil
            peer.holdEnd = now + ProfileTiming.unavailableHold
        }
        return isScheduled ? Reaction(cancelRequestTo: from) : .none
    }

    /// Looks a node up, which counts as hearing from it.
    private func hear(_ node: NodeId) -> Peer? {
        guard let peer = peers[node] else {
            return nil
        }
        heard += 1
        peer.heard = heard
        return peer
    }

    /// The nodes, and first the ones not heard from for the longest time.
    private func peersInOrder() -> [(node: NodeId, peer: Peer)] {
        peers.map { (node: $0.key, peer: $0.value) }.sorted { $0.peer.heard < $1.peer.heard }
    }

    private func peer(_ node: NodeId, _ now: Int64) -> Peer {
        if let known = hear(node) {
            return known
        }
        if peers.count >= maxNodes {
            // Forgetting a node with nothing pending has no effect at all. If there is none, a voice is worth more than
            // a timer, so that a flood of invented nodes cannot push out voices.
            let ordered = peersInOrder()
            let dispensable = ordered.first { !isPending($0.peer, now) }
                ?? ordered.first { $0.peer.profile == nil }
                ?? ordered.first
            if let dispensable {
                peers[dispensable.node] = nil
            }
        }
        let new = Peer()
        heard += 1
        new.heard = heard
        peers[node] = new
        return new
    }

    /// Whether anything about the node still influences what happens next.
    private func isPending(_ peer: Peer, _ now: Int64) -> Bool {
        if currentProfile(peer, now) != nil || isWindowOpen(peer, now) {
            return true
        }
        if peer.unanswered > 0, now - peer.requestedAt < ProfileTiming.retryDelays[peer.unanswered - 1] {
            return true
        }
        if let holdEnd = peer.holdEnd, now < holdEnd {
            return true
        }
        if let repliedAt = peer.repliedAt, now - repliedAt < ProfileTiming.replyInterval {
            return true
        }
        return false
    }

    private func evictProfiles() {
        let cached = peersInOrder().map(\.peer).filter { $0.profile != nil }
        if cached.count > maxProfiles {
            cached.min { $0.lastSpoken < $1.lastSpoken }?.profile = nil
        }
    }

    /// The cached profile, unless it has not been confirmed for too long.
    private func currentProfile(_ peer: Peer, _ now: Int64) -> VoiceProfile? {
        if now - peer.confirmedAt >= ProfileTiming.profileMaxAge {
            peer.profile = nil
        }
        return peer.profile
    }

    private func isWindowOpen(_ peer: Peer, _ now: Int64) -> Bool {
        if let windowEnd = peer.windowEnd {
            return now <= windowEnd
        }
        return false
    }

    private func isRemote(_ node: NodeId) -> Bool {
        node.isNode && node != localNode
    }
}
