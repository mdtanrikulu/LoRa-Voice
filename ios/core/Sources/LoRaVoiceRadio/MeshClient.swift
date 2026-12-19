import LoRaVoiceProtocol

/// The phone's side of the conversation with a Meshtastic radio, reduced to what LoRa-Voice needs (section 2 of the
/// specification): it asks the radio for its configuration and its nodes, sends texts and control packets, and
/// tells what became of them.
///
/// It is a state machine, like the node. Whoever runs it has the connection, by Bluetooth for example, and hands in
/// what happens there, one event after the other, with the time. It carries out the effects that come back, and
/// hands in ``Event/wake`` when the time of ``wakeAt`` has come. It is not thread safe. Times are milliseconds on a
/// monotonic clock that must not go backwards.
///
/// Nothing here repeats a packet: the radio does that itself, and a second try from the phone would be a second
/// transmission on the air.
public final class MeshClient {
    /// Firmware refuses a text within two seconds of the last one.
    public static let textInterval: Int64 = 2_500
    /// How long to wait for news of a sent text before it counts as not confirmed.
    public static let ackTimeout: Int64 = 30_000
    /// How long the receiver of a text may take to confirm it. The node does not wait longer either.
    public static let receiverWait: Int64 = 300_000
    /// A radio that sends nothing for this long while it should be telling about itself does not answer any more.
    public static let handshakeSilence: Int64 = 30_000
    /// A radio that takes longer than this to tell about itself never finishes.
    public static let handshakeLimit: Int64 = 600_000
    /// The pause on each side of the heartbeat between the two halves of the handshake, which the radio needs.
    public static let settleTime: Int64 = 100
    /// How often the radio hears from the phone, so that it does not go to sleep while the phone is there.
    public static let heartbeatInterval: Int64 = 30_000
    /// Packets that arrive before the radio has told about itself wait, up to this many.
    public static let maxHeldPackets = 64
    public static let maxChannelIndex = 7

    /// The oldest firmware that speaks what this code speaks.
    static let oldestFirmware = [2, 3, 15]
    static let configNonce: UInt32 = 69420
    static let nodesNonce: UInt32 = 69421
    static let publicKeySize = 32
    /// The most often that a packet can be passed on.
    static let maxHops: UInt32 = 7

    public enum Event: Equatable, Sendable {
        /// The user chose a radio, and the app begins to connect to it.
        case connect

        /// The connection is there: the radio takes what is written, and what it sends arrives.
        case linkUp

        /// The connection was lost. The app sets it up again by itself.
        case linkDown

        /// The radio cannot be reached before the user does something.
        case linkFailed

        /// The user lets go of the radio.
        case disconnect

        /// One message, as the radio handed it over.
        case fromRadio([UInt8])

        /// A text of at most 200 UTF-8 bytes, for everyone on the channel or for one node alone.
        case sendText(id: Int, text: String, to: NodeId?)

        case sendControl(to: NodeId, packet: ControlPacket)

        /// The time of ``MeshClient/wakeAt`` has come.
        case wake
    }

    public enum Effect: Equatable, Sendable {
        /// Write this message to the radio.
        case toRadio([UInt8])

        /// Drop the connection and set it up again: the radio does not answer as it should.
        case restartLink

        /// Drop the connection and leave it at that. ``MeshClient/state`` says why.
        case closeLink

        case received(MeshMessage)

        /// The text was written to the radio. Texts go out in the order in which they came in, and at least two
        /// and a half seconds apart, so this may take a while.
        case textTaken(id: Int)

        /// The radio is not connected, so the text went nowhere.
        case textRefused(id: Int)

        /// The first news of a text that was written to the radio.
        case delivery(id: Int, DeliveryOutcome)

        /// The node that a text was for confirmed it itself, after other news.
        case receiverConfirmed(id: Int)
    }

    private enum Phase: Equatable {
        /// No connection.
        case down
        /// Asked for the configuration.
        case config
        /// Waiting to send the heartbeat between the two halves.
        case beforeHeartbeat(at: Int64)
        /// Waiting to ask for the nodes.
        case afterHeartbeat(at: Int64)
        /// Asked for the nodes.
        case nodes
        case ready
    }

    private struct Pending {
        /// The id that the node gave the message.
        let message: Int
        let receiver: NodeId?
        let sentAt: Int64
        var hasNews = false
    }

    private struct Text {
        let id: Int
        let text: String
        let to: NodeId?
    }

    public private(set) var state = RadioState.disconnected
    /// The other nodes that the radio knows of.
    public private(set) var nodes: [NodeId: RadioNode] = [:]
    /// When to hand in ``Event/wake`` if nothing else happens before, or nil if nothing waits for its time.
    public private(set) var wakeAt: Int64?

    /// The channel to send and receive on.
    ///
    /// - Precondition: between 0 and ``maxChannelIndex``.
    public var channel = 0 {
        willSet {
            precondition((0...Self.maxChannelIndex).contains(newValue), "no such channel: \(newValue)")
        }
    }

    private var effects: [Effect] = []
    private var phase = Phase.down
    /// Whether this radio has answered before, since the user chose it.
    private var wasConnected = false
    private var lastFrameAt: Int64 = 0
    private var handshakeBegan: Int64 = 0

    private var ownNumber: UInt32?
    private var channels: [UInt32: MeshWire.Channel] = [:]
    private var hopLimit: UInt32?
    private var known: [UInt32: MeshWire.NodeInfo] = [:]
    private var held: [MeshWire.MeshPacket] = []

    private var nextPacketId: UInt32
    private var nextNonce: UInt32 = 2
    private var nextHeartbeatAt: Int64 = 0
    private var texts: [Text] = []
    private var nextTextAt: Int64 = 0
    /// Texts that the radio has, by the id of their packet.
    private var pending: [UInt32: Pending] = [:]

    /// - Parameter firstPacketId: where to begin counting packets. It has to differ from one run to the next,
    ///   because radios drop a packet whose sender and id they have seen in the last minutes.
    public init(firstPacketId: UInt32 = .random(in: 1...UInt32.max)) {
        nextPacketId = firstPacketId
    }

    /// Takes in what happened and returns what is to be done about it, in this order.
    public func handle(_ event: Event, nowMillis now: Int64) -> [Effect] {
        effects = []
        forgetOld(now)
        switch event {
        case .connect:
            reset(to: .connecting)
            wasConnected = false
        case .linkUp:
            switch state {
            case .disconnected, .failed:
                break
            case .connected:
                // A new connection without news of the end of the old one.
                state = .reconnecting
                beginHandshake(now)
            case .connecting, .reconnecting:
                beginHandshake(now)
            }
        case .linkDown:
            if phase != .down || state == .connecting || state == .reconnecting {
                endSession()
                state = wasConnected ? .reconnecting : .connecting
            }
        case .linkFailed:
            if state != .disconnected {
                reset(to: .failed(.unreachable))
            }
        case .disconnect:
            if state != .disconnected {
                reset(to: .disconnected)
                effects.append(.closeLink)
            }
        case .fromRadio(let bytes):
            if phase != .down, let message = MeshWire.FromRadio.parse(bytes) {
                lastFrameAt = now
                read(message, now)
            }
        case .sendText(let id, let text, let to):
            if phase == .ready, text.utf8.count <= TextMessages.maxTextBytes {
                texts.append(Text(id: id, text: text, to: to))
            } else {
                effects.append(.textRefused(id: id))
            }
        case .sendControl(let to, let packet):
            // A packet that cannot go out counts as sent and unanswered (section 2 of the specification).
            if phase == .ready {
                write(to: to, port: MeshWire.Port.privateApp, payload: packet.bytes)
            }
        case .wake:
            break
        }
        passTime(now)
        wakeAt = nextWake(now)
        return effects
    }

    // MARK: - Connecting

    private func reset(to state: RadioState) {
        endSession()
        self.state = state
        nodes = [:]
        known = [:]
    }

    /// Ends what depends on the connection. What was sent and not heard of stays that way.
    private func endSession() {
        phase = .down
        for (_, sent) in pending.sorted(by: { $0.value.message < $1.value.message }) where !sent.hasNews {
            effects.append(.delivery(id: sent.message, .unconfirmed))
        }
        pending = [:]
        for text in texts {
            effects.append(.textRefused(id: text.id))
        }
        texts = []
        held = []
    }

    private func beginHandshake(_ now: Int64) {
        endSession()
        ownNumber = nil
        channels = [:]
        hopLimit = nil
        known = [:]
        nodes = [:]
        phase = .config
        handshakeBegan = now
        lastFrameAt = now
        effects.append(.toRadio(MeshWire.ToRadio.wantConfig(Self.configNonce).bytes))
    }

    /// Gives up on a connection over which the radio does not answer as it should.
    private func restartLink() {
        endSession()
        state = wasConnected ? .reconnecting : .connecting
        effects.append(.restartLink)
    }

    private func read(_ message: MeshWire.FromRadio, _ now: Int64) {
        switch message {
        case .myInfo(let number):
            ownNumber = number
        case .nodeInfo(let info):
            known[info.number] = info
            showNodes()
        case .metadata(let version):
            if Self.isTooOld(version) {
                reset(to: .failed(.firmwareTooOld))
                effects.append(.closeLink)
            }
        case .channel(let channel):
            channels[channel.index] = channel
            showConnection()
        case .config(let limit):
            if let limit {
                // A radio that is set to 0 uses its default, which is the 3 that goes out without this.
                hopLimit = (1...Self.maxHops).contains(limit) ? limit : nil
            }
        case .configComplete(let nonce):
            if phase == .config, nonce == Self.configNonce {
                phase = .beforeHeartbeat(at: now + Self.settleTime)
            } else if phase == .nodes, nonce == Self.nodesNonce {
                becomeReady(now)
            }
        case .rebooted:
            // The radio started again and knows nothing of this session.
            state = wasConnected ? .reconnecting : .connecting
            beginHandshake(now)
        case .packet(let packet):
            if phase == .ready {
                receive(packet)
            } else {
                held.append(packet)
                if held.count > Self.maxHeldPackets {
                    held.removeFirst()
                }
            }
        case .queueStatus(let status):
            if !status.isTaken, let sent = pending.removeValue(forKey: status.packetId), !sent.hasNews {
                // 39 is what a radio answers that lacks the key of the receiver.
                effects.append(.delivery(id: sent.message, status.result == 39 ? .noKey : .unconfirmed))
            }
        case .other:
            break
        }
    }

    private func becomeReady(_ now: Int64) {
        guard ownNumber != nil else {
            // A radio that does not say who it is cannot be used.
            return restartLink()
        }
        phase = .ready
        wasConnected = true
        nextHeartbeatAt = now + Self.heartbeatInterval
        showConnection()
        showNodes()
        let waiting = held
        held = []
        waiting.forEach(receive)
    }

    private func showConnection() {
        guard phase == .ready, let ownNumber else {
            return
        }
        let shown = channels.values
            .filter { $0.role != .disabled }
            .sorted { $0.index < $1.index }
            .map { channel in
                RadioChannel(
                    index: Int(channel.index),
                    name: Self.isBlank(channel.name) ? nil : channel.name,
                    isPrimary: channel.role == .primary
                )
            }
        state = .connected(
            localNode: NodeId(ownNumber),
            channels: shown,
            isLicensed: known[ownNumber]?.user?.isLicensed == true
        )
    }

    private func showNodes() {
        var shown: [NodeId: RadioNode] = [:]
        for info in known.values where info.number != ownNumber {
            let id = NodeId(info.number)
            // The radio drops what a node sends that its user told it to ignore, so there is nobody to show.
            guard id.isNode, !info.isIgnored else {
                continue
            }
            shown[id] = RadioNode(
                id: id,
                name: info.user.flatMap { Self.isBlank($0.longName) ? nil : $0.longName },
                lastHeard: info.lastHeard > 0 ? Int64(info.lastHeard) : nil,
                hops: info.hopsAway.map(Int.init),
                hasKey: Self.hasKey(info),
                takesMessages: info.user?.isUnmessagable != true
            )
        }
        nodes = shown
        if phase == .ready {
            showConnection()
        }
    }

    private static func hasKey(_ info: MeshWire.NodeInfo?) -> Bool {
        info?.user?.publicKey.count == publicKeySize
    }

    private static func isBlank(_ text: String) -> Bool {
        text.unicodeScalars.allSatisfy(\.properties.isWhitespace)
    }

    /// Whether a version like `2.7.11.ee68575` is older than this code can talk to. One that cannot be read is
    /// not: a missing version is not an old one.
    static func isTooOld(_ version: String) -> Bool {
        let parts = version.split(separator: ".").prefix(3).map { Int($0) }
        guard parts.count == 3, let numbers = parts as? [Int] else {
            return false
        }
        return numbers.lexicographicallyPrecedes(oldestFirmware)
    }

    // MARK: - Receiving

    private func receive(_ packet: MeshWire.MeshPacket) {
        guard let data = packet.decoded else {
            // The radio could not decrypt it, and the phone has no keys.
            return
        }
        remember(packet, data)
        if data.port == MeshWire.Port.routing, data.requestId != 0 {
            routingNews(packet, data)
        }
        let from = NodeId(packet.from)
        let isDirect = packet.to != MeshWire.broadcast
        guard from.isNode, !isDirect || packet.to == ownNumber else {
            return
        }
        // Firmware marks messages encrypted for this node alone as channel 0, whichever channel is in use.
        guard packet.pkiEncrypted || packet.channel == UInt32(channel) else {
            return
        }
        switch data.port {
        case MeshWire.Port.textMessage:
            // A reaction is an emoji stuck to an earlier message, not something somebody said.
            if data.emoji == 0, let text = TextMessages.decode(data.payload) {
                effects.append(.received(.text(from: from, text: text, isDirect: isDirect)))
            }
        case MeshWire.Port.privateApp:
            // Anybody on the channel could have sent it in the name of a node that would have encrypted it.
            if packet.pkiEncrypted || !Self.hasKey(known[packet.from]) {
                effects.append(.received(.control(from: from, to: NodeId(packet.to), payload: data.payload)))
            }
        default:
            break
        }
    }

    /// Keeps up with what the radio itself notes about the sender of every packet.
    private func remember(_ packet: MeshWire.MeshPacket, _ data: MeshWire.Data) {
        guard packet.from != 0, packet.from != ownNumber, NodeId(packet.from).isNode else {
            return
        }
        var info = known[packet.from] ?? MeshWire.NodeInfo(number: packet.from)
        if packet.rxTime != 0 {
            info.lastHeard = packet.rxTime
        }
        // Older firmware leaves out with how many hops a packet began, which reads like none.
        let knowsStart = packet.hopStart != 0 || data.bitfield != nil
        if knowsStart, packet.hopStart >= packet.hopLimit {
            info.hopsAway = packet.hopStart - packet.hopLimit
        }
        if data.port == MeshWire.Port.nodeInfo, let user = MeshWire.User.parse(data.payload) {
            let isEmpty = user.longName.isEmpty && user.publicKey.isEmpty
            // A radio keeps the first key that it learns for a node, and so does this.
            let isOtherKey = Self.hasKey(info) && user.publicKey != info.user?.publicKey
            if !isEmpty, !isOtherKey {
                info.user = user
            }
        }
        if known[packet.from] != info {
            known[packet.from] = info
            showNodes()
        }
    }

    private func routingNews(_ packet: MeshWire.MeshPacket, _ data: MeshWire.Data) {
        guard var sent = pending[data.requestId],
              case .error(let reason)? = MeshWire.Routing.parse(data.payload)
        else {
            return
        }
        // The radio makes up a confirmation of its own when it hears another node pass a message on.
        let isOwnRadio = packet.from == 0 || packet.from == ownNumber
        if reason == 0, !isOwnRadio, let receiver = sent.receiver, packet.from == receiver.raw {
            let id = sent.message
            effects.append(sent.hasNews ? .receiverConfirmed(id: id) : .delivery(id: id, .received))
            pending[data.requestId] = nil
            return
        }
        guard !sent.hasNews else {
            return
        }
        if reason == 0 {
            effects.append(.delivery(id: sent.message, .heard))
        } else {
            let isKeyMissing = MeshWire.Routing.keyErrors.contains(reason)
            effects.append(.delivery(id: sent.message, isKeyMissing ? .noKey : .unconfirmed))
        }
        sent.hasNews = true
        // Only the receiver of a message for one node has more to say after this.
        pending[data.requestId] = sent.receiver == nil ? nil : sent
    }

    // MARK: - Sending

    @discardableResult
    private func write(to: NodeId?, port: UInt32, payload: [UInt8]) -> UInt32 {
        var packet = MeshWire.MeshPacket()
        packet.to = to?.raw ?? MeshWire.broadcast
        packet.channel = UInt32(channel)
        packet.decoded = MeshWire.Data(port: port, payload: payload)
        packet.id = nextPacketId
        // Without it the radio would not pass on how often others may repeat the packet.
        packet.hopLimit = hopLimit ?? 3
        packet.wantAck = true
        // 0 is no id.
        nextPacketId = nextPacketId == .max ? 1 : nextPacketId + 1
        effects.append(.toRadio(MeshWire.ToRadio.packet(packet).bytes))
        return packet.id
    }

    private func passTime(_ now: Int64) {
        switch phase {
        case .down:
            return
        case .ready:
            break
        default:
            if now - lastFrameAt >= Self.handshakeSilence || now - handshakeBegan >= Self.handshakeLimit {
                return restartLink()
            }
        }
        if case .beforeHeartbeat(let time) = phase, now >= time {
            effects.append(.toRadio(MeshWire.ToRadio.heartbeat(nonce: nonce()).bytes))
            phase = .afterHeartbeat(at: now + Self.settleTime)
        } else if case .afterHeartbeat(let time) = phase, now >= time {
            effects.append(.toRadio(MeshWire.ToRadio.wantConfig(Self.nodesNonce).bytes))
            phase = .nodes
            lastFrameAt = now
        }
        guard phase == .ready else {
            return
        }
        while let text = texts.first, now >= nextTextAt {
            texts.removeFirst()
            let packetId = write(to: text.to, port: MeshWire.Port.textMessage, payload: Array(text.text.utf8))
            pending[packetId] = Pending(message: text.id, receiver: text.to, sentAt: now)
            nextTextAt = now + Self.textInterval
            effects.append(.textTaken(id: text.id))
        }
        for (packetId, sent) in pending.sorted(by: { $0.value.message < $1.value.message })
        where !sent.hasNews && now - sent.sentAt >= Self.ackTimeout {
            effects.append(.delivery(id: sent.message, .unconfirmed))
            // Only the receiver of a message for one node has more to say after this.
            if sent.receiver == nil {
                pending[packetId] = nil
            } else {
                pending[packetId]?.hasNews = true
            }
        }
        if now >= nextHeartbeatAt {
            effects.append(.toRadio(MeshWire.ToRadio.heartbeat(nonce: nonce()).bytes))
            nextHeartbeatAt = now + Self.heartbeatInterval
        }
    }

    /// Stops waiting for the receivers of texts that were sent too long ago. This comes before anything else is
    /// looked at, so that a confirmation counts until the time is over and not a moment longer.
    private func forgetOld(_ now: Int64) {
        for (packetId, sent) in pending.sorted(by: { $0.value.message < $1.value.message })
        where now - sent.sentAt >= Self.receiverWait {
            if !sent.hasNews {
                effects.append(.delivery(id: sent.message, .unconfirmed))
            }
            pending[packetId] = nil
        }
    }

    /// A number that differs from the last one, because radios drop a message that repeats the one before. It is
    /// never 1, which would make the radio announce itself on the air.
    private func nonce() -> UInt32 {
        defer { nextNonce = nextNonce == .max ? 2 : nextNonce + 1 }
        return nextNonce
    }

    private func nextWake(_ now: Int64) -> Int64? {
        var times: [Int64] = []
        switch phase {
        case .down:
            return nil
        case .beforeHeartbeat(let time), .afterHeartbeat(let time):
            times.append(time)
        case .config, .nodes:
            times.append(min(lastFrameAt + Self.handshakeSilence, handshakeBegan + Self.handshakeLimit))
        case .ready:
            times.append(nextHeartbeatAt)
            if !texts.isEmpty {
                times.append(nextTextAt)
            }
            times.append(contentsOf: pending.values.filter { !$0.hasNews }.map { $0.sentAt + Self.ackTimeout })
        }
        return times.filter { $0 > now }.min()
    }
}

/// What goes to a radio and comes from it may hold what somebody said, or their voice. Neither ends up in logs by
/// accident: none of the ways to print these shows more than their kind and size.
extension MeshClient.Event: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public var description: String {
        switch self {
        case .connect: return "connect"
        case .linkUp: return "linkUp"
        case .linkDown: return "linkDown"
        case .linkFailed: return "linkFailed"
        case .disconnect: return "disconnect"
        case .fromRadio(let bytes): return "fromRadio(\(bytes.count) bytes)"
        case .sendText(let id, let text, let to):
            return "sendText(id: \(id), \(text.utf8.count) bytes, to: \(to.map(String.init(describing:)) ?? "everyone"))"
        case .sendControl(let to, _): return "sendControl(to: \(to))"
        case .wake: return "wake"
        }
    }

    public var debugDescription: String {
        description
    }

    public var customMirror: Mirror {
        Mirror(self, children: [])
    }
}

extension MeshClient.Effect: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public var description: String {
        switch self {
        case .toRadio(let bytes): return "toRadio(\(bytes.count) bytes)"
        case .restartLink: return "restartLink"
        case .closeLink: return "closeLink"
        case .received(let message): return "received(\(message))"
        case .textTaken(let id): return "textTaken(id: \(id))"
        case .textRefused(let id): return "textRefused(id: \(id))"
        case .delivery(let id, let outcome): return "delivery(id: \(id), \(outcome))"
        case .receiverConfirmed(let id): return "receiverConfirmed(id: \(id))"
        }
    }

    public var debugDescription: String {
        description
    }

    public var customMirror: Mirror {
        Mirror(self, children: [])
    }
}
