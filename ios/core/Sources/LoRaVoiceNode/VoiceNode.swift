import LoRaVoiceProtocol
import LoRaVoiceRadio

/// A LoRa-Voice node: sends what the user says, and speaks what others send in their voices.
///
/// It is a state machine. What happens goes in with the time, and what is to be done comes out. It has no clock,
/// threads, radio, microphone or loudspeaker of its own, so the same events always lead to the same result.
///
/// Whoever runs it hands every event to ``handle(_:nowMillis:)``, one after the other, carries out the effects that
/// come back, and hands in ``NodeEvent/wake`` when the time of ``wakeAt`` has come. It is not thread safe. Times are
/// milliseconds on a monotonic clock that keeps running while the phone sleeps, and must not go backwards.
public final class VoiceNode {
    /// The longest that the specification allows to wait for a voice (section 4.4), in milliseconds.
    public static let firstMessageHold: Int64 = 10_000
    public static let maxUnspoken = 20
    public static let maxMessages = 200
    public static let maxSenders = 1_024
    public static let retryListening: Int64 = 5_000
    /// How often to ask for the loudspeaker while somebody else has it.
    public static let retrySpeaking: Int64 = 5_000
    /// Messages older than this are not spoken any more if somebody else has the loudspeaker.
    public static let maxDelay: Int64 = 300_000
    /// How long to wait for the receiver of a message to confirm it, after which nothing is expected any more.
    public static let receiverWait: Int64 = 300_000
    public static let userPause: Int64 = 2_000

    private struct Pending {
        let id: Int
        let from: NodeId
        let text: String
        let receivedAt: Int64
        let holdUntil: Int64?
    }

    private struct Outgoing {
        let id: Int
        let text: String
        let to: NodeId?
    }

    /// Nil stands for everyone, so this cannot be an optional node.
    private struct Sentence {
        let to: NodeId?
    }

    /// A control packet that waits for its moment.
    private struct Timed {
        let number: Int
        let packet: OutgoingPacket
    }

    private struct Utterance {
        let number: Int
        let message: Pending
    }

    private enum Listening: Equatable {
        case notAsked
        case asked
        case againAt(Int64)
    }

    /// Whether the user may speak instead of typing.
    public let canListen: Bool

    /// False on a phone that cannot speak, or cannot now. The node is a text-only node then (section 8 of the
    /// specification) and neither asks for voices nor needs any.
    public var canSpeak: Bool {
        prepare != nil && isMouthReady
    }

    /// The latest messages, oldest first.
    public private(set) var messages: [ChatMessage] = []
    public private(set) var sound = SoundState()
    /// Whether the user wants the microphone. It is off until they ask for it.
    public private(set) var talk = TalkState()
    /// The voices of other nodes that are known now. They are personal: show them, but do not log or store them.
    public private(set) var voices: [NodeId: KnownVoice] = [:]
    /// The node that the user talks to alone, or nil while they talk to everyone on the channel.
    public private(set) var target: NodeId?
    /// When to hand in ``NodeEvent/wake`` if nothing else happens before, or nil if nothing waits for its time.
    public private(set) var wakeAt: Int64?

    private let neutralVoice: VoiceProfile
    private let prepare: ((String) throws -> String?)?
    private let jitter: (ClosedRange<Int64>) -> Int64

    private var effects: [NodeEffect] = []
    private var session: ProfileSession?
    private var localNode: NodeId?
    private var shared = SharedVoice()
    private var isPaused = false
    /// What the phone speaks with is there.
    private var isMouthReady = true
    private var lastId = 0

    private var outgoing: [Outgoing] = []
    /// The text that the radio has been asked to take and has not answered for.
    private var handedOver: Outgoing?
    /// Until when the receiver of a message may still confirm it, by the id of the message.
    private var receiverWaits: [Int: Int64] = [:]

    private var timed: [Timed] = []
    private var lastTimed = 0
    /// The number of the request that waits for its moment, by the node that it is for.
    private var requests: [NodeId: Int] = [:]

    private var listening = Listening.notAsked
    private var isMicrophoneWanted = false
    private var lastHeardAt: Int64?
    /// Whom the user talked to when they began the sentence that is being recognised.
    private var sentence: Sentence?

    private var toSpeak: [Pending] = []
    private var speaking: Utterance?
    private var lastUtterance = 0
    private var knownSenders: Set<NodeId> = []
    private var sendersInOrder: [NodeId] = []
    /// When to try again to speak, after the phone did not allow it.
    private var blockedUntil: Int64?

    /// - Parameters:
    ///   - neutralVoice: the voice for senders whose own is not known.
    ///   - canListen: false on a phone without a microphone or without the permission to use it.
    ///   - prepare: gives the text that will be spoken for a message, or nil if there is nothing to say in it, and
    ///     fails if it cannot tell. Nil on a phone that cannot speak.
    ///   - jitter: a random number in the range, for the delay of a request (section 4.2 of the specification).
    public init(
        neutralVoice: VoiceProfile,
        canListen: Bool,
        prepare: ((String) throws -> String?)?,
        jitter: @escaping (ClosedRange<Int64>) -> Int64 = { Int64.random(in: $0) }
    ) {
        self.neutralVoice = neutralVoice
        self.canListen = canListen
        self.prepare = prepare
        self.jitter = jitter
    }

    /// Takes in what happened and returns what is to be done about it, in this order.
    public func handle(_ event: NodeEvent, nowMillis now: Int64) -> [NodeEffect] {
        effects = []
        receiverWaits = receiverWaits.filter { now < $0.value }
        switch event {
        case .radio(let state):
            startSession(state)
        case .received(let message, let radio):
            receive(message, radio, now)
        case .textTaken(let id):
            textTaken(id, now)
        case .textRefused(let id):
            textRefused(id)
        case .delivery(let id, let outcome):
            setDelivery(id, Self.state(of: outcome))
        case .receiverConfirmed(let id):
            if receiverWaits.removeValue(forKey: id) != nil {
                setDelivery(id, .received)
            }
        case .sharedVoice(let shared):
            self.shared = shared
            session?.ownProfile = shared.profile
            session?.sharing = shared.sharing
        case .talking(let isHeld):
            talk.isHeld = isHeld
            if isHeld {
                cutOff()
            }
        case .handsFree(let isHandsFree):
            talk.isHandsFree = isHandsFree
        case .paused(let isPaused):
            self.isPaused = isPaused
        case .talkTo(let node):
            talkTo(node)
        case .send(let text):
            send(text, to: target)
        case .speakAgain(let id):
            queueAgain(id, now)
        case .microphone(let isOn):
            microphoneChanged(isOn)
        case .heard(let heard):
            onHeard(heard, now)
        case .listeningEnded(let end):
            listeningEnded(end, now)
        case .spoken(let utterance, let result):
            onSpoken(utterance, result, now)
        case .mouth(let isReady):
            mouthChanged(isReady)
        case .wake:
            break
        }
        sendDuePackets(now)
        handOverNextText()
        speakNext(now)
        listen(now)
        wakeAt = nextWake(now)
        return effects
    }

    // MARK: - The radio

    private func startSession(_ state: RadioState) {
        guard let node = state.localNode, node != localNode else {
            return
        }
        localNode = node
        let cancelled = Set(requests.values)
        timed.removeAll { cancelled.contains($0.number) }
        requests = [:]
        voices = [:]
        session = ProfileSession(
            localNode: node,
            modelId: neutralVoice.modelId,
            ownProfile: shared.profile,
            sharing: shared.sharing
        )
    }

    private func receive(_ message: MeshMessage, _ radio: RadioState, _ now: Int64) {
        // Messages that waited in the radio may overtake the news that it is connected.
        if session == nil {
            startSession(radio)
        }
        guard let session else {
            return
        }
        switch message {
        case .control(let from, let to, let payload):
            let reaction = session.onPacket(from: from, to: to, payload: payload, nowMillis: now)
            if let node = reaction.cancelRequestTo, let number = requests.removeValue(forKey: node) {
                timed.removeAll { $0.number == number }
            }
            if let packet = reaction.send {
                sendAtItsTime(packet)
            }
            showVoices(session, from, now)

        case .text(let from, let text, let isDirect):
            guard from != localNode, from.isNode else {
                return
            }
            let text = DisplayText.clean(text)
            guard !text.isEmpty else {
                return
            }
            let id = nextId()
            show(ChatMessage(id: id, from: from, text: text, delivery: nil, isDirect: isDirect))
            guard canSpeak else {
                return
            }
            let range = ProfileTiming.minRequestJitter...ProfileTiming.maxRequestJitter
            if let request = session.onText(from: from, nowMillis: now, jitterMillis: { jitter(range) }) {
                requests[request.to] = sendAtItsTime(request)
            }
            let isFirst = knownSenders.insert(from).inserted
            if isFirst {
                sendersInOrder.append(from)
            }
            if sendersInOrder.count > Self.maxSenders {
                knownSenders.remove(sendersInOrder.removeFirst())
            }
            let mayHold = isFirst && session.isExpectingVoice(of: from, nowMillis: now)
            toSpeak.append(
                Pending(
                    id: id,
                    from: from,
                    text: text,
                    receivedAt: now,
                    holdUntil: mayHold ? now + Self.firstMessageHold : nil
                )
            )
            // Old news is worth less than new. A backlog builds up when others talk faster than the voice does.
            if toSpeak.count > Self.maxUnspoken {
                giveUp(toSpeak.removeFirst())
            }
        }
    }

    @discardableResult
    private func sendAtItsTime(_ packet: OutgoingPacket) -> Int {
        lastTimed += 1
        timed.append(Timed(number: lastTimed, packet: packet))
        return lastTimed
    }

    private func sendDuePackets(_ now: Int64) {
        let due = timed
            .filter { $0.packet.atMillis <= now }
            .sorted { ($0.packet.atMillis, $0.number) < ($1.packet.atMillis, $1.number) }
        guard !due.isEmpty else {
            return
        }
        timed.removeAll { $0.packet.atMillis <= now }
        for item in due {
            if case .profileRequest = item.packet.packet {
                requests.removeValue(forKey: item.packet.to)
            }
            effects.append(.sendControl(to: item.packet.to, packet: item.packet.packet))
        }
    }

    /// Brings ``voices`` up to date after a packet of `from`, which may have brought a voice or pushed one out.
    private func showVoices(_ session: ProfileSession, _ from: NodeId, _ now: Int64) {
        var current: [NodeId: KnownVoice] = [:]
        for node in Set(voices.keys).union([from]) {
            guard let profile = session.knownVoice(of: node, nowMillis: now) else {
                continue
            }
            if let known = voices[node], known.profile == profile {
                current[node] = known
            } else {
                current[node] = KnownVoice(profile: profile, since: lastId)
            }
        }
        voices = current
    }

    // MARK: - What the user sends

    private func talkTo(_ node: NodeId?) {
        if let node, !node.isNode || node == localNode {
            return
        }
        target = node
    }

    private func send(_ text: String, to: NodeId?) {
        for message in TextMessages.split(text) {
            let id = nextId()
            show(ChatMessage(id: id, from: nil, text: message, delivery: .sending, to: to))
            outgoing.append(Outgoing(id: id, text: message, to: to))
        }
    }

    /// One text at a time, since the radio sends them at least two and a half seconds apart and in the order in
    /// which it gets them.
    private func handOverNextText() {
        guard handedOver == nil, !outgoing.isEmpty else {
            return
        }
        let message = outgoing.removeFirst()
        handedOver = message
        effects.append(.sendText(id: message.id, text: message.text, to: message.to))
    }

    private func textTaken(_ id: Int, _ now: Int64) {
        guard let message = handedOver, message.id == id else {
            return
        }
        handedOver = nil
        // The word of the receiver can come after the first news, over several radios, or never.
        if message.to != nil {
            receiverWaits[id] = now + Self.receiverWait
        }
    }

    private func textRefused(_ id: Int) {
        guard handedOver?.id == id else {
            return
        }
        handedOver = nil
        setDelivery(id, .notSent)
    }

    private static func state(of outcome: DeliveryOutcome) -> ChatMessage.DeliveryState {
        switch outcome {
        case .received: return .received
        case .heard: return .heard
        case .unconfirmed: return .notConfirmed
        case .noKey: return .noKey
        }
    }

    // MARK: - The ear

    private func listen(_ now: Int64) {
        guard canListen else {
            return
        }
        let isWanted = talk.wantsMicrophone && !isPaused
        switch listening {
        case .asked:
            if isWanted != isMicrophoneWanted {
                isMicrophoneWanted = isWanted
                effects.append(.wantMicrophone(isWanted))
            }
        case .againAt(let time) where now < time:
            break
        case .notAsked, .againAt:
            listening = .asked
            isMicrophoneWanted = isWanted
            effects.append(.listen(microphoneWanted: isWanted))
        }
    }

    private func microphoneChanged(_ isOn: Bool) {
        guard listening == .asked else {
            return
        }
        sound.isListening = isOn
        if isOn {
            sound.problem = nil
        }
    }

    private func onHeard(_ heard: HeardSpeech, _ now: Int64) {
        guard listening == .asked else {
            return
        }
        switch heard {
        case .partial(let text):
            lastHeardAt = now
            if sentence == nil {
                sentence = Sentence(to: target)
            }
            sound.heard = text

        case .final(let text):
            lastHeardAt = nil
            // What was said to one person must not go to everyone because the user turned away at its end.
            let begun = sentence
            sentence = nil
            sound.heard = nil
            if let begun {
                send(text, to: begun.to)
            } else {
                send(text, to: target)
            }
        }
    }

    private func listeningEnded(_ end: ListeningEnd, _ now: Int64) {
        guard listening == .asked else {
            return
        }
        switch end {
        case .modelMissing: sound.problem = .hearingModelMissing
        case .failed: sound.problem = .listeningFailed
        }
        lastHeardAt = nil
        sentence = nil
        sound.isListening = false
        sound.heard = nil
        // Another app may have taken the microphone for a moment.
        listening = .againAt(now + Self.retryListening)
    }

    // MARK: - The mouth

    private func speakNext(_ now: Int64) {
        guard let prepare, isMouthReady, speaking == nil else {
            return
        }
        while timeUntilUserIsDone(now) == nil, timeUntilNextAttempt(now) == nil, !isPaused, !talk.isHeld,
              let next = takeNext(now)
        {
            do {
                guard let text = try prepare(next.text) else {
                    continue
                }
                let theirs = session?.voice(of: next.from, nowMillis: now)
                // The session forgets voices that were not confirmed for long, and this is where it shows.
                if theirs == nil {
                    voices[next.from] = nil
                }
                change(next.id) { $0.voice = theirs != nil ? .theirs : .neutral }
                sound.speakingFor = next.from
                sound.speaking = next.id
                lastUtterance += 1
                speaking = Utterance(number: lastUtterance, message: next)
                effects.append(.speak(utterance: lastUtterance, text: text, voice: theirs ?? neutralVoice))
                return
            } catch {
                giveUp(next)
                sound.problem = .speakingFailed
            }
        }
    }

    private func onSpoken(_ utterance: Int, _ result: SpeechResult, _ now: Int64) {
        guard let spoken = speaking, spoken.number == utterance else {
            return
        }
        speaking = nil
        sound.speakingFor = nil
        sound.speaking = nil
        switch result {
        case .finished:
            blockedUntil = nil
            sound.isBlocked = false
            if sound.problem == .speakingFailed {
                sound.problem = nil
            }
        case .blocked:
            postpone(spoken.message, now)
        case .failed:
            giveUp(spoken.message)
            sound.problem = .speakingFailed
        }
    }

    /// What the phone speaks with arrived, or is gone. Without it nothing waits to be spoken: what did is on the
    /// screen, and is marked as not spoken.
    private func mouthChanged(_ isReady: Bool) {
        isMouthReady = isReady
        guard !isReady else {
            return
        }
        if let spoken = speaking {
            cutOff()
            giveUp(spoken.message)
        }
        toSpeak.forEach(giveUp)
        toSpeak = []
        blockedUntil = nil
        sound.isBlocked = false
        if sound.problem == .speakingFailed {
            sound.problem = nil
        }
    }

    /// Ends what is being spoken, because the user holds the talk button. What was cut off is not spoken again by
    /// itself: its text is on the screen, and the user decided to talk over it.
    private func cutOff() {
        guard let spoken = speaking else {
            return
        }
        speaking = nil
        sound.speakingFor = nil
        sound.speaking = nil
        effects.append(.stopSpeaking(utterance: spoken.number))
    }

    private func queueAgain(_ id: Int, _ now: Int64) {
        guard canSpeak, let message = messages.first(where: { $0.id == id }), let from = message.from else {
            return
        }
        if sound.speaking == id || toSpeak.contains(where: { $0.id == id }) {
            return
        }
        toSpeak.insert(Pending(id: id, from: from, text: message.text, receivedAt: now, holdUntil: nil), at: 0)
        change(id) { $0.isUnspoken = false }
    }

    /// Keeps a message that the phone did not let out, to be spoken from its beginning later.
    private func postpone(_ message: Pending, _ now: Int64) {
        toSpeak.insert(message, at: 0)
        let current = toSpeak.filter { now - $0.receivedAt < Self.maxDelay }
        let outdated = toSpeak.filter { now - $0.receivedAt >= Self.maxDelay }
        let surplus = current.dropLast(Self.maxUnspoken)
        (outdated + surplus).forEach(giveUp)
        toSpeak = Array(current.dropFirst(surplus.count))
        blockedUntil = toSpeak.isEmpty ? nil : now + Self.retrySpeaking
        sound.isBlocked = !toSpeak.isEmpty
    }

    private func giveUp(_ message: Pending) {
        change(message.id) { $0.isUnspoken = true }
    }

    private func timeUntilNextAttempt(_ now: Int64) -> Int64? {
        guard let blockedUntil, blockedUntil > now else {
            return nil
        }
        return blockedUntil - now
    }

    /// Speaking would cut the user off, since it switches the microphone off. Waits for a pause then, but not longer
    /// than it takes to notice that nothing is being said. While the talk button is held nothing is spoken at all.
    private func timeUntilUserIsDone(_ now: Int64) -> Int64? {
        guard let lastHeardAt, lastHeardAt + Self.userPause > now else {
            return nil
        }
        return lastHeardAt + Self.userPause - now
    }

    /// Removes the first message that may be spoken now. A held message also holds later ones of the same sender.
    private func takeNext(_ now: Int64) -> Pending? {
        var held: Set<NodeId> = []
        let index = toSpeak.firstIndex { pending in
            if isHeld(pending, now) {
                held.insert(pending.from)
            }
            return !held.contains(pending.from)
        }
        return index.map { toSpeak.remove(at: $0) }
    }

    private func isHeld(_ pending: Pending, _ now: Int64) -> Bool {
        guard let holdUntil = pending.holdUntil, now < holdUntil else {
            return false
        }
        return session?.isExpectingVoice(of: pending.from, nowMillis: now) == true
    }

    // MARK: - Time

    /// The next moment at which something changes by itself. Too early a call costs nothing, so this does not ask
    /// the session whether a voice is still expected.
    private func nextWake(_ now: Int64) -> Int64? {
        var times = timed.map(\.packet.atMillis)
        if case .againAt(let time) = listening, canListen {
            times.append(time)
        }
        if canSpeak, speaking == nil, !toSpeak.isEmpty {
            if let lastHeardAt {
                times.append(lastHeardAt + Self.userPause)
            }
            if let blockedUntil {
                times.append(blockedUntil)
            }
            times.append(contentsOf: toSpeak.compactMap(\.holdUntil))
        }
        return times.filter { $0 > now }.min()
    }

    // MARK: - Messages

    private func nextId() -> Int {
        lastId += 1
        return lastId
    }

    private func show(_ message: ChatMessage) {
        messages.append(message)
        if messages.count > Self.maxMessages {
            messages.removeFirst(messages.count - Self.maxMessages)
        }
    }

    /// What the receiver said stands, whatever other nodes report later.
    private func setDelivery(_ id: Int, _ delivery: ChatMessage.DeliveryState) {
        change(id) { message in
            if message.delivery != .received {
                message.delivery = delivery
            }
        }
    }

    private func change(_ id: Int, _ change: (inout ChatMessage) -> Void) {
        if let index = messages.firstIndex(where: { $0.id == id }) {
            change(&messages[index])
        }
    }
}
