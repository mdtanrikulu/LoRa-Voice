import Foundation
import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceRadio
import XCTest

let annId = NodeId(0x0A0A_0A0A)
let bobId = NodeId(0x1111_1111)
let carolId = NodeId(0x2222_2222)

extension Array {
    /// The element, if there is exactly one.
    var single: Element? {
        count == 1 ? first : nil
    }
}

extension FakeMesh.Sent {
    var isProfile: Bool {
        if case .voiceProfile = packet {
            return true
        }
        return false
    }

    var isRequest: Bool {
        if case .profileRequest = packet {
            return true
        }
        return false
    }
}

/// A profile that differs for every `seed`.
func testVoice(_ seed: Int) -> VoiceProfile {
    let embedding = (0..<192).map { Float(sin(Double($0) * 0.1 + Double(seed))) }
    return VoiceProfile.encode(modelId: VoiceModels.zonos3Mini, embedding: embedding)!
}

/// The same numbers for the same seed, on every machine.
struct Dice {
    private var state: UInt64

    init(_ seed: UInt64) {
        state = seed
    }

    mutating func roll(_ sides: Int64) -> Int64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var value = state
        value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
        value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
        value ^= value >> 31
        return Int64(value % UInt64(sides))
    }
}

/// Radios that hear each other, unless `isLost` says otherwise for a message from one node to another.
final class FakeMesh {
    struct Sent {
        let from: NodeId
        let to: NodeId
        let text: String?
        let packet: ControlPacket?
    }

    let world: World
    private let airtime: Int64
    var radios: [FakeRadio] = []
    /// Keeps everyone on the mesh alive for as long as the mesh, also those that a test does not look at again.
    var people: [Person] = []
    var sent: [Sent] = []
    var isLost: (Sent, _ receiver: NodeId) -> Bool = { _, _ in false }
    /// Nodes that only pass on what they hear. A message that they pass on is heard, but not received.
    var relays = 0

    init(world: World, airtime: Int64 = 1_000) {
        self.world = world
        self.airtime = airtime
    }

    /// Tells who got the message, when it has been on the air.
    func transmit(_ message: Sent, done: @escaping ([NodeId]) -> Void) {
        sent.append(message)
        world.after(airtime) { [self] in
            let isDirect = message.to != .broadcast
            let receivers = radios.filter {
                $0.node != message.from && (!isDirect || message.to == $0.node) && !isLost(message, $0.node)
            }
            for receiver in receivers {
                if let text = message.text {
                    receiver.hear(.text(from: message.from, text: text, isDirect: isDirect))
                } else {
                    receiver.hear(.control(from: message.from, to: message.to, payload: message.packet!.bytes))
                }
            }
            done(receivers.map(\.node))
        }
    }
}

final class FakeRadio {
    let node: NodeId
    private let mesh: FakeMesh
    /// Takes the events of this radio to its node.
    var tell: (NodeEvent) -> Void = { _ in }
    var state: RadioState {
        didSet {
            let state = state
            mesh.world.after { [self] in tell(.radio(state)) }
        }
    }

    /// Nodes whose key this radio lacks. It sends nothing to them alone.
    var withoutKey: Set<NodeId> = []
    /// How long the receiver of a message takes to confirm it after it was heard, or nil if it never does.
    var receiverDelay: Int64? = 0

    init(node: NodeId, mesh: FakeMesh) {
        self.node = node
        self.mesh = mesh
        state = .connected(localNode: node, channels: [])
        mesh.radios.append(self)
    }

    /// A message arrives. The node reads the state of the radio when it gets to the message, not before.
    func hear(_ message: MeshMessage) {
        mesh.world.after { [self] in tell(.received(message, radio: state)) }
    }

    func sendText(id: Int, text: String, to: NodeId?) {
        send(FakeMesh.Sent(from: node, to: to ?? .broadcast, text: text, packet: nil)) { [self] delivery in
            guard let delivery else {
                tell(.textRefused(id: id))
                return
            }
            tell(.textTaken(id: id))
            tell(.delivery(id: id, delivery.first))
            if let delay = delivery.receiverAfter {
                mesh.world.after(delay) { [self] in tell(.receiverConfirmed(id: id)) }
            }
        }
    }

    func sendControl(to: NodeId, packet: ControlPacket) {
        // Over the air it is bytes, and what comes back from them is what was sent.
        send(FakeMesh.Sent(from: node, to: to, text: nil, packet: ControlPacket.parse(packet.bytes))) { _ in }
    }

    private struct Delivery {
        let first: DeliveryOutcome
        /// When the receiver confirms, or nil if it never does.
        let receiverAfter: Int64?
    }

    /// Tells what became of the message, or nil if the radio did not take it.
    private func send(_ message: FakeMesh.Sent, done: @escaping (Delivery?) -> Void) {
        guard state.localNode != nil else {
            mesh.world.after { done(nil) }
            return
        }
        let isDirect = message.to != .broadcast
        if isDirect, withoutKey.contains(message.to) {
            mesh.world.after { done(Delivery(first: .noKey, receiverAfter: nil)) }
            return
        }
        mesh.transmit(message) { [self] receivers in
            let wait = receiverDelay
            if isDirect, receivers.contains(message.to), wait == 0 {
                done(Delivery(first: .received, receiverAfter: 0))
            } else if isDirect, receivers.contains(message.to) {
                done(Delivery(first: .heard, receiverAfter: wait))
            } else if !receivers.isEmpty || mesh.relays > 0 {
                done(Delivery(first: .heard, receiverAfter: nil))
            } else {
                done(Delivery(first: .unconfirmed, receiverAfter: nil))
            }
        }
    }
}

/// Hears what the test says while the microphone is on. What is said before waits for it, to keep tests simple.
final class FakeEar {
    private let world: World
    var tell: (NodeEvent) -> Void = { _ in }
    private var speech: [HeardSpeech] = []
    private var guess: String?
    var failures = 0
    var isModelMissing = false
    private var isListening = false
    /// How many microphones are on. More than one would be a mistake.
    private(set) var microphones = 0

    init(world: World) {
        self.world = world
    }

    func say(_ text: String) {
        speech.append(.final(text))
        world.after { [self] in hearWhatWaits() }
    }

    func begin(_ text: String) {
        speech.append(.partial(text))
        world.after { [self] in hearWhatWaits() }
    }

    func listen(microphoneWanted: Bool) {
        XCTAssertFalse(isListening, "asked to listen twice")
        world.after { [self] in
            if failures > 0 {
                failures -= 1
                tell(.listeningEnded(.failed))
            } else if isModelMissing {
                tell(.listeningEnded(.modelMissing))
            } else {
                isListening = true
                wantMicrophone(microphoneWanted)
            }
        }
    }

    func wantMicrophone(_ isWanted: Bool) {
        XCTAssertTrue(isListening, "the microphone is asked for before anybody listens")
        world.after { [self] in
            guard isWanted != (microphones > 0) else {
                return
            }
            if isWanted {
                microphones += 1
                guess = nil
                tell(.microphone(isOn: true))
                hearWhatWaits()
            } else {
                microphones -= 1
                tell(.microphone(isOn: false))
                // As the real one does: what was begun is completed when the microphone goes off.
                if let guess {
                    tell(.heard(.final(guess)))
                }
                guess = nil
            }
        }
    }

    private func hearWhatWaits() {
        while microphones > 0, !speech.isEmpty {
            let heard = speech.removeFirst()
            if case .partial(let text) = heard {
                guess = text
            } else {
                guess = nil
            }
            tell(.heard(heard))
        }
    }
}

/// Takes `millisPerMessage` for a message, or until ``release()`` if that is nil.
final class FakeMouth {
    struct Spoken {
        let at: Int64
        let text: String
        let voice: [Float]
    }

    struct NoRules: Error {}

    private let world: World
    private let millisPerMessage: Int64?
    var tell: (NodeEvent) -> Void = { _ in }
    private(set) var spoken: [Spoken] = []
    var failures = 0
    var preparationFailures = 0
    /// Another app has the loudspeaker.
    var isBlocked = false
    private(set) var attempts = 0
    private var isReleased = false
    private var waiting: [Int] = []
    private var stopped: Set<Int> = []
    /// The utterance that comes out of the loudspeaker. More than one at a time would be a mistake.
    private var current: Int?

    var texts: [String] {
        spoken.map(\.text)
    }

    init(world: World, millisPerMessage: Int64?) {
        self.world = world
        self.millisPerMessage = millisPerMessage
    }

    func prepare(_ message: String) throws -> String? {
        if preparationFailures > 0 {
            preparationFailures -= 1
            throw NoRules()
        }
        return message.contains { $0.isLetter || $0.isNumber } ? message : nil
    }

    func speak(utterance: Int, text: String, voice: VoiceProfile) {
        XCTAssertNil(current, "two messages are spoken at the same time")
        if failures > 0 {
            failures -= 1
            world.after { [self] in tell(.spoken(utterance: utterance, .failed)) }
            return
        }
        attempts += 1
        if isBlocked {
            world.after { [self] in tell(.spoken(utterance: utterance, .blocked)) }
            return
        }
        current = utterance
        spoken.append(Spoken(at: world.now, text: text, voice: voice.embedding()))
        if let millisPerMessage {
            world.after(millisPerMessage) { [self] in end(utterance) }
        } else if isReleased {
            world.after { [self] in end(utterance) }
        } else {
            waiting.append(utterance)
        }
    }

    func stop(utterance: Int) {
        XCTAssertEqual(utterance, current, "asked to stop what is not being spoken")
        stopped.insert(utterance)
        current = nil
    }

    /// Ends every message that is being spoken or will be.
    func release() {
        isReleased = true
        let ended = waiting
        waiting = []
        world.after { [self] in ended.forEach(end) }
    }

    private func end(_ utterance: Int) {
        guard !stopped.contains(utterance) else {
            return
        }
        current = nil
        // A call in the middle of it.
        tell(.spoken(utterance: utterance, isBlocked ? .blocked : .finished))
    }
}

/// A node with all that it needs, in virtual time.
final class Person {
    let id: NodeId
    let radio: FakeRadio
    let ear: FakeEar
    let mouth: FakeMouth
    let node: VoiceNode
    private let world: World
    private var wake = 0
    /// Everything that the node asked for, in order.
    private(set) var effects: [NodeEffect] = []

    init(
        _ mesh: FakeMesh,
        _ id: NodeId,
        voice: VoiceProfile? = nil,
        sharing: Sharing = .nobody,
        neutral: VoiceProfile,
        canSpeak: Bool = true,
        canListen: Bool = true,
        millisPerMessage: Int64? = 1_000,
        handsFree: Bool = true
    ) {
        world = mesh.world
        self.id = id
        radio = FakeRadio(node: id, mesh: mesh)
        ear = FakeEar(world: world)
        let mouth = FakeMouth(world: world, millisPerMessage: millisPerMessage)
        self.mouth = mouth
        var dice = Dice(UInt64(id.raw))
        node = VoiceNode(
            neutralVoice: neutral,
            canListen: canListen,
            prepare: canSpeak ? { try mouth.prepare($0) } : nil,
            jitter: { $0.lowerBound + dice.roll($0.upperBound - $0.lowerBound + 1) }
        )
        radio.tell = { [unowned self] in tell($0) }
        ear.tell = { [unowned self] in tell($0) }
        mouth.tell = { [unowned self] in tell($0) }
        mesh.people.append(self)
        // Most tests are about what happens to speech, and none of them should need a finger on a button.
        tell(.handsFree(handsFree))
        world.after { [self] in
            tell(.radio(radio.state))
            tell(.sharedVoice(SharedVoice(profile: voice, sharing: sharing)))
        }
    }

    func share(_ shared: SharedVoice) {
        world.after { [self] in tell(.sharedVoice(shared)) }
    }

    /// Hands an event to the node at once, and does what the node asks for.
    func tell(_ event: NodeEvent) {
        for effect in node.handle(event, nowMillis: world.now) {
            effects.append(effect)
            switch effect {
            case .sendText(let id, let text, let to):
                radio.sendText(id: id, text: text, to: to)
            case .sendControl(let to, let packet):
                radio.sendControl(to: to, packet: packet)
            case .listen(let microphoneWanted):
                ear.listen(microphoneWanted: microphoneWanted)
            case .wantMicrophone(let isWanted):
                ear.wantMicrophone(isWanted)
            case .speak(let utterance, let text, let voice):
                mouth.speak(utterance: utterance, text: text, voice: voice)
            case .stopSpeaking(let utterance):
                mouth.stop(utterance: utterance)
            }
        }
        wake += 1
        guard let time = node.wakeAt else {
            return
        }
        XCTAssertGreaterThan(time, world.now, "a node that wants to be woken now would never rest")
        let number = wake
        world.at(time) { [self] in
            if number == wake {
                tell(.wake)
            }
        }
    }

    func hear(_ text: String, from: NodeId = bobId, isDirect: Bool = false) {
        radio.hear(.text(from: from, text: text, isDirect: isDirect))
    }

    func hear(_ packet: ControlPacket, from: NodeId) {
        radio.hear(.control(from: from, to: id, payload: packet.bytes))
    }
}
