import LoRaVoiceProtocol
import LoRaVoiceRadio

/// The radio and the node as one machine: all of a LoRa-Voice app that needs neither Bluetooth, nor a microphone,
/// nor a loudspeaker, nor a screen.
///
/// It is used like its two parts, ``MeshClient`` and ``VoiceNode``: whoever runs it hands in what happens, one
/// event after the other, with the time, carries out the effects that come back in their order, and hands in
/// ``Event/wake`` when the time of ``wakeAt`` has come. It is not thread safe. Times are milliseconds on a
/// monotonic clock that must not go backwards.
public final class Station {
    public enum Event: Equatable, Sendable {
        // MARK: The connection to the radio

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

        // MARK: The user

        /// What the user shares of their voice. Nothing, until this says otherwise.
        case sharedVoice(SharedVoice)

        /// The user holds the button to talk, or lets it go.
        case talking(Bool)

        case handsFree(Bool)

        /// The app is not in use, and nothing is to be heard of it.
        case paused(Bool)

        /// Whom the user talks to: one node, or everyone on the channel.
        case talkTo(NodeId?)

        /// A message that the user typed.
        case send(String)

        case speakAgain(id: Int)

        // MARK: The ear

        case microphone(isOn: Bool)

        case heard(HeardSpeech)

        case listeningEnded(ListeningEnd)

        // MARK: The mouth

        case spoken(utterance: Int, SpeechResult)

        /// The phone has what it needs to speak, or no longer. It has it until this says otherwise.
        case mouth(isReady: Bool)

        // MARK: Time

        /// The time of ``Station/wakeAt`` has come.
        case wake
    }

    public enum Effect: Equatable, Sendable {
        // MARK: For the connection to the radio

        /// Write this message to the radio.
        case toRadio([UInt8])

        /// Drop the connection and set it up again: the radio does not answer as it should.
        case restartLink

        /// Drop the connection and leave it at that. ``Station/radio`` says why.
        case closeLink

        // MARK: For the ear

        /// Begin to listen, with the microphone on or off. It ends with ``Event/listeningEnded(_:)`` only.
        case listen(microphoneWanted: Bool)

        case wantMicrophone(Bool)

        // MARK: For the mouth

        /// Speak this, and report with ``Event/spoken(utterance:_:)`` how it went.
        case speak(utterance: Int, text: String, voice: VoiceProfile)

        /// Stop at once. No report is wanted for this utterance any more.
        case stopSpeaking(utterance: Int)
    }

    private enum Step {
        case client(MeshClient.Event)
        case node(NodeEvent)
        /// A message for the node, which learns the state of the radio as it is when the message has its turn.
        case received(MeshMessage)
    }

    private let client: MeshClient
    private let node: VoiceNode
    private var effects: [Effect] = []
    /// What is still to be done for the event at hand. One part finishes before the other has its turn, so that
    /// what each of them asks for stays in its order.
    private var steps: [Step] = []
    /// The state of the radio as the node knows it.
    private var toldState = RadioState.disconnected

    /// - Parameters:
    ///   - neutralVoice: the voice for senders whose own is not known.
    ///   - canListen: false on a phone without a microphone or without the permission to use it.
    ///   - prepare: gives the text that will be spoken for a message, or nil if there is nothing to say in it, and
    ///     fails if it cannot tell. Nil on a phone that cannot speak.
    ///   - jitter: a random number in the range, for the delay of a request (section 4.2 of the specification).
    ///   - firstPacketId: where to begin counting packets. It has to differ from one run to the next.
    public init(
        neutralVoice: VoiceProfile,
        canListen: Bool,
        prepare: ((String) throws -> String?)?,
        jitter: @escaping (ClosedRange<Int64>) -> Int64 = { Int64.random(in: $0) },
        firstPacketId: UInt32 = .random(in: 1...UInt32.max)
    ) {
        client = MeshClient(firstPacketId: firstPacketId)
        node = VoiceNode(neutralVoice: neutralVoice, canListen: canListen, prepare: prepare, jitter: jitter)
    }

    // MARK: - What there is to show

    public var radio: RadioState {
        client.state
    }

    /// The other nodes that the radio knows of. What they say about themselves is untrusted.
    public var nodes: [NodeId: RadioNode] {
        client.nodes
    }

    /// The channel to send and receive on.
    ///
    /// - Precondition: between 0 and ``MeshClient/maxChannelIndex``.
    public var channel: Int {
        get { client.channel }
        set { client.channel = newValue }
    }

    public var canListen: Bool {
        node.canListen
    }

    public var canSpeak: Bool {
        node.canSpeak
    }

    public var messages: [ChatMessage] {
        node.messages
    }

    public var sound: SoundState {
        node.sound
    }

    public var talk: TalkState {
        node.talk
    }

    public var voices: [NodeId: KnownVoice] {
        node.voices
    }

    public var target: NodeId? {
        node.target
    }

    /// When to hand in ``Event/wake`` if nothing else happens before, or nil if nothing waits for its time.
    public var wakeAt: Int64? {
        [client.wakeAt, node.wakeAt].compactMap { $0 }.min()
    }

    // MARK: - What happens

    /// Takes in what happened and returns what is to be done about it, in this order.
    public func handle(_ event: Event, nowMillis now: Int64) -> [Effect] {
        effects = []
        switch event {
        case .connect: steps.append(.client(.connect))
        case .linkUp: steps.append(.client(.linkUp))
        case .linkDown: steps.append(.client(.linkDown))
        case .linkFailed: steps.append(.client(.linkFailed))
        case .disconnect: steps.append(.client(.disconnect))
        case .fromRadio(let bytes): steps.append(.client(.fromRadio(bytes)))
        case .sharedVoice(let shared): steps.append(.node(.sharedVoice(shared)))
        case .talking(let isHeld): steps.append(.node(.talking(isHeld)))
        case .handsFree(let isOn): steps.append(.node(.handsFree(isOn)))
        case .paused(let isPaused): steps.append(.node(.paused(isPaused)))
        case .talkTo(let target): steps.append(.node(.talkTo(target)))
        case .send(let text): steps.append(.node(.send(text)))
        case .speakAgain(let id): steps.append(.node(.speakAgain(id: id)))
        case .microphone(let isOn): steps.append(.node(.microphone(isOn: isOn)))
        case .heard(let speech): steps.append(.node(.heard(speech)))
        case .listeningEnded(let end): steps.append(.node(.listeningEnded(end)))
        case .spoken(let utterance, let result): steps.append(.node(.spoken(utterance: utterance, result)))
        case .mouth(let isReady): steps.append(.node(.mouth(isReady: isReady)))
        case .wake: break
        }
        run(now)
        // Each of the two knows its next time only as of when it last had its turn, so whichever is due gets one.
        while true {
            if let time = client.wakeAt, time <= now {
                steps.append(.client(.wake))
            } else if let time = node.wakeAt, time <= now {
                steps.append(.node(.wake))
            } else {
                break
            }
            run(now)
        }
        return effects
    }

    private func run(_ now: Int64) {
        while !steps.isEmpty {
            switch steps.removeFirst() {
            case .client(let event):
                let asked = client.handle(event, nowMillis: now)
                // The node hears of the connection before it hears what came over it.
                if client.state != toldState {
                    toldState = client.state
                    steps.append(.node(.radio(client.state)))
                }
                asked.forEach(carryOut)
            case .node(let event):
                node.handle(event, nowMillis: now).forEach(carryOut)
            case .received(let message):
                node.handle(.received(message, radio: client.state), nowMillis: now).forEach(carryOut)
            }
        }
    }

    private func carryOut(_ effect: MeshClient.Effect) {
        switch effect {
        case .toRadio(let bytes): effects.append(.toRadio(bytes))
        case .restartLink: effects.append(.restartLink)
        case .closeLink: effects.append(.closeLink)
        case .received(let message): steps.append(.received(message))
        case .textTaken(let id): steps.append(.node(.textTaken(id: id)))
        case .textRefused(let id): steps.append(.node(.textRefused(id: id)))
        case .delivery(let id, let outcome): steps.append(.node(.delivery(id: id, outcome)))
        case .receiverConfirmed(let id): steps.append(.node(.receiverConfirmed(id: id)))
        }
    }

    private func carryOut(_ effect: NodeEffect) {
        switch effect {
        case .sendText(let id, let text, let to): steps.append(.client(.sendText(id: id, text: text, to: to)))
        case .sendControl(let to, let packet): steps.append(.client(.sendControl(to: to, packet: packet)))
        case .listen(let isWanted): effects.append(.listen(microphoneWanted: isWanted))
        case .wantMicrophone(let isWanted): effects.append(.wantMicrophone(isWanted))
        case .speak(let utterance, let text, let voice):
            effects.append(.speak(utterance: utterance, text: text, voice: voice))
        case .stopSpeaking(let utterance): effects.append(.stopSpeaking(utterance: utterance))
        }
    }
}

/// What goes through a station is what people said, and their voices. Neither ends up in logs by accident: none
/// of the ways to print these shows more than their kind and size.
extension Station.Event: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public var description: String {
        switch self {
        case .connect: return "connect"
        case .linkUp: return "linkUp"
        case .linkDown: return "linkDown"
        case .linkFailed: return "linkFailed"
        case .disconnect: return "disconnect"
        case .fromRadio(let bytes): return "fromRadio(\(bytes.count) bytes)"
        case .sharedVoice(let shared): return "sharedVoice(\(shared.profile == nil ? "none" : "one"))"
        case .talking(let isHeld): return "talking(\(isHeld))"
        case .handsFree(let isOn): return "handsFree(\(isOn))"
        case .paused(let isPaused): return "paused(\(isPaused))"
        case .talkTo(let target): return "talkTo(\(target.map(String.init(describing:)) ?? "everyone"))"
        case .send(let text): return "send(\(text.utf8.count) bytes)"
        case .speakAgain(let id): return "speakAgain(id: \(id))"
        case .microphone(let isOn): return "microphone(isOn: \(isOn))"
        case .heard(.partial(let text)): return "heard(partial, \(text.utf8.count) bytes)"
        case .heard(.final(let text)): return "heard(final, \(text.utf8.count) bytes)"
        case .listeningEnded(let end): return "listeningEnded(\(end))"
        case .spoken(let utterance, let result): return "spoken(utterance: \(utterance), \(result))"
        case .mouth(let isReady): return "mouth(isReady: \(isReady))"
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

extension Station.Effect: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public var description: String {
        switch self {
        case .toRadio(let bytes): return "toRadio(\(bytes.count) bytes)"
        case .restartLink: return "restartLink"
        case .closeLink: return "closeLink"
        case .listen(let isWanted): return "listen(microphoneWanted: \(isWanted))"
        case .wantMicrophone(let isWanted): return "wantMicrophone(\(isWanted))"
        case .speak(let utterance, let text, _): return "speak(utterance: \(utterance), \(text.utf8.count) bytes)"
        case .stopSpeaking(let utterance): return "stopSpeaking(utterance: \(utterance))"
        }
    }

    public var debugDescription: String {
        description
    }

    public var customMirror: Mirror {
        Mirror(self, children: [])
    }
}
