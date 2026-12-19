import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceRadio
import XCTest

/// What the node has to get right because events drive it, which the Kotlin node leaves to coroutines.
final class NodeMachineTests: XCTestCase {
    private var world = World()
    private lazy var mesh = FakeMesh(world: world)
    private let neutral = testVoice(0)
    private let connected = RadioState.connected(localNode: annId, channels: [])

    private func person(
        _ id: NodeId,
        voice: VoiceProfile? = nil,
        sharing: Sharing = .nobody,
        millisPerMessage: Int64? = 1_000,
        handsFree: Bool = true
    ) -> Person {
        Person(
            mesh,
            id,
            voice: voice,
            sharing: sharing,
            neutral: neutral,
            millisPerMessage: millisPerMessage,
            handsFree: handsFree
        )
    }

    /// A node without ear and mouth, and nobody who carries out what it asks for.
    private func bareNode() -> VoiceNode {
        VoiceNode(neutralVoice: neutral, canListen: false, prepare: nil)
    }

    func testTheNumbersAreThoseOfTheKotlinNode() {
        XCTAssertEqual(VoiceNode.firstMessageHold, 10_000)
        XCTAssertEqual(VoiceNode.maxUnspoken, 20)
        XCTAssertEqual(VoiceNode.maxMessages, 200)
        XCTAssertEqual(VoiceNode.maxSenders, 1_024)
        XCTAssertEqual(VoiceNode.retryListening, 5_000)
        XCTAssertEqual(VoiceNode.retrySpeaking, 5_000)
        XCTAssertEqual(VoiceNode.maxDelay, 300_000)
        XCTAssertEqual(VoiceNode.receiverWait, 300_000)
        XCTAssertEqual(VoiceNode.userPause, 2_000)
    }

    func testOnlyTheLatestMessagesAreKept() {
        let node = bareNode()
        for number in 1...250 {
            _ = node.handle(.send("message \(number)"), nowMillis: Int64(number))
        }
        XCTAssertEqual(node.messages.count, VoiceNode.maxMessages)
        XCTAssertEqual(node.messages.first?.text, "message 51")
        XCTAssertEqual(node.messages.last?.id, 250)
    }

    func testNothingIsSentAndNothingWaitsWithoutACause() {
        let me = person(annId, voice: testVoice(1), sharing: .everyone)
        world.settle()
        world.advance(by: 86_400_000)
        XCTAssertTrue(mesh.sent.isEmpty)
        XCTAssertEqual(me.effects, [.listen(microphoneWanted: true)])
        XCTAssertNil(me.node.wakeAt)
    }

    func testTextsAreHandedToTheRadioOneAtATime() {
        let node = bareNode()
        XCTAssertEqual(node.handle(.radio(connected), nowMillis: 0), [])
        XCTAssertEqual(node.handle(.send("one"), nowMillis: 0), [.sendText(id: 1, text: "one", to: nil)])
        XCTAssertEqual(node.handle(.send("two"), nowMillis: 10), [])
        XCTAssertEqual(node.handle(.talkTo(bobId), nowMillis: 20), [])
        XCTAssertEqual(node.handle(.send("three"), nowMillis: 30), [])
        // News of another text, or of none, does not let the next one out.
        XCTAssertEqual(node.handle(.textTaken(id: 2), nowMillis: 40), [])
        XCTAssertEqual(node.handle(.delivery(id: 1, .heard), nowMillis: 50), [])
        XCTAssertEqual(node.handle(.textTaken(id: 1), nowMillis: 2_500), [.sendText(id: 2, text: "two", to: nil)])
        XCTAssertEqual(node.handle(.textRefused(id: 2), nowMillis: 2_600), [.sendText(id: 3, text: "three", to: bobId)])
        XCTAssertEqual(node.handle(.textTaken(id: 3), nowMillis: 5_000), [])
        XCTAssertEqual(node.messages.map(\.delivery), [.heard, .notSent, .sending])
        XCTAssertNil(node.wakeAt)
    }

    func testAMessageThatOvertakesTheNewsOfTheConnectionIsNotLost() {
        let node = bareNode()
        _ = node.handle(.radio(.connecting), nowMillis: 0)
        let early = MeshMessage.text(from: bobId, text: "early", isDirect: false)
        _ = node.handle(.received(early, radio: .connecting), nowMillis: 1)
        XCTAssertTrue(node.messages.isEmpty)
        _ = node.handle(.received(early, radio: connected), nowMillis: 2)
        XCTAssertEqual(node.messages.map(\.text), ["early"])
        // It knows its own number from then on.
        _ = node.handle(.received(.text(from: annId, text: "echo", isDirect: false), radio: connected), nowMillis: 3)
        XCTAssertEqual(node.messages.count, 1)
    }

    func testWhatTheReceiverSaidStands() {
        let node = bareNode()
        _ = node.handle(.radio(connected), nowMillis: 0)
        _ = node.handle(.talkTo(bobId), nowMillis: 0)
        _ = node.handle(.send("psst"), nowMillis: 0)
        _ = node.handle(.textTaken(id: 1), nowMillis: 100)
        _ = node.handle(.receiverConfirmed(id: 1), nowMillis: 200)
        XCTAssertEqual(node.messages.single?.delivery, .received)
        // Another node passes it on later, or the radio gives up waiting for more.
        _ = node.handle(.delivery(id: 1, .heard), nowMillis: 300)
        _ = node.handle(.delivery(id: 1, .unconfirmed), nowMillis: 400)
        XCTAssertEqual(node.messages.single?.delivery, .received)
    }

    func testTheWordOfTheReceiverCountsForFiveMinutesAndOnlyForAMessageToOneNode() {
        let ann = person(annId)
        _ = person(bobId)
        world.settle()
        ann.tell(.talkTo(bobId))
        ann.radio.receiverDelay = VoiceNode.receiverWait - 1
        ann.tell(.send("slow"))
        world.advance(by: 1_000 + VoiceNode.receiverWait)
        XCTAssertEqual(ann.node.messages.single?.delivery, .received)

        ann.radio.receiverDelay = VoiceNode.receiverWait
        ann.tell(.send("too slow"))
        world.advance(by: VoiceNode.receiverWait * 2)
        XCTAssertEqual(ann.node.messages.last?.delivery, .heard)

        // Nobody can confirm a message to everyone as its receiver.
        ann.tell(.talkTo(nil))
        ann.tell(.send("all"))
        world.advance(by: 5_000)
        ann.tell(.receiverConfirmed(id: 3))
        XCTAssertEqual(ann.node.messages.last?.delivery, .heard)
    }

    func testWhatACutOffMessageReportsLaterIsIgnored() throws {
        let me = person(annId, millisPerMessage: 5_000, handsFree: false)
        world.settle()
        me.hear("one")
        me.hear("two")
        world.advance(by: 11_000)
        guard case .speak(let utterance, "one", neutral)? = me.effects.last else {
            return XCTFail("the first message should be being spoken, and not \(String(describing: me.effects.last))")
        }

        me.tell(.talking(true))
        // The loudspeaker goes quiet before the microphone goes on: the phone cannot listen while it speaks.
        XCTAssertEqual(me.effects.suffix(2), [.stopSpeaking(utterance: utterance), .wantMicrophone(true)])
        for late in [SpeechResult.failed, .blocked, .finished] {
            me.tell(.spoken(utterance: utterance, late))
        }
        XCTAssertNil(me.node.sound.problem)
        XCTAssertFalse(me.node.sound.isBlocked)
        XCTAssertFalse(me.node.messages.contains(where: \.isUnspoken))

        // Nor does it count for the message that is spoken after it.
        me.tell(.talking(false))
        world.settle()
        let two = me.node.messages.last
        XCTAssertEqual(me.node.sound.speaking, two?.id)
        me.tell(.spoken(utterance: utterance, .failed))
        XCTAssertEqual(me.node.sound.speaking, two?.id)
        XCTAssertNil(me.node.sound.problem)
        world.advance(by: 10_000)
        XCTAssertEqual(me.mouth.texts, ["one", "two"])
        XCTAssertNil(me.node.sound.speaking)
        XCTAssertFalse(me.node.messages.contains(where: \.isUnspoken))
    }

    func testAMessageThatWasNotSpokenCanStillBeAskedFor() throws {
        let me = person(annId)
        world.settle()
        me.mouth.preparationFailures = 1
        me.hear("one")
        world.advance(by: 11_000)
        let one = try XCTUnwrap(me.node.messages.single)
        XCTAssertTrue(one.isUnspoken)
        me.tell(.speakAgain(id: one.id))
        world.advance(by: 2_000)
        XCTAssertEqual(me.mouth.texts, ["one"])
        XCTAssertEqual(me.node.messages.single?.isUnspoken, false)
    }

    func testAMessageWaitsForAPauseOfTheUserAndNotLonger() {
        let me = person(annId)
        world.settle()
        me.hear("one")
        world.advance(by: 12_000)
        XCTAssertEqual(me.mouth.texts, ["one"])
        // The user begins to say something and then says nothing more. Nothing else happens that could remind
        // the node of the message that waits.
        me.ear.begin("so")
        world.settle()
        me.hear("two")
        world.advance(by: VoiceNode.userPause)
        XCTAssertEqual(me.mouth.texts, ["one"])
        world.settle()
        XCTAssertEqual(me.mouth.texts, ["one", "two"])
        XCTAssertEqual(me.mouth.spoken.last?.at, 12_000 + VoiceNode.userPause)
    }

    func testAnotherRadioIsAnotherNode() {
        let me = person(annId)
        world.settle()
        me.hear("hi")
        world.settle()
        me.hear(.voiceProfile(testVoice(2)), from: bobId)
        me.hear("hello", from: carolId)
        world.settle()
        XCTAssertEqual(Array(me.node.voices.keys), [bobId])
        XCTAssertNotNil(me.node.wakeAt)

        // The user connects the phone to a radio with another number before the request for Carol's voice is due.
        me.radio.state = .connected(localNode: NodeId(0x0B0B_0B0B), channels: [])
        world.advance(by: 60_000)
        XCTAssertTrue(me.node.voices.isEmpty)
        XCTAssertTrue(mesh.sent.isEmpty)
        // What was heard before is still spoken, in the neutral voice now.
        XCTAssertEqual(me.mouth.texts, ["hi", "hello"])
        XCTAssertEqual(me.mouth.spoken.last?.voice, neutral.embedding())
    }

    func testAReconnectionKeepsWhatIsKnown() {
        let me = person(annId)
        world.settle()
        me.hear("hi")
        world.settle()
        me.hear(.voiceProfile(testVoice(2)), from: bobId)
        world.advance(by: 5_000)
        me.radio.state = .reconnecting
        me.radio.state = .connected(localNode: annId, channels: [])
        world.settle()
        XCTAssertEqual(Array(me.node.voices.keys), [bobId])
        me.hear("again")
        world.advance(by: 5_000)
        XCTAssertEqual(me.mouth.spoken.map(\.voice), [testVoice(2).embedding(), testVoice(2).embedding()])
        XCTAssertTrue(mesh.sent.isEmpty)
    }

    func testWhatTheEarReportsWhileNobodyListensIsIgnored() {
        let me = person(annId)
        me.ear.failures = 1
        world.settle()
        XCTAssertEqual(me.node.sound.problem, .listeningFailed)
        me.tell(.microphone(isOn: true))
        me.tell(.heard(.partial("gho")))
        me.tell(.heard(.final("ghost")))
        me.tell(.listeningEnded(.modelMissing))
        XCTAssertFalse(me.node.sound.isListening)
        XCTAssertNil(me.node.sound.heard)
        XCTAssertTrue(me.node.messages.isEmpty)
        XCTAssertEqual(me.node.sound.problem, .listeningFailed)
        // It is asked to listen again once, five seconds after the failure.
        world.advance(by: VoiceNode.retryListening + 1)
        XCTAssertEqual(me.effects.filter { $0 == .listen(microphoneWanted: true) }.count, 2)
    }

    func testNeitherVoicesNorWhatWasReceivedCanBePrintedByAccident() {
        let voice = testVoice(3)
        let secret = "meet me at the old bridge"
        let values: [Any] = [
            NodeEvent.received(.control(from: bobId, to: annId, payload: voice.bytes), radio: connected),
            NodeEvent.received(.text(from: bobId, text: secret, isDirect: true), radio: connected),
            NodeEvent.sharedVoice(SharedVoice(profile: voice, sharing: .everyone)),
            NodeEffect.sendControl(to: bobId, packet: .voiceProfile(voice)),
            NodeEffect.speak(utterance: 1, text: "hello", voice: voice),
            KnownVoice(profile: voice, since: 1),
            MeshMessage.control(from: bobId, to: annId, payload: voice.bytes),
        ]
        // The first bytes of every voice packet, and its first values, as a list would show them.
        let traces = ["76, 86, 2, 1", voice.levels().prefix(4).map(String.init).joined(separator: ", "), secret]
        for value in values {
            var dumped = ""
            dump(value, to: &dumped)
            for printed in ["\(value)", String(describing: value), String(reflecting: value), dumped] {
                for trace in traces {
                    XCTAssertFalse(printed.contains(trace), "\(printed) shows \(trace)")
                }
            }
        }
        XCTAssertEqual(
            "\(MeshMessage.text(from: bobId, text: secret, isDirect: true))",
            "text of 25 bytes from !11111111, to this node alone"
        )
    }
}
