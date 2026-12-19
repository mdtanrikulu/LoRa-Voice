import LoRaVoiceNode
import LoRaVoiceProtocol
@testable import LoRaVoiceRadio
import XCTest

/// The radio client and the node together, with radios that speak Meshtastic's messages.
final class StationTests: XCTestCase {
    private let world = World()
    private lazy var air = FakeAir(world: world)
    private let annsVoice = testVoice(1)

    private func connected(_ posts: Post...) {
        posts.forEach { $0.connect() }
        world.advance(by: 2_000)
        for post in posts {
            XCTAssertEqual(post.station.radio.localNode, post.id)
        }
    }

    func testAStationConnectsToItsRadioAndKnowsWhoElseIsThere() {
        let ann = Post(air, annId, name: "Ann")
        _ = Post(air, bobId, name: "Bob")
        XCTAssertEqual(ann.station.radio, .disconnected)
        XCTAssertNil(ann.station.wakeAt)
        ann.connect()
        XCTAssertEqual(ann.station.radio, .connecting)
        world.advance(by: 2_000)
        XCTAssertEqual(
            ann.station.radio,
            .connected(
                localNode: annId,
                channels: [
                    RadioChannel(index: 0, name: nil, isPrimary: true),
                    RadioChannel(index: 1, name: "friends", isPrimary: false),
                ]
            )
        )
        XCTAssertEqual(ann.station.nodes, [bobId: RadioNode(id: bobId, name: "Bob", hops: 0, hasKey: true)])
        XCTAssertTrue(ann.station.canListen)
        XCTAssertTrue(ann.station.canSpeak)
        // It listens from then on, and tells the radio every half minute that it is there.
        XCTAssertEqual(ann.ear.microphones, 1)
        XCTAssertNotNil(ann.station.wakeAt)
    }

    func testWhatOneSaysIsSpokenOnTheOtherSide() {
        let ann = Post(air, annId, name: "Ann")
        let bob = Post(air, bobId, name: "Bob")
        connected(ann, bob)
        ann.ear.say("hello over the hills")
        world.advance(by: 30_000)

        XCTAssertEqual(bob.mouth.texts, ["hello over the hills"])
        XCTAssertEqual(bob.mouth.spoken.single?.voice, testVoice(0).embedding())
        let received = bob.station.messages.single
        XCTAssertEqual(received?.from, annId)
        XCTAssertEqual(received?.text, "hello over the hills")
        XCTAssertEqual(received?.isDirect, false)
        XCTAssertEqual(received?.voice, .neutral)
        // Bob's radio passed it on, which Ann's radio heard.
        let sent = ann.station.messages.single
        XCTAssertNil(sent?.from)
        XCTAssertEqual(sent?.delivery, .heard)
        XCTAssertTrue(ann.mouth.texts.isEmpty)
    }

    func testAVoiceTravelsOnRequestAndIsUsedFromThenOn() {
        let ann = Post(air, annId, name: "Ann", voice: annsVoice, sharing: .everyone)
        let bob = Post(air, bobId, name: "Bob")
        connected(ann, bob)
        ann.ear.say("one")
        world.advance(by: 60_000)
        ann.ear.say("two")
        world.advance(by: 60_000)

        XCTAssertEqual(bob.mouth.texts, ["one", "two"])
        XCTAssertEqual(bob.station.voices[annId]?.profile, annsVoice)
        XCTAssertEqual(bob.mouth.spoken.last?.voice, annsVoice.embedding())
        XCTAssertEqual(bob.station.messages.last?.voice, .theirs)
        // Asked for once, and sent once.
        let control = air.sent.filter { $0.packet.decoded?.port == MeshWire.Port.privateApp }
        XCTAssertEqual(control.map(\.packet.from), [bobId.raw, annId.raw])
        XCTAssertEqual(control.map { $0.packet.decoded?.payload.count }, [12, 112])
        // Nobody asked Bob for his voice, who shares none.
        XCTAssertTrue(ann.station.voices.isEmpty)
    }

    func testWhoDoesNotShareTheirVoiceIsSpokenWithTheNeutralOne() {
        let ann = Post(air, annId, name: "Ann", voice: annsVoice, sharing: .nobody)
        let bob = Post(air, bobId, name: "Bob")
        connected(ann, bob)
        ann.ear.say("one")
        world.advance(by: 60_000)
        XCTAssertEqual(bob.mouth.spoken.single?.voice, testVoice(0).embedding())
        XCTAssertTrue(bob.station.voices.isEmpty)
        XCTAssertFalse(air.sent.contains { $0.packet.decoded?.payload.count == 112 })
    }

    func testWhatIsSaidToOneNodeIsHeardByThatNodeAlone() {
        let ann = Post(air, annId, name: "Ann")
        let bob = Post(air, bobId, name: "Bob")
        let carol = Post(air, carolId, name: "Carol")
        connected(ann, bob, carol)
        ann.tell(.talkTo(bobId))
        XCTAssertEqual(ann.station.target, bobId)
        ann.ear.say("just between us")
        world.advance(by: 1_500)
        // Carol's radio passed it on before Bob's confirmed it.
        XCTAssertEqual(ann.station.messages.single?.delivery, .heard)
        world.advance(by: 30_000)

        XCTAssertEqual(bob.mouth.texts, ["just between us"])
        XCTAssertEqual(bob.station.messages.single?.isDirect, true)
        XCTAssertTrue(carol.station.messages.isEmpty)
        XCTAssertTrue(carol.mouth.texts.isEmpty)
        XCTAssertEqual(ann.station.messages.single?.to, bobId)
        XCTAssertEqual(ann.station.messages.single?.delivery, .received)
        XCTAssertEqual(air.texts.single?.packet.to, bobId.raw)
    }

    func testAMessageThatItsReceiverCannotReadIsToldSo() {
        let ann = Post(air, annId, name: "Ann")
        let bob = Post(air, bobId, name: "Bob")
        // Bob's radio has not learned the key of Ann's, so it cannot read what Ann's encrypts for it.
        bob.device.withoutKeyOf = [annId.raw]
        connected(ann, bob)
        XCTAssertEqual(bob.station.nodes[annId]?.hasKey, false)
        ann.tell(.talkTo(bobId))
        ann.tell(.send("can you read this"))
        world.advance(by: 30_000)
        XCTAssertEqual(ann.station.messages.single?.delivery, .noKey)
        XCTAssertTrue(bob.station.messages.isEmpty)
        XCTAssertTrue(bob.mouth.texts.isEmpty)
    }

    func testAMessageThatNobodyHearsIsNotConfirmed() {
        let ann = Post(air, annId, name: "Ann")
        let bob = Post(air, bobId, name: "Bob")
        connected(ann, bob)
        air.isLost = { _, _ in true }
        ann.tell(.send("anybody"))
        XCTAssertEqual(ann.station.messages.single?.delivery, .sending)
        world.advance(by: 60_000)
        XCTAssertEqual(ann.station.messages.single?.delivery, .notConfirmed)
        XCTAssertTrue(bob.station.messages.isEmpty)
    }

    func testTextsGoOnTheAirOneAfterTheOtherWithAPauseBetweenThem() {
        let ann = Post(air, annId, name: "Ann")
        let bob = Post(air, bobId, name: "Bob")
        connected(ann, bob)
        ["one", "two", "three"].forEach { ann.tell(.send($0)) }
        world.advance(by: 60_000)
        XCTAssertEqual(air.texts.map { $0.packet.decoded?.payload }, ["one", "two", "three"].map { Array($0.utf8) })
        XCTAssertEqual(air.texts[1].at - air.texts[0].at, MeshClient.textInterval)
        XCTAssertEqual(air.texts[2].at - air.texts[1].at, MeshClient.textInterval)
        XCTAssertEqual(bob.station.messages.map(\.text), ["one", "two", "three"])
        XCTAssertEqual(ann.station.messages.map(\.delivery), [.heard, .heard, .heard])
    }

    func testWhatArrivesWhileThePhoneIsAwayIsSpokenWhenItIsBack() {
        let ann = Post(air, annId, name: "Ann")
        let bob = Post(air, bobId, name: "Bob")
        connected(ann, bob)
        ann.tell(.send("before"))
        world.advance(by: 30_000)

        bob.loseLink()
        XCTAssertEqual(bob.station.radio, .reconnecting)
        ann.tell(.send("are you there"))
        ann.tell(.send("still there"))
        world.advance(by: 30_000)
        XCTAssertEqual(bob.mouth.texts, ["before"])
        // Without a radio, what Bob writes goes nowhere, and he is told so.
        bob.tell(.send("hello"))
        XCTAssertEqual(bob.station.messages.last?.delivery, .notSent)

        bob.linkUp()
        world.advance(by: 30_000)
        XCTAssertEqual(bob.station.radio.localNode, bobId)
        // In the order in which they arrived.
        XCTAssertEqual(bob.mouth.texts, ["before", "are you there", "still there"])
        XCTAssertEqual(bob.station.messages.map(\.text), ["before", "hello", "are you there", "still there"])
    }

    func testATextThatWasUnderWayWhenTheRadioWasLostIsNotConfirmed() {
        let ann = Post(air, annId, name: "Ann")
        let bob = Post(air, bobId, name: "Bob")
        connected(ann, bob)
        ann.tell(.send("one"))
        ann.tell(.send("two"))
        world.advance(by: 500)
        ann.loseLink()
        XCTAssertEqual(ann.station.messages.map(\.delivery), [.notConfirmed, .notSent])
        // It arrived all the same, which Ann cannot know.
        world.advance(by: 30_000)
        XCTAssertEqual(bob.mouth.texts, ["one"])
        XCTAssertEqual(ann.station.messages.map(\.delivery), [.notConfirmed, .notSent])
    }

    func testARadioWithFirmwareThatIsTooOldIsLetGo() {
        let ann = Post(air, annId, name: "Ann")
        ann.device.firmware = "2.3.14.abc"
        ann.connect()
        world.advance(by: 2_000)
        XCTAssertEqual(ann.station.radio, .failed(.firmwareTooOld))
        XCTAssertEqual(ann.effects.filter { $0 == .closeLink }.count, 1)
        XCTAssertFalse(ann.isLinked)
        ann.tell(.send("hello"))
        XCTAssertEqual(ann.station.messages.single?.delivery, .notSent)
    }

    func testARadioThatStopsAnsweringIsConnectedAnew() {
        let ann = Post(air, annId, name: "Ann")
        _ = Post(air, bobId, name: "Bob")
        // The radio says nothing at first.
        let silent = ann.device.toPhone
        ann.tell(.connect)
        ann.linkUp()
        ann.device.toPhone = silent
        world.advance(by: MeshClient.handshakeSilence + 400)
        XCTAssertEqual(ann.effects.filter { $0 == .restartLink }.count, 1)
        XCTAssertEqual(ann.station.radio, .connecting)
        // The second connection works.
        world.advance(by: 2_000)
        XCTAssertEqual(ann.station.radio.localNode, annId)
    }

    func testAVoiceThatSomebodySendsInTheNameOfAnotherIsNotTaken() {
        let ann = Post(air, annId, name: "Ann")
        let bob = Post(air, bobId, name: "Bob", voice: testVoice(2), sharing: .everyone)
        connected(ann, bob)
        // Ann's radio has Bob's key, so what comes from him is encrypted for her alone. This is not.
        var forged = MeshWire.MeshPacket()
        forged.from = bobId.raw
        forged.to = annId.raw
        forged.id = 0xBAD
        forged.decoded = MeshWire.Data(port: MeshWire.Port.privateApp, payload: testVoice(9).bytes)
        ann.device.send(.packet(forged))
        world.advance(by: 30_000)
        XCTAssertTrue(ann.station.voices.isEmpty)

        // What Bob himself sends when asked is taken.
        bob.tell(.send("it is me"))
        world.advance(by: 60_000)
        XCTAssertEqual(ann.station.voices[bobId]?.profile, testVoice(2))
    }

    func testWhatTheUserDoesReachesTheNode() {
        let ann = Post(air, annId, name: "Ann")
        let bob = Post(air, bobId, name: "Bob")
        connected(ann, bob)
        XCTAssertEqual(bob.station.talk, TalkState(isHeld: false, isHandsFree: true))
        bob.tell(.handsFree(false))
        world.advance(by: 100)
        XCTAssertEqual(bob.station.talk, TalkState())
        XCTAssertEqual(bob.ear.microphones, 0)
        bob.tell(.talking(true))
        world.advance(by: 100)
        XCTAssertEqual(bob.station.talk, TalkState(isHeld: true))
        XCTAssertEqual(bob.ear.microphones, 1)
        bob.tell(.talking(false))
        bob.tell(.handsFree(true))
        world.advance(by: 100)
        XCTAssertEqual(bob.ear.microphones, 1)

        // While the app is not in use it neither listens nor speaks.
        bob.tell(.paused(true))
        world.advance(by: 100)
        XCTAssertEqual(bob.ear.microphones, 0)
        ann.tell(.send("are you there"))
        world.advance(by: 60_000)
        XCTAssertTrue(bob.mouth.texts.isEmpty)
        bob.tell(.paused(false))
        world.advance(by: 30_000)
        XCTAssertEqual(bob.mouth.texts, ["are you there"])
        bob.tell(.speakAgain(id: bob.station.messages[0].id))
        world.advance(by: 30_000)
        XCTAssertEqual(bob.mouth.texts, ["are you there", "are you there"])
    }

    func testHoldingTheButtonCutsOffWhatIsBeingSpoken() {
        let ann = Post(air, annId, name: "Ann")
        let bob = Post(air, bobId, name: "Bob")
        connected(ann, bob)
        bob.tell(.handsFree(false))
        ann.tell(.send("a long story"))
        var waited = 0
        while bob.mouth.texts.isEmpty, waited < 600 {
            world.advance(by: 100)
            waited += 1
        }
        XCTAssertEqual(bob.mouth.texts, ["a long story"])
        let before = bob.effects.count
        bob.tell(.talking(true))
        // The mouth is silent before the microphone is on.
        XCTAssertEqual(bob.effects.dropFirst(before).first, .stopSpeaking(utterance: 1))
        world.advance(by: 100)
        XCTAssertEqual(bob.ear.microphones, 1)
    }

    func testTheUserLetsGoOfTheRadioOrCannotReachIt() {
        let ann = Post(air, annId, name: "Ann")
        _ = Post(air, bobId, name: "Bob")
        connected(ann)
        let before = ann.effects.count
        ann.tell(.disconnect)
        XCTAssertEqual(Array(ann.effects.dropFirst(before)), [.closeLink])
        XCTAssertEqual(ann.station.radio, .disconnected)
        XCTAssertTrue(ann.station.nodes.isEmpty)

        // Bluetooth is switched off, for example.
        ann.connect()
        world.advance(by: 2_000)
        ann.tell(.linkFailed)
        XCTAssertEqual(ann.station.radio, .failed(.unreachable))
        ann.tell(.send("hello"))
        XCTAssertEqual(ann.station.messages.single?.delivery, .notSent)
    }

    func testAnotherRadioIsAnotherNodeThatKnowsNoVoices() {
        let ann = Post(air, annId, name: "Ann")
        let bob = Post(air, bobId, name: "Bob", voice: testVoice(2), sharing: .everyone)
        connected(ann, bob)
        bob.tell(.send("it is me"))
        world.advance(by: 60_000)
        XCTAssertEqual(ann.station.voices[bobId]?.profile, testVoice(2))

        ann.choose(FakeDevice(number: carolId.raw, name: "Ann's other radio", air: air))
        world.advance(by: 2_000)
        XCTAssertEqual(ann.station.radio.localNode, carolId)
        XCTAssertTrue(ann.station.voices.isEmpty)
        XCTAssertEqual(ann.station.nodes.keys.sorted { $0.raw < $1.raw }, [annId, bobId])
        // What was said stays on the screen.
        XCTAssertEqual(ann.station.messages.map(\.text), ["it is me"])
    }

    func testAnEarWithoutItsModelIsShown() {
        let ann = Post(air, annId, name: "Ann")
        ann.ear.isModelMissing = true
        world.advance(by: 1_000)
        XCTAssertEqual(ann.station.sound.problem, .hearingModelMissing)
        XCTAssertEqual(ann.ear.microphones, 0)
    }

    // MARK: Without anything around it

    /// A station with a radio that is played by hand.
    private final class Bare {
        let station = Station(
            neutralVoice: testVoice(0),
            canListen: false,
            prepare: { $0 },
            jitter: { $0.lowerBound },
            firstPacketId: 1
        )
        var now: Int64 = 0

        @discardableResult
        func tell(_ event: Station.Event) -> [Station.Effect] {
            station.handle(event, nowMillis: now)
        }

        @discardableResult
        func feed(_ message: MeshWire.FromRadio) -> [Station.Effect] {
            tell(.fromRadio(message.bytes))
        }

        func connect() {
            tell(.connect)
            tell(.linkUp)
            feed(.myInfo(nodeNumber: annId.raw))
            feed(.configComplete(69420))
            for _ in 0..<2 {
                now += MeshClient.settleTime
                tell(.wake)
            }
            feed(.configComplete(69421))
            XCTAssertEqual(station.radio.localNode, annId)
        }

        func text(_ text: String, from: NodeId) -> MeshWire.FromRadio {
            var packet = MeshWire.MeshPacket()
            packet.from = from.raw
            packet.to = MeshWire.broadcast
            packet.id = 77
            packet.decoded = MeshWire.Data(port: MeshWire.Port.textMessage, payload: Array(text.utf8))
            return .packet(packet)
        }
    }

    func testWhatTheUserWritesGoesToTheRadioOrIsRefusedAtOnce() {
        let bare = Bare()
        XCTAssertEqual(bare.tell(.send("nobody there")), [])
        XCTAssertEqual(bare.station.messages.single?.delivery, .notSent)

        bare.connect()
        let effects = bare.tell(.send("hello"))
        guard case .toRadio(let bytes)? = effects.single, case .packet(let packet)? = MeshWire.ToRadio.parse(bytes) else {
            return XCTFail("\(effects)")
        }
        XCTAssertEqual(packet.decoded?.payload, Array("hello".utf8))
        XCTAssertEqual(packet.to, MeshWire.broadcast)
        XCTAssertEqual(bare.station.messages.last?.delivery, .sending)

        bare.station.channel = 1
        bare.now += MeshClient.textInterval
        guard case .toRadio(let next)? = bare.tell(.send("friends")).single,
              case .packet(let onOne)? = MeshWire.ToRadio.parse(next)
        else {
            return XCTFail("nothing was written")
        }
        XCTAssertEqual(onOne.channel, 1)
        XCTAssertEqual(bare.station.channel, 1)
    }

    func testBothPartsAreWokenAndWhicheverIsDueGetsItsTurn() {
        // How long a message of somebody new waits for their voice, found by waking the station whenever it asks.
        let first = Bare()
        first.connect()
        first.feed(first.text("hello", from: bobId))
        var spokeAt: Int64?
        var heartbeats = 0
        while spokeAt == nil, let wake = first.station.wakeAt, wake < 120_000 {
            XCTAssertGreaterThan(wake, first.now)
            first.now = wake
            for effect in first.tell(.wake) {
                if case .speak = effect {
                    spokeAt = wake
                } else if case .toRadio(let bytes) = effect, case .heartbeat? = MeshWire.ToRadio.parse(bytes) {
                    heartbeats += 1
                }
            }
        }
        // The time of the node, with no heartbeat of the radio client before it.
        XCTAssertEqual(spokeAt, 200 + VoiceNode.firstMessageHold)
        XCTAssertEqual(heartbeats, 0)

        // The same again, but at that moment the radio says something that has nothing to do with it.
        let second = Bare()
        second.connect()
        second.feed(second.text("hello", from: bobId))
        while let wake = second.station.wakeAt, wake < spokeAt! {
            second.now = wake
            second.tell(.wake)
        }
        second.now = spokeAt!
        let effects = second.feed(.queueStatus(MeshWire.QueueStatus(result: 0, packetId: 0)))
        XCTAssertTrue(effects.contains { if case .speak = $0 { return true } else { return false } }, "\(effects)")
        XCTAssertGreaterThan(second.station.wakeAt ?? .max, second.now)

        // And the radio client has its times too, when the node has none.
        second.tell(.spoken(utterance: 1, .finished))
        var later = 0
        while later < 3, let wake = second.station.wakeAt {
            second.now = wake
            for effect in second.tell(.wake) {
                if case .toRadio(let bytes) = effect, case .heartbeat? = MeshWire.ToRadio.parse(bytes) {
                    later += 1
                }
            }
        }
        XCTAssertEqual(later, 3)
    }

    func testTheNodeHearsOfTheConnectionBeforeItHearsWhatCameOverIt() {
        // A message that waited in the radio arrives while the radio still tells about itself.
        let bare = Bare()
        bare.tell(.connect)
        bare.tell(.linkUp)
        bare.feed(.myInfo(nodeNumber: annId.raw))
        bare.feed(bare.text("early", from: bobId))
        bare.feed(.configComplete(69420))
        for _ in 0..<2 {
            bare.now += MeshClient.settleTime
            bare.tell(.wake)
        }
        XCTAssertTrue(bare.station.messages.isEmpty)
        bare.feed(.configComplete(69421))
        XCTAssertEqual(bare.station.messages.single?.text, "early")
        XCTAssertEqual(bare.station.messages.single?.from, bobId)
    }

    func testNeitherWordsNorVoicesNorBytesCanBePrintedByAccident() {
        let voice = testVoice(3)
        let secret = "meet me at the old bridge"
        let values: [Any] = [
            Station.Event.send(secret),
            Station.Event.heard(.final(secret)),
            Station.Event.heard(.partial(secret)),
            Station.Event.fromRadio(Array(secret.utf8)),
            Station.Event.fromRadio(voice.bytes),
            Station.Event.sharedVoice(SharedVoice(profile: voice, sharing: .everyone)),
            Station.Effect.toRadio(Array(secret.utf8)),
            Station.Effect.toRadio(voice.bytes),
            Station.Effect.speak(utterance: 1, text: secret, voice: voice),
        ]
        let traces = [
            secret, "109, 101, 101, 116", "76, 86, 2, 1",
            voice.levels().prefix(4).map(String.init).joined(separator: ", "),
        ]
        for value in values {
            var dumped = ""
            dump(value, to: &dumped)
            for printed in ["\(value)", String(describing: value), String(reflecting: value), dumped] {
                for trace in traces {
                    XCTAssertFalse(printed.contains(trace), "\(printed) shows \(trace)")
                }
            }
        }
        XCTAssertEqual("\(Station.Event.send(secret))", "send(25 bytes)")
        XCTAssertEqual("\(Station.Effect.speak(utterance: 4, text: secret, voice: voice))", "speak(utterance: 4, 25 bytes)")
        XCTAssertEqual("\(Station.Event.talkTo(bobId))", "talkTo(!11111111)")
    }
}
