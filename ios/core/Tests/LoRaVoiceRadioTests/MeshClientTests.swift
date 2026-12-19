import LoRaVoiceProtocol
@testable import LoRaVoiceRadio
import XCTest

/// A client and the time, with a radio whose answers the test chooses from the fixtures.
private final class Link {
    typealias Effect = MeshClient.Effect

    static let config = [
        "my-info", "own-node", "metadata", "channel-primary", "channel-secondary", "channel-disabled",
        "config-device", "module-config", "config-complete",
    ]
    static let nodes = ["my-info", "own-node", "other-node", "repeater-node", "ignored-node", "bare-node", "nodes-complete"]

    let client: MeshClient
    private(set) var now: Int64 = 1_000
    /// What the client wrote to the radio, in order.
    private(set) var written: [MeshWire.ToRadio] = []
    /// Everything else that the client asked for, in order.
    private(set) var news: [Effect] = []

    init(firstPacketId: UInt32 = 0x1234_5678) {
        client = MeshClient(firstPacketId: firstPacketId)
    }

    @discardableResult
    func tell(_ event: MeshClient.Event, file: StaticString = #filePath, line: UInt = #line) -> [Effect] {
        let effects = client.handle(event, nowMillis: now)
        for effect in effects {
            if case .toRadio(let bytes) = effect {
                guard let message = MeshWire.ToRadio.parse(bytes) else {
                    XCTFail("the client wrote what is no message", file: file, line: line)
                    continue
                }
                written.append(message)
            } else {
                news.append(effect)
            }
        }
        if let wake = client.wakeAt {
            XCTAssertGreaterThan(wake, now, "a client that wants to be woken now would never rest", file: file, line: line)
        }
        return effects
    }

    /// Hands in messages of the radio by their names in the fixtures.
    func feed(_ names: [String], file: StaticString = #filePath, line: UInt = #line) {
        for name in names {
            tell(.fromRadio(Fixtures.all.frame(name, file: file, line: line)), file: file, line: line)
        }
    }

    func feed(_ message: MeshWire.FromRadio) {
        tell(.fromRadio(message.bytes))
    }

    /// Lets time pass and wakes the client whenever it asked for it.
    func advance(by delay: Int64) {
        let end = now + delay
        while let wake = client.wakeAt, wake <= end {
            now = wake
            tell(.wake)
        }
        now = end
    }

    /// Lets time pass without waking the client.
    func skip(_ delay: Int64) {
        now += delay
    }

    /// Goes through the whole handshake.
    func connect(config: [String] = Link.config, nodes: [String] = Link.nodes) {
        tell(.connect)
        tell(.linkUp)
        feed(config)
        advance(by: 2 * MeshClient.settleTime)
        feed(nodes)
    }

    /// Forgets what was written and reported so far.
    func clear() {
        written = []
        news = []
    }

    /// The packets that the client wrote since the last ``clear()``.
    var packets: [MeshWire.MeshPacket] {
        written.compactMap { message in
            if case .packet(let packet) = message {
                return packet
            }
            return nil
        }
    }
}

final class MeshClientTests: XCTestCase {
    private let annId = NodeId(ann)
    private let bobId = NodeId(bob)
    private let carolId = NodeId(carol)
    private let fixtures = Fixtures.all

    private func routing(_ reason: UInt32, from: UInt32, for id: UInt32) -> MeshWire.FromRadio {
        .packet(packet(from: from, to: ann, port: MeshWire.Port.routing, payload: MeshWire.Routing.error(reason).bytes, requestId: id, id: 99))
    }

    // MARK: Connecting

    func testTheNumbersAreThoseThatRadiosAndTheAndroidAppGoBy() {
        XCTAssertEqual(MeshClient.textInterval, 2_500)
        XCTAssertEqual(MeshClient.ackTimeout, 30_000)
        XCTAssertEqual(MeshClient.receiverWait, 300_000)
        XCTAssertEqual(MeshClient.handshakeSilence, 30_000)
        XCTAssertEqual(MeshClient.handshakeLimit, 600_000)
        XCTAssertEqual(MeshClient.settleTime, 100)
        XCTAssertEqual(MeshClient.heartbeatInterval, 30_000)
        XCTAssertEqual(MeshClient.maxHeldPackets, 64)
        XCTAssertEqual(MeshClient.maxChannelIndex, 7)
    }

    func testTheRadioIsAskedForItsConfigurationAndThenForItsNodes() {
        let link = Link()
        XCTAssertEqual(link.client.state, .disconnected)
        link.tell(.connect)
        XCTAssertEqual(link.client.state, .connecting)
        XCTAssertNil(link.client.wakeAt)

        XCTAssertEqual(link.tell(.linkUp), [.toRadio(fixtures.toRadio["want-config"]!)])
        link.feed(Link.config)
        XCTAssertEqual(link.written, [.wantConfig(69420)])
        XCTAssertEqual(link.client.state, .connecting)

        // The radio needs a moment on each side of the heartbeat between the two halves.
        XCTAssertEqual(link.client.wakeAt, link.now + 100)
        link.advance(by: 99)
        XCTAssertEqual(link.written.count, 1)
        link.advance(by: 1)
        XCTAssertEqual(link.written, [.wantConfig(69420), .heartbeat(nonce: 2)])
        link.advance(by: 100)
        XCTAssertEqual(link.written, [.wantConfig(69420), .heartbeat(nonce: 2), .wantConfig(69421)])

        // Only the answer to the second question ends it.
        link.feed(Link.nodes.dropLast() + ["config-complete"])
        XCTAssertEqual(link.client.state, .connecting)
        link.feed(["nodes-complete"])
        XCTAssertEqual(
            link.client.state,
            .connected(
                localNode: annId,
                channels: [
                    RadioChannel(index: 0, name: nil, isPrimary: true),
                    RadioChannel(index: 1, name: "friends", isPrimary: false),
                ]
            )
        )
        XCTAssertEqual(link.news, [])
        XCTAssertEqual(link.written.count, 3)
    }

    func testTheNodesOfTheRadioAreShownWithoutItselfAndWithoutThoseItIgnores() {
        let link = Link()
        link.connect()
        XCTAssertEqual(
            link.client.nodes,
            [
                bobId: RadioNode(id: bobId, name: "Bob", lastHeard: 1_800_000_123, hops: 0, hasKey: true),
                // A name of blanks is none, and this one says that nobody reads what it receives.
                carolId: RadioNode(id: carolId, name: nil, hops: 3, takesMessages: false),
                NodeId(0x4444_4444): RadioNode(id: NodeId(0x4444_4444), name: nil),
            ]
        )
    }

    func testARadioOfALicensedAmateurIsMarked() {
        let link = Link()
        link.connect(nodes: ["my-info", "licensed-node", "nodes-complete"])
        guard case .connected(_, _, let isLicensed) = link.client.state else {
            return XCTFail("\(link.client.state)")
        }
        XCTAssertTrue(isLicensed)
        // The radio tells when that changes.
        link.feed(["own-node"])
        XCTAssertEqual(link.client.state.localNode, annId)
        guard case .connected(_, _, false) = link.client.state else {
            return XCTFail("\(link.client.state)")
        }
    }

    func testFirmwareThatIsTooOldEndsTheConnectionForGood() {
        let link = Link()
        link.tell(.connect)
        link.tell(.linkUp)
        link.feed(["my-info", "own-node"])
        XCTAssertEqual(link.tell(.fromRadio(fixtures.frame("old-metadata"))), [.closeLink])
        XCTAssertEqual(link.client.state, .failed(.firmwareTooOld))
        XCTAssertNil(link.client.wakeAt)

        // Nothing brings it back but the user.
        link.feed(Link.config)
        link.tell(.linkDown)
        XCTAssertEqual(link.tell(.linkUp), [])
        XCTAssertEqual(link.client.state, .failed(.firmwareTooOld))
        link.tell(.connect)
        XCTAssertEqual(link.client.state, .connecting)

        XCTAssertTrue(MeshClient.isTooOld("2.3.14"))
        XCTAssertTrue(MeshClient.isTooOld("1.9.99.abc"))
        XCTAssertFalse(MeshClient.isTooOld("2.3.15.0"))
        XCTAssertFalse(MeshClient.isTooOld("2.10.0"))
        XCTAssertFalse(MeshClient.isTooOld("3.0.0.deadbeef"))
        // A version that cannot be read is not an old one.
        XCTAssertFalse(MeshClient.isTooOld(""))
        XCTAssertFalse(MeshClient.isTooOld("two.three"))
    }

    func testARadioThatFallsSilentWhileItTellsAboutItselfIsTriedAgain() {
        let link = Link()
        link.tell(.connect)
        link.tell(.linkUp)
        link.feed(["my-info"])
        link.advance(by: MeshClient.handshakeSilence - 1)
        XCTAssertEqual(link.news, [])
        // Every message counts as a sign of life.
        link.feed(["own-node"])
        link.advance(by: MeshClient.handshakeSilence - 1)
        XCTAssertEqual(link.news, [])
        link.advance(by: 1)
        XCTAssertEqual(link.news, [.restartLink])
        XCTAssertEqual(link.client.state, .connecting)
        XCTAssertNil(link.client.wakeAt)

        // What still arrives over the old connection is of no interest.
        link.feed(Link.config)
        XCTAssertEqual(link.written, [.wantConfig(69420)])
        link.tell(.linkDown)
        link.tell(.linkUp)
        XCTAssertEqual(link.written, [.wantConfig(69420), .wantConfig(69420)])
    }

    func testARadioThatNeverFinishesIsTriedAgain() {
        let link = Link()
        link.tell(.connect)
        link.tell(.linkUp)
        link.feed(Link.config)
        link.advance(by: 200)
        // It goes on sending nodes, one every ten seconds, without ever saying that these were all.
        var elapsed: Int64 = 200
        while elapsed + 10_000 < MeshClient.handshakeLimit {
            link.feed(["bare-node"])
            link.advance(by: 10_000)
            elapsed += 10_000
        }
        XCTAssertEqual(link.news, [])
        link.advance(by: MeshClient.handshakeLimit - elapsed - 1)
        XCTAssertEqual(link.news, [])
        link.advance(by: 1)
        XCTAssertEqual(link.news, [.restartLink])
    }

    func testARadioThatDoesNotSayWhoItIsIsTriedAgain() {
        let link = Link()
        link.connect(config: ["metadata", "config-complete"], nodes: ["other-node", "nodes-complete"])
        XCTAssertEqual(link.news, [.restartLink])
        XCTAssertEqual(link.client.state, .connecting)
    }

    func testWhatArrivesBeforeTheRadioWasAskedIsOfAnEarlierConnection() {
        let link = Link()
        link.tell(.connect)
        link.feed(Link.config + Link.nodes + ["text-broadcast", "old-metadata"])
        XCTAssertEqual(link.client.state, .connecting)
        XCTAssertTrue(link.client.nodes.isEmpty)
        XCTAssertTrue(link.written.isEmpty)
        XCTAssertTrue(link.news.isEmpty)
        // And the answer to the second question does not count for the first.
        link.tell(.linkUp)
        link.feed(["my-info", "own-node", "nodes-complete"])
        link.advance(by: 1_000)
        XCTAssertEqual(link.client.state, .connecting)
        XCTAssertEqual(link.written, [.wantConfig(69420)])
    }

    func testPacketsThatArriveWhileTheRadioTellsAboutItselfAreNotLost() {
        let link = Link()
        link.tell(.connect)
        link.tell(.linkUp)
        link.feed(["text-direct"] + Link.config)
        link.advance(by: 200)
        link.feed(["text-broadcast"] + Link.nodes.dropLast())
        XCTAssertEqual(link.news, [])
        link.feed(["nodes-complete"])
        XCTAssertEqual(
            link.news,
            [
                .received(.text(from: bobId, text: "psst", isDirect: true)),
                .received(.text(from: bobId, text: "hello über die Berge", isDirect: false)),
            ]
        )
    }

    func testOnlyTheNewestPacketsWaitForTheEndOfTheHandshake() {
        let link = Link()
        link.tell(.connect)
        link.tell(.linkUp)
        for number in 0..<100 {
            link.feed(.packet(packet(from: bob, to: MeshWire.broadcast, port: 1, payload: Array("\(number)".utf8), id: UInt32(number + 1))))
        }
        link.feed(Link.config)
        link.advance(by: 200)
        link.feed(Link.nodes)
        XCTAssertEqual(link.news.count, MeshClient.maxHeldPackets)
        XCTAssertEqual(link.news.first, .received(.text(from: bobId, text: "36", isDirect: false)))
        XCTAssertEqual(link.news.last, .received(.text(from: bobId, text: "99", isDirect: false)))
    }

    func testALostConnectionIsSetUpAgainFromTheBeginning() {
        let link = Link()
        link.connect()
        link.clear()
        link.tell(.linkDown)
        XCTAssertEqual(link.client.state, .reconnecting)
        XCTAssertNil(link.client.wakeAt)
        link.tell(.linkUp)
        XCTAssertEqual(link.written, [.wantConfig(69420)])
        XCTAssertTrue(link.client.nodes.isEmpty)
        link.feed(Link.config)
        link.advance(by: 200)
        link.feed(Link.nodes)
        XCTAssertEqual(link.client.state.localNode, annId)
        XCTAssertEqual(link.client.nodes.count, 3)
        // The numbers of heartbeats go on, since the radio drops a message that repeats the one before.
        XCTAssertEqual(link.written, [.wantConfig(69420), .heartbeat(nonce: 3), .wantConfig(69421)])

        // A radio that starts again says so, and is asked again over the same connection.
        link.clear()
        link.feed(["rebooted"])
        XCTAssertEqual(link.client.state, .reconnecting)
        XCTAssertEqual(link.written, [.wantConfig(69420)])

        // A connection that comes back without news of its end is a new one all the same.
        link.connect()
        link.clear()
        link.tell(.linkUp)
        XCTAssertEqual(link.client.state, .reconnecting)
        XCTAssertEqual(link.written, [.wantConfig(69420)])
    }

    func testTheUserEndsOrLosesTheConnection() {
        let link = Link()
        link.connect()
        XCTAssertEqual(link.tell(.disconnect), [.closeLink])
        XCTAssertEqual(link.client.state, .disconnected)
        XCTAssertTrue(link.client.nodes.isEmpty)
        XCTAssertNil(link.client.wakeAt)
        XCTAssertEqual(link.tell(.disconnect), [])
        XCTAssertEqual(link.tell(.linkUp), [])
        XCTAssertEqual(link.tell(.linkDown), [])
        XCTAssertEqual(link.client.state, .disconnected)

        link.connect()
        XCTAssertEqual(link.tell(.linkFailed), [])
        XCTAssertEqual(link.client.state, .failed(.unreachable))
        XCTAssertEqual(link.tell(.linkDown), [])
        XCTAssertEqual(link.client.state, .failed(.unreachable))
    }

    func testTheRadioHearsFromThePhoneEveryHalfMinute() {
        let link = Link()
        link.connect()
        link.clear()
        link.advance(by: MeshClient.heartbeatInterval - 1)
        XCTAssertEqual(link.written, [])
        link.advance(by: 1)
        link.feed(["heartbeat-answer"])
        link.advance(by: 2 * MeshClient.heartbeatInterval)
        XCTAssertEqual(link.written, [.heartbeat(nonce: 3), .heartbeat(nonce: 4), .heartbeat(nonce: 5)])
        XCTAssertEqual(link.news, [])
        // Not while there is no connection.
        link.tell(.linkDown)
        link.advance(by: 10 * MeshClient.heartbeatInterval)
        XCTAssertEqual(link.written.count, 3)
    }

    // MARK: Receiving

    func testWhatIsForThisNodeOnItsChannelIsReceived() {
        let link = Link()
        link.connect()
        link.clear()
        link.feed(["text-broadcast", "text-direct", "text-on-channel-1", "reaction", "undecrypted", "log", "queue-accepted"])
        XCTAssertEqual(
            link.news,
            [
                .received(.text(from: bobId, text: "hello über die Berge", isDirect: false)),
                .received(.text(from: bobId, text: "psst", isDirect: true)),
            ]
        )

        link.clear()
        link.client.channel = 1
        link.feed(["text-broadcast", "text-direct", "text-on-channel-1"])
        XCTAssertEqual(
            link.news,
            [
                // What is encrypted for this node alone comes as channel 0, whichever channel is in use.
                .received(.text(from: bobId, text: "psst", isDirect: true)),
                .received(.text(from: bobId, text: "friends only", isDirect: false)),
            ]
        )
    }

    func testWhatIsForAnotherNodeOrIsNoTextIsLeftOut() {
        let link = Link()
        link.connect()
        link.clear()
        let text = Array("hi".utf8)
        link.feed(.packet(packet(from: bob, to: carol, port: 1, payload: text, id: 1)))
        link.feed(.packet(packet(from: 0, to: MeshWire.broadcast, port: 1, payload: text, id: 2)))
        link.feed(.packet(packet(from: MeshWire.broadcast, to: ann, port: 1, payload: text, id: 3)))
        link.feed(.packet(packet(from: bob, to: MeshWire.broadcast, port: 1, payload: [0xC3, 0x28], id: 4)))
        link.feed(.packet(packet(from: bob, to: MeshWire.broadcast, port: 67, payload: text, id: 5)))
        link.tell(.fromRadio([0x12, 0x05, 0x01]))
        XCTAssertEqual(link.news, [])
        link.feed(.packet(packet(from: bob, to: MeshWire.broadcast, port: 1, payload: text, id: 6)))
        XCTAssertEqual(link.news, [.received(.text(from: bobId, text: "hi", isDirect: false))])
    }

    func testAControlPacketInTheOpenIsLeftOutIfItsSenderWouldHaveEncryptedIt() {
        let link = Link()
        link.connect()
        link.clear()
        // The radio knows the key of Bob, so a packet of his without that encryption is not his.
        link.feed(["control", "control-in-the-open"])
        XCTAssertEqual(link.news, [.received(.control(from: bobId, to: annId, payload: profileRequest))])

        // It knows no key of Carol, who may be on older firmware.
        link.clear()
        link.feed(.packet(packet(from: carol, to: ann, port: MeshWire.Port.privateApp, payload: profileRequest, id: 7)))
        XCTAssertEqual(link.news, [.received(.control(from: carolId, to: annId, payload: profileRequest))])
    }

    func testWhatIsHeardOfANodeIsNoted() {
        let link = Link()
        link.connect()
        // Bob is heard over one other radio. Carol tells her name and her key, and no longer says that nobody
        // reads what she receives: what a node says about itself replaces what it said before.
        link.feed(["text-broadcast", "node-info-packet"])
        XCTAssertEqual(
            link.client.nodes[bobId],
            RadioNode(id: bobId, name: "Bob", lastHeard: 1_800_000_200, hops: 1, hasKey: true)
        )
        XCTAssertEqual(
            link.client.nodes[carolId],
            RadioNode(id: carolId, name: "Carol", lastHeard: 1_800_000_300, hops: 2, hasKey: true)
        )

        // A packet of older firmware does not say with how many hops it began, which tells nothing. One of
        // newer firmware that began with none was heard directly.
        link.feed(["text-on-channel-1"])
        XCTAssertEqual(link.client.nodes[bobId]?.hops, 1)
        link.feed(["text-heard-directly"])
        XCTAssertEqual(
            link.client.nodes[bobId],
            RadioNode(id: bobId, name: "Bob", lastHeard: 1_800_000_400, hops: 0, hasKey: true)
        )

        // Somebody else says that they are Bob, with another key. The radio keeps the first, and so does this.
        let impostor = MeshWire.User(longName: "Bob the second", publicKey: annsKey)
        link.feed(.packet(packet(from: bob, to: MeshWire.broadcast, port: MeshWire.Port.nodeInfo, payload: impostor.bytes, id: 8)))
        XCTAssertEqual(link.client.nodes[bobId]?.name, "Bob")
        // Nor does a node become nameless by saying nothing.
        link.feed(.packet(packet(from: bob, to: MeshWire.broadcast, port: MeshWire.Port.nodeInfo, payload: [], id: 9)))
        XCTAssertEqual(link.client.nodes[bobId]?.name, "Bob")
        // Also one without a key, whose name could be replaced.
        let eve = MeshWire.User(longName: "Eve")
        link.feed(.packet(packet(from: 0x6666_6666, to: MeshWire.broadcast, port: MeshWire.Port.nodeInfo, payload: eve.bytes, id: 11)))
        link.feed(.packet(packet(from: 0x6666_6666, to: MeshWire.broadcast, port: MeshWire.Port.nodeInfo, payload: [], id: 12)))
        XCTAssertEqual(link.client.nodes[NodeId(0x6666_6666)]?.name, "Eve")
        // A node that the radio hears for the first time is new to the list.
        link.feed(.packet(packet(from: 0x5555_5555, to: MeshWire.broadcast, port: 1, payload: [0x68], id: 10, rxTime: 7)))
        XCTAssertEqual(link.client.nodes[NodeId(0x5555_5555)], RadioNode(id: NodeId(0x5555_5555), name: nil, lastHeard: 7))
        XCTAssertEqual(link.client.nodes.count, 5)
    }

    func testNobodyOnTheMeshCanChangeWhatTheRadioSaysAboutItself() {
        // The radio of a licensed amateur, which encrypts nothing and has no key of its own.
        let link = Link()
        link.connect(nodes: ["my-info", "licensed-node", "nodes-complete"])
        let before = link.client.state
        // A packet that claims to come from this radio and says that it is an ordinary one, so that the user
        // would believe that what they say to one person is encrypted.
        let forged = MeshWire.User(longName: "Ann")
        let claim = packet(from: ann, to: MeshWire.broadcast, port: MeshWire.Port.nodeInfo, payload: forged.bytes, id: 13)
        link.feed(.packet(claim))
        XCTAssertEqual(link.client.state, before)
        XCTAssertNil(link.client.nodes[annId])
    }

    // MARK: Sending

    func testATextGoesOutAsMeshtasticWouldWriteIt() {
        let link = Link()
        link.connect()
        XCTAssertEqual(
            link.tell(.sendText(id: 1, text: "hello", to: nil)),
            [.toRadio(fixtures.toRadio["text-to-everyone"]!), .textTaken(id: 1)]
        )

        // With the number of hops that the radio is set to, on the channel in use, for one node.
        let other = Link(firstPacketId: 0x1234_5679)
        other.connect(config: Link.config.dropLast() + ["config-lora", "config-complete"])
        other.client.channel = 1
        XCTAssertEqual(
            other.tell(.sendText(id: 1, text: "nur für dich", to: bobId)),
            [.toRadio(fixtures.toRadio["text-to-one"]!), .textTaken(id: 1)]
        )
    }

    func testARadioSetToNoHopsOrTooManyGetsTheUsualThree() {
        let link = Link()
        link.connect(config: Link.config.dropLast() + ["config-lora", "config-complete"])
        link.tell(.sendText(id: 1, text: "a", to: nil))
        for limit in [UInt32(0), 8] {
            link.feed(.config(hopLimit: limit))
            link.advance(by: MeshClient.textInterval)
            link.tell(.sendText(id: 2, text: "b", to: nil))
        }
        link.feed(.config(hopLimit: 7))
        // Other parts of the configuration say nothing about hops.
        link.feed(["config-device"])
        link.advance(by: MeshClient.textInterval)
        link.tell(.sendText(id: 3, text: "c", to: nil))
        XCTAssertEqual(link.packets.map(\.hopLimit), [5, 3, 3, 7])
    }

    func testAControlPacketGoesOutAtOnceAndNothingIsToldAboutIt() {
        let link = Link(firstPacketId: 0x1234_567A)
        link.connect()
        let request = ControlPacket.profileRequest(ProfileRequest(modelId: 1, knownProfileId: 0))
        XCTAssertEqual(link.tell(.sendControl(to: bobId, packet: request)), [.toRadio(fixtures.toRadio["control"]!)])
        link.clear()
        link.feed(.queueStatus(MeshWire.QueueStatus(result: 39, packetId: 0x1234_567A)))
        link.feed(routing(5, from: ann, for: 0x1234_567A))
        link.advance(by: MeshClient.receiverWait)
        XCTAssertEqual(link.news, [])
        // Without a connection it goes nowhere, which counts as sent and unanswered.
        link.tell(.linkDown)
        XCTAssertEqual(link.tell(.sendControl(to: bobId, packet: request)), [])
    }

    func testTextsGoOutInOrderAndTwoAndAHalfSecondsApart() {
        let link = Link()
        link.connect()
        link.clear()
        link.tell(.sendText(id: 1, text: "one", to: nil))
        link.tell(.sendText(id: 2, text: "two", to: bobId))
        link.tell(.sendText(id: 3, text: "three", to: nil))
        XCTAssertEqual(link.news, [.textTaken(id: 1)])
        link.advance(by: MeshClient.textInterval - 1)
        XCTAssertEqual(link.news, [.textTaken(id: 1)])
        link.advance(by: 1)
        XCTAssertEqual(link.news, [.textTaken(id: 1), .textTaken(id: 2)])
        link.advance(by: MeshClient.textInterval)
        XCTAssertEqual(link.news, [.textTaken(id: 1), .textTaken(id: 2), .textTaken(id: 3)])
        XCTAssertEqual(link.packets.map(\.decoded?.payload), [Array("one".utf8), Array("two".utf8), Array("three".utf8)])
        XCTAssertEqual(link.packets.map(\.to), [MeshWire.broadcast, bob, MeshWire.broadcast])
        // Every packet has its own number, and asks to be confirmed.
        XCTAssertEqual(link.packets.map(\.id), [0x1234_5678, 0x1234_5679, 0x1234_567A])
        XCTAssertTrue(link.packets.allSatisfy(\.wantAck))

        // A while later nothing has to wait.
        link.advance(by: 60_000)
        link.clear()
        XCTAssertEqual(link.tell(.sendText(id: 4, text: "four", to: nil)).last, .textTaken(id: 4))
    }

    func testATextWithoutConnectionOrBeyondTheLimitIsRefused() {
        let link = Link()
        XCTAssertEqual(link.tell(.sendText(id: 1, text: "nobody there", to: nil)), [.textRefused(id: 1)])
        link.tell(.connect)
        link.tell(.linkUp)
        link.feed(Link.config)
        XCTAssertEqual(link.tell(.sendText(id: 2, text: "too early", to: nil)), [.textRefused(id: 2)])
        link.advance(by: 200)
        link.feed(Link.nodes)
        let long = String(repeating: "ä", count: 101)
        XCTAssertEqual(link.tell(.sendText(id: 3, text: long, to: nil)), [.textRefused(id: 3)])
        XCTAssertEqual(link.tell(.sendText(id: 4, text: String(long.dropLast()), to: nil)).last, .textTaken(id: 4))
    }

    func testTheNumbersOfPacketsNeverBecomeZero() {
        let link = Link(firstPacketId: .max)
        link.connect()
        link.tell(.sendText(id: 1, text: "a", to: nil))
        link.advance(by: MeshClient.textInterval)
        link.tell(.sendText(id: 2, text: "b", to: nil))
        XCTAssertEqual(link.packets.map(\.id), [.max, 1])
    }

    // MARK: What became of a text

    func testTheReceiverConfirmsATextForOneNode() {
        let link = Link()
        link.connect()
        link.tell(.sendText(id: 7, text: "psst", to: bobId))
        link.clear()
        link.feed(["queue-accepted"])
        XCTAssertEqual(link.news, [])
        link.feed(["ack-by-receiver"])
        XCTAssertEqual(link.news, [.delivery(id: 7, .received)])
        // What comes after that changes nothing.
        link.feed(["ack-by-receiver", "ack-by-own-radio", "nak-nobody-heard"])
        link.advance(by: MeshClient.receiverWait)
        XCTAssertEqual(link.news, [.delivery(id: 7, .received)])
    }

    func testATextThatOthersPassOnIsHeardUntilItsReceiverConfirmsIt() {
        for implicit in ["ack-by-own-radio", "ack-without-sender"] {
            let link = Link()
            link.connect()
            link.tell(.sendText(id: 7, text: "psst", to: bobId))
            link.clear()
            // The radio makes up a confirmation of its own when it hears another node pass a message on.
            link.feed([implicit])
            XCTAssertEqual(link.news, [.delivery(id: 7, .heard)], implicit)
            link.feed([implicit])
            link.advance(by: MeshClient.receiverWait - 1)
            XCTAssertEqual(link.news, [.delivery(id: 7, .heard)], implicit)
            link.feed(["ack-by-receiver"])
            XCTAssertEqual(link.news, [.delivery(id: 7, .heard), .receiverConfirmed(id: 7)], implicit)
        }
    }

    func testOnlyTheReceiverCanSayThatItHasTheText() {
        let link = Link()
        link.connect()
        link.tell(.sendText(id: 7, text: "psst", to: bobId))
        link.clear()
        // Carol confirms what was for Bob. She heard it, which says nothing about him.
        link.feed(routing(0, from: carol, for: 0x1234_5678))
        XCTAssertEqual(link.news, [.delivery(id: 7, .heard)])
        link.feed(routing(0, from: carol, for: 0x1234_5678))
        XCTAssertEqual(link.news, [.delivery(id: 7, .heard)])
        link.feed(routing(0, from: bob, for: 0x1234_5678))
        XCTAssertEqual(link.news, [.delivery(id: 7, .heard), .receiverConfirmed(id: 7)])
    }

    func testTheWordOfTheReceiverIsNotAwaitedForEver() {
        let link = Link()
        link.connect()
        // At a time at which nothing else wakes the client when the wait is over.
        link.advance(by: 7_000)
        link.tell(.sendText(id: 7, text: "psst", to: bobId))
        link.clear()
        link.feed(["ack-by-own-radio"])
        link.advance(by: MeshClient.receiverWait)
        link.feed(["ack-by-receiver"])
        XCTAssertEqual(link.news, [.delivery(id: 7, .heard)])
    }

    func testATextIsNotLeftWithoutNewsByAClientThatWasNotWoken() {
        let link = Link()
        link.connect()
        link.tell(.sendText(id: 7, text: "psst", to: bobId))
        link.clear()
        // Whoever runs the client slept through everything. The confirmation that comes then is too late.
        link.skip(MeshClient.receiverWait)
        link.feed(["ack-by-receiver"])
        XCTAssertEqual(link.news, [.delivery(id: 7, .unconfirmed)])
    }

    func testATextToEveryoneIsHeardWhenAnotherNodePassesItOn() {
        let link = Link()
        link.connect()
        link.tell(.sendText(id: 7, text: "hello", to: nil))
        link.clear()
        link.feed(["ack-by-own-radio"])
        XCTAssertEqual(link.news, [.delivery(id: 7, .heard)])
        // Nobody is the receiver of a message to everyone, whoever confirms it.
        link.feed(["ack-by-receiver", "nak-nobody-heard"])
        link.advance(by: MeshClient.receiverWait)
        XCTAssertEqual(link.news, [.delivery(id: 7, .heard)])

        // Any node that confirms it has heard it.
        link.clear()
        link.tell(.sendText(id: 8, text: "again", to: nil))
        link.feed(routing(0, from: carol, for: 0x1234_5679))
        XCTAssertEqual(link.news.last, .delivery(id: 8, .heard))
    }

    func testTheRadioTellsWhyATextDidNotArrive() {
        let reasons: [(String, DeliveryOutcome)] = [
            ("nak-nobody-heard", .unconfirmed),
            ("nak-unknown-key", .noKey),
            ("queue-refused", .noKey),
        ]
        for (name, outcome) in reasons {
            let link = Link()
            link.connect()
            link.tell(.sendText(id: 7, text: "psst", to: bobId))
            link.clear()
            link.feed([name])
            XCTAssertEqual(link.news, [.delivery(id: 7, outcome)], name)
            link.feed([name, "ack-by-own-radio"])
            XCTAssertEqual(link.news, [.delivery(id: 7, outcome)], name)
        }
        for reason in [UInt32(34), 35, 39] {
            let link = Link()
            link.connect()
            link.tell(.sendText(id: 7, text: "psst", to: bobId))
            link.feed(routing(reason, from: bob, for: 0x1234_5678))
            XCTAssertEqual(link.news.last, .delivery(id: 7, .noKey), "\(reason)")
        }

        // A radio that did not take the packet has nothing more to say about it, but one that sent it has: the
        // receiver may still answer after the radio stopped repeating.
        let link = Link()
        link.connect()
        link.tell(.sendText(id: 7, text: "psst", to: bobId))
        link.feed(.queueStatus(MeshWire.QueueStatus(result: 38, packetId: 0x1234_5678)))
        link.feed(["ack-by-receiver"])
        XCTAssertEqual(link.news.suffix(2), [.textTaken(id: 7), .delivery(id: 7, .unconfirmed)])

        link.advance(by: MeshClient.textInterval)
        link.tell(.sendText(id: 8, text: "again", to: bobId))
        link.feed(routing(5, from: ann, for: 0x1234_5679))
        link.feed(routing(0, from: bob, for: 0x1234_5679))
        XCTAssertEqual(link.news.suffix(2), [.delivery(id: 8, .unconfirmed), .receiverConfirmed(id: 8)])
    }

    func testATextThatNothingIsHeardOfIsNotConfirmed() {
        let link = Link()
        link.connect()
        link.tell(.sendText(id: 7, text: "hello", to: nil))
        link.tell(.sendText(id: 8, text: "psst", to: bobId))
        link.clear()
        // News of other packets, and what is no news, changes nothing.
        link.feed(["queue-accepted", "queue-negative", "heartbeat-answer", "route-reply"])
        link.feed(routing(0, from: bob, for: 0x0BAD_F00D))
        link.advance(by: MeshClient.ackTimeout - 1)
        XCTAssertEqual(link.news, [.textTaken(id: 8)])
        link.advance(by: 1)
        XCTAssertEqual(link.news, [.textTaken(id: 8), .delivery(id: 7, .unconfirmed)])
        link.advance(by: MeshClient.textInterval)
        XCTAssertEqual(link.news, [.textTaken(id: 8), .delivery(id: 7, .unconfirmed), .delivery(id: 8, .unconfirmed)])

        // Late news for the first is too late, but the receiver of the second may still confirm it.
        link.feed(["ack-by-own-radio"])
        link.feed(routing(0, from: bob, for: 0x1234_5679))
        XCTAssertEqual(link.news.suffix(2), [.delivery(id: 8, .unconfirmed), .receiverConfirmed(id: 8)])
    }

    func testWhatWasUnderWayWhenTheConnectionWasLostIsToldSo() {
        let link = Link()
        link.connect()
        link.tell(.sendText(id: 1, text: "one", to: bobId))
        link.feed(["ack-by-own-radio"])
        link.advance(by: MeshClient.textInterval)
        link.tell(.sendText(id: 2, text: "two", to: nil))
        link.tell(.sendText(id: 3, text: "three", to: nil))
        link.tell(.sendText(id: 4, text: "four", to: nil))
        link.clear()
        // The first has its news, the second has none, and the others were not written yet.
        XCTAssertEqual(
            link.tell(.linkDown),
            [.delivery(id: 2, .unconfirmed), .textRefused(id: 3), .textRefused(id: 4)]
        )
        // Nothing of it comes back with the connection.
        link.tell(.linkUp)
        link.feed(Link.config)
        link.advance(by: 200)
        link.feed(Link.nodes + ["ack-by-receiver"])
        link.advance(by: MeshClient.receiverWait)
        XCTAssertEqual(link.news.count, 3)
        XCTAssertEqual(link.packets, [])
    }

    func testNeitherTextsNorBytesCanBePrintedByAccident() {
        let secret = "meet me at the old bridge"
        let values: [Any] = [
            MeshClient.Event.sendText(id: 1, text: secret, to: bobId),
            MeshClient.Event.fromRadio(Array(secret.utf8)),
            MeshClient.Event.sendControl(to: bobId, packet: .profileRequest(ProfileRequest(modelId: 1, knownProfileId: 0x0BAD_F00D))),
            MeshClient.Effect.toRadio(Array(secret.utf8)),
            MeshClient.Effect.received(.text(from: bobId, text: secret, isDirect: false)),
        ]
        for value in values {
            var dumped = ""
            dump(value, to: &dumped)
            for printed in ["\(value)", String(describing: value), String(reflecting: value), dumped] {
                XCTAssertFalse(printed.contains(secret), printed)
                XCTAssertFalse(printed.contains("109, 101, 101, 116"), printed)
                XCTAssertFalse(printed.contains("195948557"), printed)
            }
        }
        XCTAssertEqual("\(MeshClient.Event.sendText(id: 1, text: secret, to: nil))", "sendText(id: 1, 25 bytes, to: everyone)")
        XCTAssertEqual("\(MeshClient.Effect.delivery(id: 7, .noKey))", "delivery(id: 7, noKey)")
    }
}
