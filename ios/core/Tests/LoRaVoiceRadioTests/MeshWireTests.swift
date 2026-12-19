@testable import LoRaVoiceRadio
import XCTest

/// The messages between phone and radio, compared with what Meshtastic's own library makes of them.
final class MeshWireTests: XCTestCase {
    private typealias FromRadio = MeshWire.FromRadio
    private typealias ToRadio = MeshWire.ToRadio
    private typealias NodeInfo = MeshWire.NodeInfo
    private typealias User = MeshWire.User
    private typealias Channel = MeshWire.Channel
    private typealias QueueStatus = MeshWire.QueueStatus
    private typealias Port = MeshWire.Port

    private let fixtures = Fixtures.all
    private let ack = MeshWire.Routing.error(0).bytes

    /// What Carol says about herself, with fields that this code does not read: her id and her short name.
    private let carolsUser: [UInt8] = [0x0A, 0x09] + Array("!22222222".utf8) + [0x12, 0x05] + Array("Carol".utf8)
        + [0x1A, 0x03] + Array("CAR".utf8) + [0x42, 0x20] + annsKey

    /// What every message from the radio in the fixtures has to be read as.
    private var fromRadio: [String: FromRadio] {
        let everyone = MeshWire.broadcast
        var undecrypted = MeshWire.MeshPacket()
        undecrypted.from = bob
        undecrypted.to = everyone
        undecrypted.channel = 9
        undecrypted.id = 0xCAFE_000E
        return [
            "my-info": .myInfo(nodeNumber: ann),
            "own-node": .nodeInfo(
                NodeInfo(number: ann, user: User(longName: "Ann's radio", publicKey: annsKey), lastHeard: 1_800_000_000)
            ),
            "licensed-node": .nodeInfo(NodeInfo(number: ann, user: User(longName: "DL1ANN", isLicensed: true))),
            "other-node": .nodeInfo(
                NodeInfo(number: bob, user: User(longName: "Bob", publicKey: bobsKey), lastHeard: 1_800_000_123, hopsAway: 0)
            ),
            "repeater-node": .nodeInfo(NodeInfo(number: carol, user: User(longName: "  ", isUnmessagable: true), hopsAway: 3)),
            "ignored-node": .nodeInfo(NodeInfo(number: 0x3333_3333, user: User(longName: "Mallory"), isIgnored: true)),
            "bare-node": .nodeInfo(NodeInfo(number: 0x4444_4444)),
            "metadata": .metadata(firmwareVersion: "2.7.11.ee68575"),
            "old-metadata": .metadata(firmwareVersion: "2.3.14.64531fa"),
            "channel-primary": .channel(Channel(index: 0, role: .primary)),
            "channel-secondary": .channel(Channel(index: 1, name: "friends", role: .secondary)),
            "channel-disabled": .channel(Channel(index: 2, role: .disabled)),
            "config-lora": .config(hopLimit: 5),
            "config-device": .config(hopLimit: nil),
            "module-config": .other,
            "config-complete": .configComplete(69420),
            "nodes-complete": .configComplete(69421),
            "rebooted": .rebooted,
            "queue-accepted": .queueStatus(QueueStatus(result: 0, packetId: 0x1234_5678)),
            "queue-refused": .queueStatus(QueueStatus(result: 39, packetId: 0x1234_5678)),
            "queue-negative": .queueStatus(QueueStatus(result: -1, packetId: 5)),
            "heartbeat-answer": .queueStatus(QueueStatus(result: 0, packetId: 0)),
            "text-broadcast": .packet(
                packet(
                    from: bob,
                    to: everyone,
                    port: Port.textMessage,
                    payload: Array("hello über die Berge".utf8),
                    bitfield: 1,
                    id: 0xCAFE_0001,
                    rxTime: 1_800_000_200,
                    hopLimit: 2,
                    hopStart: 3
                )
            ),
            // The flags are there and 0, which is not the same as flags that are not there.
            "text-heard-directly": .packet(
                packet(
                    from: bob,
                    to: everyone,
                    port: Port.textMessage,
                    payload: Array("near".utf8),
                    bitfield: 0,
                    id: 0xCAFE_0010,
                    rxTime: 1_800_000_400
                )
            ),
            "text-direct": .packet(
                packet(
                    from: bob,
                    to: ann,
                    port: Port.textMessage,
                    payload: Array("psst".utf8),
                    id: 0xCAFE_0002,
                    hopLimit: 3,
                    wantAck: true,
                    hopStart: 3,
                    pkiEncrypted: true
                )
            ),
            "text-on-channel-1": .packet(
                packet(from: bob, to: everyone, channel: 1, port: Port.textMessage, payload: Array("friends only".utf8), id: 0xCAFE_0003)
            ),
            "reaction": .packet(
                packet(from: bob, to: everyone, port: Port.textMessage, payload: Array("👍".utf8), emoji: 1, id: 0xCAFE_0004)
            ),
            "control": .packet(
                packet(from: bob, to: ann, port: Port.privateApp, payload: profileRequest, id: 0xCAFE_0005, pkiEncrypted: true)
            ),
            "control-in-the-open": .packet(
                packet(from: bob, to: ann, port: Port.privateApp, payload: profileRequest, id: 0xCAFE_0006)
            ),
            "ack-by-receiver": .packet(
                packet(from: bob, to: ann, port: Port.routing, payload: ack, requestId: 0x1234_5678, id: 0xCAFE_0007)
            ),
            "ack-by-own-radio": .packet(
                packet(from: ann, to: ann, port: Port.routing, payload: ack, requestId: 0x1234_5678, id: 0xCAFE_0008)
            ),
            "ack-without-sender": .packet(
                packet(to: ann, port: Port.routing, payload: ack, requestId: 0x1234_5678, id: 0xCAFE_0009)
            ),
            "nak-nobody-heard": .packet(
                packet(
                    from: ann,
                    to: ann,
                    port: Port.routing,
                    payload: MeshWire.Routing.error(5).bytes,
                    requestId: 0x1234_5678,
                    id: 0xCAFE_000A
                )
            ),
            "nak-unknown-key": .packet(
                packet(
                    from: bob,
                    to: ann,
                    port: Port.routing,
                    payload: MeshWire.Routing.error(35).bytes,
                    requestId: 0x1234_5678,
                    id: 0xCAFE_000B
                )
            ),
            "route-reply": .packet(
                packet(
                    from: bob,
                    to: ann,
                    port: Port.routing,
                    // A route over one node, Carol.
                    payload: [0x12, 0x06, 0x0A, 0x04, 0x22, 0x22, 0x22, 0x22],
                    requestId: 0x1234_5678,
                    id: 0xCAFE_000C
                )
            ),
            "node-info-packet": .packet(
                packet(
                    from: carol,
                    to: everyone,
                    port: Port.nodeInfo,
                    payload: carolsUser,
                    id: 0xCAFE_000D,
                    rxTime: 1_800_000_300,
                    hopLimit: 1,
                    hopStart: 3
                )
            ),
            "undecrypted": .packet(undecrypted),
            "log": .other,
        ]
    }

    private var toRadio: [String: ToRadio] {
        [
            "want-config": .wantConfig(69420),
            "want-nodes": .wantConfig(69421),
            "heartbeat": .heartbeat(nonce: 2),
            "disconnect": .disconnect,
            "text-to-everyone": .packet(
                packet(
                    to: MeshWire.broadcast,
                    port: Port.textMessage,
                    payload: Array("hello".utf8),
                    id: 0x1234_5678,
                    hopLimit: 3,
                    wantAck: true
                )
            ),
            "text-to-one": .packet(
                packet(
                    to: bob,
                    channel: 1,
                    port: Port.textMessage,
                    payload: Array("nur für dich".utf8),
                    id: 0x1234_5679,
                    hopLimit: 5,
                    wantAck: true
                )
            ),
            "control": .packet(
                packet(to: bob, port: Port.privateApp, payload: profileRequest, id: 0x1234_567A, hopLimit: 3, wantAck: true)
            ),
        ]
    }

    func testEveryMessageFromTheRadioIsReadAsMeshtasticWroteIt() {
        let expected = fromRadio
        XCTAssertEqual(Set(expected.keys), Set(fixtures.fromRadio.keys), "every fixture needs its expectation")
        for (name, bytes) in fixtures.fromRadio {
            XCTAssertEqual(FromRadio.parse(bytes), expected[name], name)
        }
    }

    func testEveryMessageToTheRadioHasTheBytesThatMeshtasticGivesIt() {
        let expected = toRadio
        XCTAssertEqual(Set(expected.keys), Set(fixtures.toRadio.keys), "every fixture needs its expectation")
        for (name, bytes) in fixtures.toRadio {
            XCTAssertEqual(expected[name]?.bytes, bytes, name)
            XCTAssertEqual(ToRadio.parse(bytes), expected[name], name)
        }
    }

    func testWhatIsWrittenIsReadBackTheSame() {
        for (name, message) in fromRadio {
            XCTAssertEqual(FromRadio.parse(message.bytes), message, name)
        }
    }

    func testThePayloadsOfPacketsAreRead() throws {
        guard case .packet(let nodeInfo)? = FromRadio.parse(fixtures.frame("node-info-packet")),
              case .packet(let route)? = FromRadio.parse(fixtures.frame("route-reply")),
              case .packet(let nak)? = FromRadio.parse(fixtures.frame("nak-unknown-key")),
              case .packet(let ack)? = FromRadio.parse(fixtures.frame("ack-by-receiver"))
        else {
            return XCTFail("these are packets")
        }
        XCTAssertEqual(User.parse(try XCTUnwrap(nodeInfo.decoded).payload), User(longName: "Carol", publicKey: annsKey))
        XCTAssertEqual(MeshWire.Routing.parse(try XCTUnwrap(route.decoded).payload), .route)
        XCTAssertEqual(MeshWire.Routing.parse(try XCTUnwrap(nak.decoded).payload), .error(35))
        XCTAssertEqual(MeshWire.Routing.parse(try XCTUnwrap(ack.decoded).payload), .error(0))
        XCTAssertNil(MeshWire.Routing.parse([]), "a message without content says nothing")
        XCTAssertTrue(MeshWire.Routing.keyErrors.contains(35))
        XCTAssertFalse(MeshWire.Routing.keyErrors.contains(5))
    }

    func testAMessageThatIsCutOffIsNoMessage() {
        // Cut at the end of a field, a message is still a message, as the format has it. Cut anywhere else it is not.
        var refused = 0
        var cuts = 0
        for (name, bytes) in fixtures.fromRadio {
            for length in 1..<bytes.count {
                cuts += 1
                let parsed = FromRadio.parse(Array(bytes.prefix(length)))
                if parsed == nil {
                    refused += 1
                } else {
                    XCTAssertNotEqual(parsed, fromRadio[name] == .other ? nil : fromRadio[name], "\(name) cut at \(length)")
                }
            }
        }
        XCTAssertGreaterThan(refused, cuts / 2)
    }

    func testBytesThatAreNoMessageAreRefusedWithoutHarm() {
        let malformed: [[UInt8]] = [
            [0x00, 0x00],                                   // field number 0
            [0x0B],                                         // a group
            [0x0F],                                         // a wire type that does not exist
            [0x08],                                         // a number that does not begin
            [0x08, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x02], // a number of more than 64 bits
            [0x08, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01], // one that does not end
            [0x12, 0x05, 0x01],                             // a length beyond the end
            [0x12, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F],           // a length of four gigabytes
            [0x0D, 0x01, 0x02],                             // half a number of four bytes
            [0x09, 0x01],                                   // an eighth of one of eight
            [0x12, 0x02, 0x0D, 0x01],                       // a packet inside that is cut off
        ]
        for bytes in malformed {
            XCTAssertNil(FromRadio.parse(bytes), "\(bytes)")
            XCTAssertNil(ToRadio.parse(bytes), "\(bytes)")
        }
        XCTAssertEqual(FromRadio.parse([]), .other)
        XCTAssertNil(ToRadio.parse([]))
        // A number of ten bytes is the longest there is, and negative numbers are written so.
        XCTAssertEqual(FromRadio.parse([0x38, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01]), .configComplete(0xFFFF_FFFF))

        var dice = SystemRandomNumberGenerator()
        for _ in 0..<20_000 {
            let bytes = (0..<Int.random(in: 0...40, using: &dice)).map { _ in UInt8.random(in: 0...255, using: &dice) }
            _ = FromRadio.parse(bytes)
            _ = ToRadio.parse(bytes)
        }
        for bytes in fixtures.fromRadio.values {
            for _ in 0..<200 {
                var changed = bytes
                changed[Int.random(in: 0..<bytes.count, using: &dice)] ^= 1 << UInt8.random(in: 0...7, using: &dice)
                _ = FromRadio.parse(changed)
            }
        }
    }

    func testFieldsThatThisCodeDoesNotKnowAreSkipped() {
        // The same message with a field 99 of each kind before, between and after what is known.
        let unknown: [UInt8] = [0x98, 0x06, 0x07, 0x9A, 0x06, 0x02, 0xAB, 0xCD, 0x9D, 0x06, 1, 2, 3, 4, 0x99, 0x06, 1, 2, 3, 4, 5, 6, 7, 8]
        let known = fixtures.frame("config-complete")
        XCTAssertEqual(FromRadio.parse(unknown + known + unknown), .configComplete(69420))
    }

    func testOnlyValidUtf8IsText() {
        XCTAssertEqual(Proto.Value.bytes(Array("Zoë 📻".utf8)).string, "Zoë 📻")
        XCTAssertEqual(Proto.Value.bytes([]).string, "")
        // The sign that stands for what could not be read is itself valid.
        XCTAssertEqual(Proto.Value.bytes([0xEF, 0xBF, 0xBD]).string, "\u{FFFD}")
        let invalid: [[UInt8]] = [
            [0xFF],
            [0x41, 0xC3, 0x28],
            // Cut off in the middle of a sign.
            [0xE2, 0x82],
            // Longer than needed, and half of a pair.
            [0xC0, 0x80],
            [0xED, 0xA0, 0x80],
        ]
        for bytes in invalid {
            XCTAssertNil(Proto.Value.bytes(bytes).string, "\(bytes)")
        }
        XCTAssertNil(Proto.Value.varint(65).string)
    }
}
