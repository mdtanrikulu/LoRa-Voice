// SPDX-License-Identifier: GPL-3.0-or-later
import Foundation
import XCTest

@testable import LoRaVoiceProtocol

/// Section 8 of the specification, point 3.
final class SessionScenariosTests: XCTestCase {
    private struct Sent: Equatable {
        let atMillis: Int64
        let to: NodeId
        let payload: String
    }

    func testEveryScenarioPasses() throws {
        let scenarios = try Contract.load("session-scenarios.json").objects("scenarios")
        XCTAssertFalse(scenarios.isEmpty)
        for scenario in scenarios {
            try run(scenario)
        }
    }

    private func run(_ scenario: [String: Any]) throws {
        let session = ProfileSession(
            localNode: try node(scenario, "local_node"),
            modelId: UInt16(try scenario.integer("model_id")),
            ownProfile: try profile(scenario, "own_profile_hex"),
            sharing: try sharing(scenario.value("sharing"))
        )
        for (index, step) in try scenario.objects("steps").enumerated() {
            let place = "\(try scenario.string("name")), step \(index)"
            let now = try step.millis("at")
            let reaction: Reaction
            switch try step.string("event") {
            case "text":
                let jitter = try step.millis("jitter")
                reaction = Reaction(send: session.onText(from: try node(step, "from"), nowMillis: now) { jitter })
            case "packet":
                reaction = session.onPacket(
                    from: try node(step, "from"),
                    to: try node(step, "to"),
                    payload: try step.hex("payload_hex"),
                    nowMillis: now
                )
            case "share":
                session.sharing = try sharing(step.value("sharing"))
                reaction = Reaction()
            case "record":
                session.ownProfile = try profile(step, "own_profile_hex")
                reaction = Reaction()
            case let event:
                throw Contract.Malformed(description: "no test for \(event)")
            }

            let expect = try step.object("expect")
            let sends = try expect.objects("sends").map {
                Sent(atMillis: try $0.millis("at"), to: try node($0, "to"), payload: try $0.string("payload_hex"))
            }
            let sent = [reaction.send].compactMap { $0 }.map {
                Sent(atMillis: $0.atMillis, to: $0.to, payload: Contract.hex($0.packet.bytes))
            }
            XCTAssertEqual(sends, sent, place)

            let cancels = expect["cancels"] == nil ? [] : try expect.integers("cancels").map { NodeId(UInt32($0)) }
            XCTAssertEqual(cancels, [reaction.cancelRequestTo].compactMap { $0 }, place)

            XCTAssertEqual(Set(expect.keys).subtracting(["sends", "cancels", "voice"]), [], place)
            if let voice = expect["voice"] {
                let expected = voice is NSNull ? nil : UInt32(try Contract.integer(voice, "voice"))
                XCTAssertEqual(expected, session.voice(of: try node(step, "from"), nowMillis: now)?.id, place)
            }
        }
    }

    private func sharing(_ value: Any) throws -> Sharing {
        if let nodes = value as? [Any] {
            return .only(Set(try nodes.map { NodeId(UInt32(try Contract.integer($0, "sharing"))) }))
        }
        switch value as? String {
        case "everyone": return .everyone
        case "nobody": return .nobody
        default: throw Contract.Malformed(description: "no test for sharing with \(value)")
        }
    }

    private func profile(_ object: [String: Any], _ key: String) throws -> VoiceProfile? {
        let value = try object.value(key)
        if value is NSNull {
            return nil
        }
        guard let hex = value as? String, case .voiceProfile(let profile) = ControlPacket.parse(try Contract.bytes(hex: hex))
        else {
            throw Contract.Malformed(description: "\(key) is not a profile")
        }
        return profile
    }

    private func node(_ object: [String: Any], _ key: String) throws -> NodeId {
        NodeId(UInt32(try object.integer(key)))
    }
}
