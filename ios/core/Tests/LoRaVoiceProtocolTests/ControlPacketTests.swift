// SPDX-License-Identifier: GPL-3.0-or-later
import XCTest

@testable import LoRaVoiceProtocol

final class ControlPacketTests: XCTestCase {
    private var random = Seeded(7)

    private func embedding() -> [Float] {
        (0..<192).map { _ in Float.random(in: -1..<1, using: &random) }
    }

    private func profile() throws -> VoiceProfile {
        try XCTUnwrap(VoiceProfile.encode(modelId: VoiceModels.zonos3Mini, embedding: embedding()))
    }

    func testRandomBytesNeverCrashTheParserAndNeverParseAsAProfile() {
        for _ in 0..<20_000 {
            var payload = (0..<Int.random(in: 0..<240, using: &random)).map { _ in
                UInt8.random(in: 0...255, using: &random)
            }
            let header: [UInt8] = [0x4C, 0x56, 0x02, UInt8.random(in: 0..<5, using: &random)]
            for index in 0..<min(4, payload.count) {
                payload[index] = header[index]
            }
            if case .voiceProfile = ControlPacket.parse(payload) {
                XCTFail("random bytes were read as a profile")
            }
        }
    }

    func testEverySingleBitFlipInAProfileIsNoticed() throws {
        let packet = try profile().bytes
        for bit in 0..<packet.count * 8 {
            var damaged = packet
            damaged[bit / 8] ^= UInt8(1) << UInt8(bit % 8)
            XCTAssertNil(ControlPacket.parse(damaged), "bit \(bit)")
        }
    }

    func testQuantisingIsOffByAtMostHalfAStep() throws {
        let original = embedding()
        let profile = try XCTUnwrap(VoiceProfile.encode(modelId: VoiceModels.zonos3Mini, embedding: original))
        for (index, value) in profile.embedding().enumerated() {
            let nearest = min(max(original[index], -8 * profile.scale), 8 * profile.scale)
            XCTAssertEqual(nearest, value, accuracy: profile.scale * 0.5001, "value \(index)")
        }
    }

    func testProfilesOfUnregisteredModelsUseAnyDimensionThatFits() throws {
        for (dimension, size) in [(1, 17), (2, 17), (3, 18), (254, 143), (255, 144)] {
            let values = [Float](repeating: 1, count: dimension)
            let profile = try XCTUnwrap(VoiceProfile.encode(modelId: 0x8001, embedding: values), "\(dimension)")
            XCTAssertEqual(size, profile.bytes.count)
            XCTAssertEqual(dimension, profile.dimension)
            XCTAssertEqual(ControlPacket.parse(profile.bytes), .voiceProfile(profile))
        }
        // A longer embedding, or one of another length than its model has, is a mistake of the caller and stops
        // the program, which a test cannot show.
    }

    func testAVoiceDoesNotEndUpInLogsByAccident() throws {
        let profile = try profile()
        var dumped = ""
        dump(profile, to: &dumped)
        let printed = ["\(profile)", String(describing: profile), String(reflecting: profile), dumped]
        for text in printed {
            XCTAssertEqual("VoiceProfile", text.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "- ", with: ""))
        }
        // Not inside another value either.
        XCTAssertFalse(String(reflecting: ControlPacket.voiceProfile(profile)).contains("packet"))
        XCTAssertFalse(String(reflecting: Optional(profile)).contains("["))
    }

    func testNodeNumbersAreWrittenTheWayMeshtasticWritesThem() {
        XCTAssertEqual("!0a0a0a0a", NodeId(168_430_090).description)
        XCTAssertEqual("!ffffffff", NodeId.broadcast.description)
        XCTAssertEqual("!00000001", "\(NodeId(1))")
        XCTAssertEqual(NodeId(0xDEAD_BEEF), NodeId.parse(" !deadbeef"))
        XCTAssertEqual(NodeId(0xDEAD_BEEF), NodeId.parse("DEADBEEF\n"))
        for text in ["", "!", "!123", "!xxxxxxxx", "!+1234567", "!123456789", "!!1234567"] {
            XCTAssertNil(NodeId.parse(text), text)
        }
        XCTAssertFalse(NodeId(0).isNode)
        XCTAssertFalse(NodeId.broadcast.isNode)
        XCTAssertTrue(NodeId(1).isNode)
    }
}
