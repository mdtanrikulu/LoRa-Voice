// SPDX-License-Identifier: GPL-3.0-or-later
import XCTest

@testable import LoRaVoiceProtocol

/// Section 8 of the specification, points 1 and 2.
final class TestVectorsTests: XCTestCase {
    private var vectors: [String: Any] = [:]

    override func setUpWithError() throws {
        vectors = try Contract.load("test-vectors.json")
    }

    func testEverySectionOfTheFileIsTested() throws {
        let tested: Set<String> = [
            "profiles",
            "unencodable_embeddings",
            "foreign_profiles",
            "requests",
            "statuses",
            "lenient",
            "invalid_packets",
            "splits",
        ]
        XCTAssertEqual(tested, Set(vectors.keys).subtracting(["$schema", "protocol_version"]))
        for section in tested {
            XCTAssertFalse(try vectors.array(section).isEmpty, section)
        }
    }

    func testProfilesEncodeAndDecodeByteForByte() throws {
        for vector in try vectors.objects("profiles") {
            let name = try vector.string("name")
            let encoded = VoiceProfile.encode(
                modelId: UInt16(try vector.integer("model_id")),
                embedding: try vector.floats("embedding_f32le_hex")
            )
            let profile = try XCTUnwrap(encoded, name)
            XCTAssertEqual(try vector.floats("scale_f32le_hex"), [profile.scale], name)
            XCTAssertEqual(try vector.integers("quantised"), profile.levels().map(Int64.init), name)
            XCTAssertEqual(try vector.integer("profile_id"), Int64(profile.id), name)
            XCTAssertEqual(try vector.hex("packet_hex"), profile.bytes, name)
            XCTAssertEqual(ControlPacket.parse(try vector.hex("packet_hex")), .voiceProfile(profile), name)
            XCTAssertEqual(bits(try vector.floats("decoded_f32le_hex")), bits(profile.embedding()), name)
        }
    }

    func testEmbeddingsThatCannotBeRepresentedAreRefused() throws {
        for vector in try vectors.objects("unencodable_embeddings") {
            let name = try vector.string("name")
            let embedding = try vector.floats("embedding_f32le_hex")
            XCTAssertNil(VoiceProfile.encode(modelId: VoiceModels.zonos3Mini, embedding: embedding), name)
        }
    }

    func testProfilesOfUnknownModelsParse() throws {
        for vector in try vectors.objects("foreign_profiles") {
            let name = try vector.string("name")
            guard case .voiceProfile(let profile) = ControlPacket.parse(try vector.hex("packet_hex")) else {
                XCTFail("\(name) is not read as a profile")
                continue
            }
            XCTAssertEqual(try vector.integer("model_id"), Int64(profile.modelId), name)
            XCTAssertEqual(try vector.integer("profile_id"), Int64(profile.id), name)
            XCTAssertEqual(bits(try vector.floats("decoded_f32le_hex")), bits(profile.embedding()), name)
        }
    }

    func testRequestsBuildAndParse() throws {
        for vector in try vectors.objects("requests") {
            let name = try vector.string("name")
            let request = try request(vector)
            XCTAssertEqual(try vector.hex("packet_hex"), request.bytes, name)
            XCTAssertEqual(ControlPacket.parse(try vector.hex("packet_hex")), .profileRequest(request), name)
        }
    }

    func testStatusesBuildAndParse() throws {
        for vector in try vectors.objects("statuses") {
            let name = try vector.string("name")
            let status = try status(vector)
            XCTAssertEqual(try vector.hex("packet_hex"), status.bytes, name)
            XCTAssertEqual(ControlPacket.parse(try vector.hex("packet_hex")), .profileStatus(status), name)
        }
    }

    func testReservedBytesAreIgnored() throws {
        for vector in try vectors.objects("lenient") {
            let name = try vector.string("name")
            let expected: ControlPacket
            switch try vector.string("type") {
            case "PROFILE_REQUEST": expected = .profileRequest(try request(vector))
            case "PROFILE_STATUS": expected = .profileStatus(try status(vector))
            case let type: throw Contract.Malformed(description: "no test for \(type)")
            }
            XCTAssertEqual(ControlPacket.parse(try vector.hex("packet_hex")), expected, name)
        }
    }

    func testInvalidPacketsAreIgnored() throws {
        for vector in try vectors.objects("invalid_packets") {
            let name = try vector.string("name")
            XCTAssertNil(ControlPacket.parse(try vector.hex("packet_hex")), name)
        }
    }

    func testTextSplitsAsGiven() throws {
        for vector in try vectors.objects("splits") {
            let name = try vector.string("name")
            XCTAssertEqual(
                try vector.strings("messages"),
                TextMessages.split(try vector.string("text"), limit: Int(try vector.integer("limit"))),
                name
            )
        }
    }

    private func request(_ vector: [String: Any]) throws -> ProfileRequest {
        ProfileRequest(
            modelId: UInt16(try vector.integer("model_id")),
            knownProfileId: UInt32(try vector.integer("known_profile_id"))
        )
    }

    private func status(_ vector: [String: Any]) throws -> ProfileStatus {
        let code = try vector.integer("status")
        guard let status = ProfileStatus(rawValue: UInt8(code)) else {
            throw Contract.Malformed(description: "no test for status \(code)")
        }
        return status
    }

    private func bits(_ values: [Float]) -> [UInt32] {
        values.map(\.bitPattern)
    }
}
