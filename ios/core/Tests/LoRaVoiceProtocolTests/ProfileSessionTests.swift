// SPDX-License-Identifier: GPL-3.0-or-later
import XCTest

@testable import LoRaVoiceProtocol

/// What the shared scenarios leave to the implementation.
final class ProfileSessionTests: XCTestCase {
    private let me = NodeId(1)
    private let model = VoiceModels.zonos3Mini

    private func profile(_ value: Float) throws -> VoiceProfile {
        let values = (0..<192).map { $0 == 0 ? Float(1) : value }
        return try XCTUnwrap(VoiceProfile.encode(modelId: model, embedding: values))
    }

    private func learn(_ session: ProfileSession, _ node: NodeId, _ profile: VoiceProfile, _ now: Int64) {
        XCTAssertNotNil(session.onText(from: node, nowMillis: now) { 500 })
        _ = session.onPacket(from: node, to: me, payload: profile.bytes, nowMillis: now + 1_000)
        XCTAssertEqual(profile, session.voice(of: node, nowMillis: now + 1_000))
    }

    func testTheVoiceNotSpokenWithForTheLongestTimeGoesFirst() throws {
        let session = ProfileSession(localNode: me, modelId: model, maxProfiles: 2)
        learn(session, NodeId(10), try profile(0.1), 0)
        learn(session, NodeId(11), try profile(0.2), 10)
        _ = session.voice(of: NodeId(10), nowMillis: 15)
        // Hearing from a node is not speaking with its voice.
        _ = session.onText(from: NodeId(11), nowMillis: 16) { 500 }
        learn(session, NodeId(12), try profile(0.3), 20)
        XCTAssertNotNil(session.voice(of: NodeId(10), nowMillis: 30))
        XCTAssertNil(session.voice(of: NodeId(11), nowMillis: 30))
        XCTAssertNotNil(session.voice(of: NodeId(12), nowMillis: 30))
    }

    func testShowingAVoiceIsNotSpeakingWithIt() throws {
        let session = ProfileSession(localNode: me, modelId: model, maxProfiles: 2)
        learn(session, NodeId(10), try profile(0.1), 0)
        learn(session, NodeId(11), try profile(0.2), 10)
        XCTAssertEqual(try profile(0.1), session.knownVoice(of: NodeId(10), nowMillis: 15))
        XCTAssertNil(session.knownVoice(of: NodeId(99), nowMillis: 15))
        learn(session, NodeId(12), try profile(0.3), 20)
        // The voice of node 10 was only looked at since, so it is still the one to go.
        XCTAssertNil(session.knownVoice(of: NodeId(10), nowMillis: 30))
        XCTAssertNotNil(session.knownVoice(of: NodeId(11), nowMillis: 30))
    }

    func testInventedNodesNeitherGrowMemoryNorPushOutVoices() throws {
        let session = ProfileSession(localNode: me, modelId: model, maxProfiles: 1, maxNodes: 4)
        learn(session, NodeId(10), try profile(0.1), 0)
        for number in 0..<50 {
            XCTAssertNotNil(session.onText(from: NodeId(200 + UInt32(number)), nowMillis: 1) { 500 })
        }
        XCTAssertNotNil(session.voice(of: NodeId(10), nowMillis: 2))
        // Node 200 was forgotten, so it counts as new. A remembered one has to wait.
        XCTAssertNotNil(session.onText(from: NodeId(200), nowMillis: 2) { 500 })
        XCTAssertNil(session.onText(from: NodeId(249), nowMillis: 2) { 500 })
    }

    func testANodeWithNothingPendingIsForgottenFirst() {
        let session = ProfileSession(localNode: me, modelId: model, maxProfiles: 1, maxNodes: 2)
        let hour: Int64 = 3_600_000
        // Asked long ago, and still within the third retry delay.
        for at in [0, hour, 2 * hour] {
            XCTAssertNotNil(session.onText(from: NodeId(10), nowMillis: at) { 500 })
        }
        let request = ProfileRequest(modelId: model, knownProfileId: 0).bytes
        XCTAssertNotNil(session.onPacket(from: NodeId(11), to: me, payload: request, nowMillis: 2 * hour + 1).send)
        // The reply interval of node 11 is over, so it makes room although it was heard later than node 10.
        XCTAssertNotNil(session.onText(from: NodeId(12), nowMillis: 3 * hour) { 500 })
        XCTAssertNil(session.onText(from: NodeId(10), nowMillis: 3 * hour) { 500 })
    }

    func testJitterIsDrawnOnlyForARequest() {
        let session = ProfileSession(localNode: me, modelId: model)
        _ = session.onText(from: NodeId(10), nowMillis: 0) { 500 }
        _ = session.onText(from: NodeId(10), nowMillis: 1) {
            XCTFail("nothing to send")
            return 500
        }
    }

    func testAVoiceIsExpectedUntilTheReplyOrTheEndOfTheWindow() {
        let session = ProfileSession(localNode: me, modelId: model)
        let ann = NodeId(10)
        XCTAssertFalse(session.isExpectingVoice(of: ann, nowMillis: 0))
        _ = session.onText(from: ann, nowMillis: 0) { 500 }
        XCTAssertTrue(session.isExpectingVoice(of: ann, nowMillis: 900_500))
        XCTAssertFalse(session.isExpectingVoice(of: ann, nowMillis: 900_501))
        _ = session.onPacket(from: ann, to: me, payload: ProfileStatus.unavailable.bytes, nowMillis: 1_000)
        XCTAssertFalse(session.isExpectingVoice(of: ann, nowMillis: 1_001))
    }

    func testNothingIsSharedUntilTheUserSaysSo() throws {
        let ann = NodeId(10)
        let request = ProfileRequest(modelId: model, knownProfileId: 0).bytes
        let session = ProfileSession(localNode: me, modelId: model, ownProfile: try profile(0.1))
        let refused = session.onPacket(from: ann, to: me, payload: request, nowMillis: 0).send
        XCTAssertEqual(.profileStatus(.unavailable), refused?.packet)
        session.sharing = .only([ann])
        let given = session.onPacket(from: ann, to: me, payload: request, nowMillis: 300_000).send
        XCTAssertEqual(.voiceProfile(try profile(0.1)), given?.packet)
        let other = session.onPacket(from: NodeId(11), to: me, payload: request, nowMillis: 300_000).send
        XCTAssertEqual(.profileStatus(.unavailable), other?.packet)
    }
}
