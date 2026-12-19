import Foundation
@testable import LoRaVoiceModel
import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceRadio
import XCTest

final class TextsTests: XCTestCase {
    private let bob = RadioNode(id: bobId, name: "Bob", lastHeard: 1_800_000_000, hops: 1, hasKey: true)

    func testPeopleAreThoseWhoReadMessagesTheOnesHeardLastFirst() {
        let nodes: [NodeId: RadioNode] = [
            bobId: bob,
            carolId: RadioNode(id: carolId, name: "Carol", lastHeard: 1_800_000_500),
            NodeId(3): RadioNode(id: NodeId(3), name: "Repeater", lastHeard: 1_800_000_900, takesMessages: false),
            NodeId(5): RadioNode(id: NodeId(5), name: nil),
            NodeId(4): RadioNode(id: NodeId(4), name: nil),
        ]
        XCTAssertEqual(People.list(nodes, target: nil).map(\.id), [carolId, bobId, NodeId(4), NodeId(5)])
        // Whoever the user talks to is on the list, whatever the radio says about them.
        XCTAssertEqual(People.list(nodes, target: NodeId(3)).first?.id, NodeId(3))
        let forgotten = People.list(nodes, target: NodeId(9))
        XCTAssertEqual(forgotten.count, 5)
        XCTAssertEqual(forgotten.last, RadioNode(id: NodeId(9), name: nil))
    }

    func testWhoCanReadWhatIsSaidToOneNode() {
        let nodes = [bobId: bob, carolId: RadioNode(id: carolId, name: "Carol")]
        XCTAssertEqual(People.privacy(of: bobId, nodes: nodes, isLicensed: false), .encrypted)
        XCTAssertEqual(People.privacy(of: carolId, nodes: nodes, isLicensed: false), .noKey)
        XCTAssertEqual(People.privacy(of: NodeId(9), nodes: nodes, isLicensed: false), .noKey)
        XCTAssertEqual(People.privacy(of: bobId, nodes: nodes, isLicensed: true), .open)
    }

    func testHowLongAgoANodeWasHeard() {
        let heard: Int64 = 1_800_000_000_000
        XCTAssertEqual(People.heardAgo(bob, nowMillis: heard + 90_000), 90_000)
        // The clocks of radio and phone differ a little.
        XCTAssertEqual(People.heardAgo(bob, nowMillis: heard - 5 * 60_000), 0)
        XCTAssertNil(People.heardAgo(bob, nowMillis: heard - 5 * 60_000 - 1))
        XCTAssertEqual(People.heardAgo(bob, nowMillis: heard + 30 * 24 * 3_600_000), 30 * 24 * 3_600_000)
        // A radio without the time counts from when it was switched on.
        XCTAssertNil(People.heardAgo(bob, nowMillis: heard + 30 * 24 * 3_600_000 + 1))
        XCTAssertNil(People.heardAgo(RadioNode(id: bobId, name: nil), nowMillis: heard))

        XCTAssertNil(Texts.heard(agoMillis: nil))
        XCTAssertEqual(Texts.heard(agoMillis: 59_999), "heard just now")
        XCTAssertEqual(Texts.heard(agoMillis: 60_000), "heard 1 minute ago")
        XCTAssertEqual(Texts.heard(agoMillis: 59 * 60_000), "heard 59 minutes ago")
        XCTAssertEqual(Texts.heard(agoMillis: 60 * 60_000), "heard 1 hour ago")
        XCTAssertEqual(Texts.heard(agoMillis: 47 * 3_600_000), "heard 47 hours ago")
        XCTAssertEqual(Texts.heard(agoMillis: 48 * 3_600_000), "heard 2 days ago")

        XCTAssertNil(Texts.hops(nil))
        XCTAssertEqual(Texts.hops(0), "in direct reach")
        XCTAssertEqual(Texts.hops(1), "over 1 other radio")
        XCTAssertEqual(Texts.hops(3), "over 3 other radios")
    }

    func testNamesFromRadiosAreCleanedAndNeverEmpty() {
        XCTAssertEqual(Texts.name(of: bob, id: bobId), "Bob")
        XCTAssertEqual(Texts.name(of: nil, id: bobId), "!11111111")
        XCTAssertEqual(Texts.name(of: RadioNode(id: bobId, name: nil), id: bobId), "!11111111")
        // Signs that turn the direction of writing around, or that are no writing at all.
        let odd = RadioNode(id: bobId, name: "Bo\u{202E}b\u{0007}")
        XCTAssertEqual(Texts.name(of: odd, id: bobId), DisplayText.clean("Bo\u{202E}b\u{0007}"))
        XCTAssertFalse(Texts.name(of: odd, id: bobId).unicodeScalars.contains("\u{202E}"))
        XCTAssertEqual(Texts.name(of: RadioNode(id: bobId, name: "\u{202E}"), id: bobId), "!11111111")

        let id = UUID()
        XCTAssertEqual(Texts.name(of: SavedRadio(id: id, name: "Meshtastic_1a2b")), "Meshtastic_1a2b")
        XCTAssertEqual(Texts.name(of: SavedRadio(id: id, name: nil)), "Radio without a name")
        XCTAssertEqual(Texts.name(of: nil as SavedRadio?), "Radio without a name")

        XCTAssertEqual(Texts.name(of: RadioChannel(index: 0, name: nil, isPrimary: true)), "Primary channel")
        XCTAssertEqual(Texts.name(of: RadioChannel(index: 2, name: nil, isPrimary: false)), "Channel 2")
        XCTAssertEqual(Texts.name(of: RadioChannel(index: 2, name: "friends", isPrimary: false)), "friends")
        XCTAssertEqual(Texts.name(of: nil as RadioChannel?), "the channel")
    }

    func testWhoHearsTheUserIsSaidInWords() {
        let channel = RadioChannel(index: 0, name: nil, isPrimary: true)
        XCTAssertEqual(
            Texts.audience(target: nil, privacy: nil, channel: channel),
            "Everyone on Primary channel hears you."
        )
        XCTAssertEqual(Texts.audience(target: bob, privacy: .encrypted, channel: channel), "Only Bob hears you.")
        XCTAssertEqual(
            Texts.audience(target: bob, privacy: .open, channel: channel),
            "For Bob, but everyone on the channel can read it."
        )
        XCTAssertEqual(
            Texts.audience(target: bob, privacy: .noKey, channel: channel),
            "Your radio does not know the key of Bob yet."
        )
    }

    func testEveryStateOfAMessageAndOfTheRadioHasItsWords() {
        let states: [ChatMessage.DeliveryState] = [.sending, .received, .heard, .notConfirmed, .noKey, .notSent]
        XCTAssertEqual(Set(states.map(Texts.delivery)).count, states.count)
        XCTAssertEqual(Texts.delivery(.heard), "heard by another node")

        XCTAssertNil(Texts.status(.connected(localNode: annId, channels: []), bluetooth: .on))
        XCTAssertEqual(Texts.status(.reconnecting, bluetooth: .unknown), "Connection to the radio lost. Trying again.")
        XCTAssertNotNil(Texts.status(.failed(.unreachable), bluetooth: .on))
        // Without Bluetooth nothing else matters.
        let off = Texts.status(.connected(localNode: annId, channels: []), bluetooth: .off)
        XCTAssertEqual(off, "Bluetooth is off. This phone finds radios over Bluetooth.")
        XCTAssertNotEqual(Texts.status(.connecting, bluetooth: .notAllowed), off)
        XCTAssertNotEqual(Texts.status(.connecting, bluetooth: .missing), off)

        XCTAssertEqual(Texts.signal(-60), "Strong signal")
        XCTAssertEqual(Texts.signal(-61), "Good signal")
        XCTAssertEqual(Texts.signal(-80), "Good signal")
        XCTAssertEqual(Texts.signal(-81), "Weak signal")
    }

    func testTheNeutralVoiceIsTheOneOfTheModelRegistry() throws {
        let registry = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("core/models.json")
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: registry)) as? [String: Any]
        let model = (json?["models"] as? [[String: Any]])?.first
        let hex = (model?["neutral_voice"] as? [String: Any])?["packet_hex"] as? String
        XCTAssertEqual(Models.neutralVoiceHex, hex)
        XCTAssertEqual(Models.neutralVoice.modelId, VoiceModels.zonos3Mini)
        XCTAssertEqual(Models.neutralVoice.bytes.count, 112)
        XCTAssertEqual(Models.neutralVoice.bytes.map { String(format: "%02x", $0) }.joined(), hex)
    }

    func testSettingsOutliveTheApp() {
        let suite = "loravoice.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertNil(StoredSettings(defaults).radio)
        let id = UUID()
        StoredSettings(defaults).radio = SavedRadio(id: id, name: "Meshtastic_1a2b")
        XCTAssertEqual(StoredSettings(defaults).radio, SavedRadio(id: id, name: "Meshtastic_1a2b"))
        StoredSettings(defaults).radio = SavedRadio(id: id, name: nil)
        XCTAssertEqual(StoredSettings(defaults).radio, SavedRadio(id: id, name: nil))
        StoredSettings(defaults).radio = nil
        XCTAssertNil(StoredSettings(defaults).radio)
    }

    func testTheWakerCallsOnceAtItsTimeAndOnlyTheLastCallCounts() {
        let waker = MainQueueWaker()
        let fired = expectation(description: "the last call fires")
        var calls: [String] = []
        waker.wake(at: waker.now + 20) { calls.append("first") }
        waker.wake(at: waker.now + 40) {
            calls.append("second")
            fired.fulfill()
        }
        wait(for: [fired], timeout: 5)
        XCTAssertEqual(calls, ["second"])

        // Nil only cancels.
        let quiet = expectation(description: "nothing fires")
        quiet.isInverted = true
        waker.wake(at: waker.now + 20) { quiet.fulfill() }
        waker.wake(at: nil) {}
        wait(for: [quiet], timeout: 0.2)
        let before = waker.now
        XCTAssertGreaterThanOrEqual(waker.now, before)
    }
}
