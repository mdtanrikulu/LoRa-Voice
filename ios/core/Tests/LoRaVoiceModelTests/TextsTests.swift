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
        XCTAssertEqual(Texts.ownName(of: bob), "Bob")
        XCTAssertEqual(Texts.name(of: nil, id: bobId), "!11111111")
        XCTAssertNil(Texts.ownName(of: nil))
        XCTAssertEqual(Texts.name(of: RadioNode(id: bobId, name: nil), id: bobId), "!11111111")
        // Signs that turn the direction of writing around, or that are no writing at all.
        let odd = RadioNode(id: bobId, name: "Bo\u{202E}b\u{0007}")
        XCTAssertEqual(Texts.name(of: odd, id: bobId), DisplayText.clean("Bo\u{202E}b\u{0007}"))
        XCTAssertFalse(Texts.name(of: odd, id: bobId).unicodeScalars.contains("\u{202E}"))
        XCTAssertEqual(Texts.name(of: RadioNode(id: bobId, name: "\u{202E}"), id: bobId), "!11111111")
        XCTAssertNil(Texts.ownName(of: RadioNode(id: bobId, name: "\u{202E}")))

        // A sender whose voice is not known is shown by a letter.
        XCTAssertEqual(Texts.letter(of: bob), "B")
        XCTAssertEqual(Texts.letter(of: RadioNode(id: bobId, name: "  émile")), "É")
        XCTAssertEqual(Texts.letter(of: RadioNode(id: bobId, name: "-7 of 9")), "7")
        XCTAssertEqual(Texts.letter(of: RadioNode(id: bobId, name: "...")), "?")
        XCTAssertEqual(Texts.letter(of: nil), "?")

        let id = UUID()
        XCTAssertEqual(Texts.name(of: SavedRadio(id: id, name: "Meshtastic_1a2b")), "Meshtastic_1a2b")
        XCTAssertEqual(Texts.name(of: SavedRadio(id: id, name: nil)), "Radio without a name")
        XCTAssertEqual(Texts.name(of: nil as SavedRadio?), "No radio chosen")
        XCTAssertEqual(Texts.name(of: FoundRadio(id: id, name: "Meshtastic_1a2b", signal: -50)), "Meshtastic_1a2b")
        XCTAssertEqual(Texts.name(of: FoundRadio(id: id, name: " ", signal: -50)), "Radio without a name")

        XCTAssertEqual(Texts.channel(RadioChannel(index: 0, name: nil, isPrimary: true), index: 0), "Primary channel")
        XCTAssertEqual(Texts.channel(RadioChannel(index: 2, name: nil, isPrimary: false), index: 2), "Channel 2")
        XCTAssertEqual(Texts.channel(RadioChannel(index: 2, name: "friends", isPrimary: false), index: 2), "friends")
        XCTAssertEqual(Texts.channel(RadioChannel(index: 2, name: "\u{202E}", isPrimary: false), index: 2), "Channel 2")
        // Before the radio has told of its channels, the first one is taken for the primary one.
        XCTAssertEqual(Texts.channel(nil, index: 0), "Primary channel")
        XCTAssertEqual(Texts.channel(nil, index: 3), "Channel 3")
    }

    func testWhoHearsTheUserIsSaidInWords() {
        let channel = "Primary channel"
        XCTAssertEqual(
            Texts.audience(target: nil, privacy: nil, channel: channel),
            "Everyone on Primary channel hears you."
        )
        XCTAssertEqual(Texts.audience(target: "Bob", privacy: .encrypted, channel: channel), "Only Bob hears you.")
        XCTAssertEqual(
            Texts.audience(target: "Bob", privacy: .open, channel: channel),
            "For Bob, but everyone on the channel can read it."
        )
        XCTAssertEqual(
            Texts.audience(target: "Bob", privacy: .noKey, channel: channel),
            "Your radio does not know the key of Bob yet."
        )
    }

    func testEveryStateOfAMessageHasItsWords() {
        let states: [ChatMessage.DeliveryState] = [.sending, .received, .heard, .notConfirmed, .noKey, .notSent]
        XCTAssertEqual(Set(states.map { Texts.delivery($0).text }).count, states.count)
        XCTAssertEqual(Texts.delivery(.heard).text, "heard by another node")
        // Only what did not go out is bad news.
        XCTAssertEqual(states.filter { Texts.delivery($0).isBad }, [.noKey, .notSent])

        let heard = ChatMessage(id: 1, from: bobId, text: "hello", delivery: nil)
        XCTAssertEqual(Texts.spoken(heard, canSpeak: true), "waiting to be spoken")
        XCTAssertEqual(Texts.spoken(heard, canSpeak: false), "as text")
        var spoken = heard
        spoken.voice = .theirs
        XCTAssertEqual(Texts.spoken(spoken, canSpeak: true), "in their voice")
        spoken.voice = .neutral
        XCTAssertEqual(Texts.spoken(spoken, canSpeak: true), "in a neutral voice")
        spoken.isUnspoken = true
        XCTAssertEqual(Texts.spoken(spoken, canSpeak: true), "not spoken")

        XCTAssertEqual(Texts.voiceArrived(from: "Bob", bytes: 112), "Voice of Bob arrived, 112 bytes")
    }

    func testTheSizeOfATextIsCountedInBytes() {
        XCTAssertEqual(Texts.bytes(0), "0 bytes")
        XCTAssertEqual(Texts.bytes(1), "1 byte")
        XCTAssertEqual(Texts.bytes(112), "112 bytes")

        XCTAssertEqual(Texts.size(of: "").bytes, "0 of 200 bytes")
        XCTAssertEqual(Texts.size(of: "hello").bytes, "5 of 200 bytes")
        XCTAssertEqual(Texts.size(of: "hello").messages, "in this message")
        // Letters outside the Latin alphabet take two to four bytes each.
        XCTAssertEqual(Texts.size(of: "grüße").bytes, "7 of 200 bytes")
        XCTAssertEqual(Texts.size(of: "你好").bytes, "6 of 200 bytes")
        XCTAssertEqual(Texts.size(of: "😀").bytes, "4 of 200 bytes")
        let full = String(repeating: "a", count: 200)
        XCTAssertEqual(Texts.size(of: full).bytes, "200 of 200 bytes")
        let long = String(repeating: "word ", count: 90)
        XCTAssertEqual(Texts.size(of: long).bytes, "450 bytes")
        XCTAssertEqual(Texts.size(of: long).messages, "in 3 messages")

        // The bar under what is being said starts again with every message that the text fills.
        XCTAssertEqual(Feed.share(ofMessage: 0), 0)
        XCTAssertEqual(Feed.share(ofMessage: 50), 0.25)
        XCTAssertEqual(Feed.share(ofMessage: 200), 1)
        XCTAssertEqual(Feed.share(ofMessage: 250), 0.25)
        XCTAssertEqual(Feed.share(ofMessage: 400), 1)
    }

    func testTheConnectionIsSaidInAFewWords() {
        let connected = RadioState.connected(localNode: annId, channels: [])
        func pill(_ radio: RadioState, _ bluetooth: BluetoothState = .on, hasRadio: Bool = true) -> String {
            Texts.pill(radio: radio, bluetooth: bluetooth, hasRadio: hasRadio, channel: "friends")
        }
        XCTAssertEqual(pill(connected), "Connected, friends")
        XCTAssertEqual(pill(.connecting), "Connecting")
        XCTAssertEqual(pill(.disconnected, .unknown), "Connecting")
        XCTAssertEqual(pill(.reconnecting), "Radio lost, trying again")
        XCTAssertEqual(pill(.failed(.unreachable)), "Radio does not answer")
        XCTAssertEqual(pill(.failed(.firmwareTooOld)), "Radio needs an update")
        // Without Bluetooth nothing else matters.
        XCTAssertEqual(pill(connected, .off), "Bluetooth is off")
        XCTAssertEqual(pill(.connecting, .notAllowed), "Bluetooth is not allowed")
        XCTAssertEqual(pill(.connecting, .missing), "No Bluetooth on this device")
        // And without a radio not even that.
        XCTAssertEqual(pill(.disconnected, .off, hasRadio: false), "Press to choose one")

        XCTAssertNotEqual(Texts.problem(.firmwareTooOld), Texts.problem(.unreachable))
        XCTAssertEqual(Texts.step(0), "Step 1 of 3: Radio")
        XCTAssertEqual(Texts.step(2), "Step 3 of 3: Voice")
    }

    func testSignalStrengthIsShownInFourSteps() {
        func strength(_ signal: Int) -> Int {
            FoundRadio(id: UUID(), name: nil, signal: signal).strength
        }
        XCTAssertEqual(strength(-40), 4)
        XCTAssertEqual(strength(-65), 4)
        XCTAssertEqual(strength(-66), 3)
        XCTAssertEqual(strength(-75), 3)
        XCTAssertEqual(strength(-76), 2)
        XCTAssertEqual(strength(-85), 2)
        XCTAssertEqual(strength(-86), 1)
        XCTAssertEqual(strength(-120), 1)
        // Bluetooth says 127 when it could not measure.
        XCTAssertEqual(strength(127), 0)
        XCTAssertEqual(strength(0), 0)

        XCTAssertEqual(Texts.signal(strength: 4), "Strong signal")
        XCTAssertEqual(Texts.signal(strength: 3), "Good signal")
        XCTAssertEqual(Texts.signal(strength: 2), "Weak signal")
        XCTAssertEqual(Texts.signal(strength: 1), "Weak signal")
        XCTAssertNil(Texts.signal(strength: 0))
    }

    func testAPersonIsDescribedByNumberTimeAndWay() {
        let now: Int64 = 1_800_000_000_000 + 5 * 60_000
        XCTAssertEqual(
            Texts.detail(of: bob, privacy: .encrypted, nowMillis: now),
            "!11111111, heard 5 minutes ago, over 1 other radio"
        )
        // The number is the name of a radio without one, and is not said twice.
        let nameless = RadioNode(id: carolId, name: nil, lastHeard: 1_800_000_000, hops: 0)
        XCTAssertEqual(
            Texts.detail(of: nameless, privacy: .open, nowMillis: now),
            "heard 5 minutes ago, in direct reach"
        )
        XCTAssertEqual(
            Texts.detail(of: nameless, privacy: .noKey, nowMillis: now),
            "heard 5 minutes ago, in direct reach\n"
                + "Your radio does not know its key yet, so nothing can be sent to it alone."
        )
        XCTAssertEqual(
            Texts.detail(of: RadioNode(id: carolId, name: nil), privacy: .noKey, nowMillis: now),
            "Your radio does not know its key yet, so nothing can be sent to it alone."
        )
        XCTAssertEqual(Texts.detail(of: RadioNode(id: carolId, name: nil), privacy: .encrypted, nowMillis: now), "")
    }

    func testTheButtonSaysWhatItDoes() {
        let modes: [TalkMode] = [.waiting, .noMicrophone, .idle, .answer, .held, .handsFree]
        XCTAssertEqual(Set(modes.map(Texts.talkTitle)).count, modes.count)
        XCTAssertEqual(Texts.talkTitle(.idle), "Hold to talk")
        XCTAssertEqual(Texts.talkHint(.idle, audience: "Only Bob hears you.", speaker: nil), "Only Bob hears you.")
        XCTAssertEqual(
            Texts.talkHint(.answer, audience: "Only Bob hears you.", speaker: "Carol"),
            "Carol is speaking. Holding cuts in."
        )
        for mode in modes where mode != .idle {
            XCTAssertNotEqual(Texts.talkHint(mode, audience: "x", speaker: "y"), "x", "\(mode)")
        }
    }

    func testSizesAreSaidAsPhonesSayThem() {
        XCTAssertEqual(Texts.size(bytes: 0), "0 bytes")
        XCTAssertEqual(Texts.size(bytes: 1), "1 byte")
        XCTAssertEqual(Texts.size(bytes: 999), "999 bytes")
        XCTAssertEqual(Texts.size(bytes: 1_000), "1 kB")
        XCTAssertEqual(Texts.size(bytes: 1_499), "1 kB")
        XCTAssertEqual(Texts.size(bytes: 1_500), "2 kB")
        XCTAssertEqual(Texts.size(bytes: 999_499), "999 kB")
        XCTAssertEqual(Texts.size(bytes: 999_500), "1 MB")
        XCTAssertEqual(Texts.size(bytes: 32_349_411), "32 MB")
        XCTAssertEqual(Texts.size(bytes: 142_465_862), "142 MB")
        XCTAssertEqual(Texts.size(bytes: 999_499_999), "999 MB")
        XCTAssertEqual(Texts.size(bytes: 999_500_000), "1.0 GB")
        XCTAssertEqual(Texts.size(bytes: 1_249_999_999), "1.2 GB")
        XCTAssertEqual(Texts.size(bytes: 1_250_000_000), "1.3 GB")
        XCTAssertEqual(Texts.size(bytes: 12_000_000_000), "12.0 GB")

        XCTAssertEqual(Texts.download(bytes: 142_465_862), "Download 142 MB")
        XCTAssertEqual(Texts.progress(percent: 0, total: 142_465_862), "0 bytes of 142 MB")
        XCTAssertEqual(Texts.progress(percent: 40, total: 142_465_862), "57 MB of 142 MB")
        XCTAssertEqual(Texts.progress(percent: 100, total: 142_465_862), "142 MB of 142 MB")
        // Sizes beyond what a phone holds are still counted right.
        XCTAssertEqual(Texts.progress(percent: 50, total: Int64.max / 2), "2305843009.2 GB of 4611686018.4 GB")
        XCTAssertEqual(Texts.percent(7), "7 %")
        XCTAssertEqual(Texts.downloading(percent: 7), "Downloading, 7 %")
        XCTAssertEqual(Texts.hearing(language: "English"), "Speech recognition, English")
        XCTAssertEqual(
            Texts.welcomeModels(bytes: 142_465_862), "142 MB to download, once. After that the app needs no internet."
        )
        let problems: [InstallProblem] = [.noSpace, .network, .wrongContent, .storage]
        XCTAssertEqual(Set(problems.map(Texts.problem)).count, 4)
        XCTAssertEqual(Texts.problem(.network), "The download was interrupted. Trying again continues where it stopped.")
        XCTAssertEqual(Texts.problem(.noSpace), "Not enough free space on this phone.")
        XCTAssertEqual(Texts.problem(.wrongContent), "The server sent a wrong file. It was deleted.")
        XCTAssertEqual(Texts.problem(.storage), "A file could not be read or stored.")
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

        XCTAssertEqual(StoredSettings(defaults).channel, 0)
        XCTAssertFalse(StoredSettings(defaults).isOnboarded)
        StoredSettings(defaults).channel = 3
        StoredSettings(defaults).isOnboarded = true
        XCTAssertEqual(StoredSettings(defaults).channel, 3)
        XCTAssertTrue(StoredSettings(defaults).isOnboarded)

        XCTAssertNil(StoredSettings(defaults).language)
        StoredSettings(defaults).language = "de"
        XCTAssertEqual(StoredSettings(defaults).language, "de")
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
