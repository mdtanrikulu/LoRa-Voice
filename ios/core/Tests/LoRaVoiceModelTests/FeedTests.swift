import LoRaVoiceModel
import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceRadio
import XCTest

final class FeedTests: XCTestCase {
    private let voice = testVoice(1)
    private let anna = NodeId(1)
    private let ben = NodeId(2)

    private func message(_ id: Int) -> ChatMessage {
        ChatMessage(id: id, from: anna, text: "text \(id)", delivery: nil)
    }

    private func keys(_ messages: [ChatMessage], _ voices: [NodeId: KnownVoice]) -> [String] {
        Feed.items(messages, voices: voices).map(\.id)
    }

    func testAVoiceIsShownWhereItArrived() {
        let messages = [message(1), message(2), message(3)]
        XCTAssertEqual(keys(messages, [:]), ["m1", "m2", "m3"])
        // It arrived when message 2 was the newest one.
        XCTAssertEqual(keys(messages, [anna: KnownVoice(profile: voice, since: 2)]), ["m1", "m2", "v1", "m3"])
        XCTAssertEqual(keys(messages, [anna: KnownVoice(profile: voice, since: 3)]), ["m1", "m2", "m3", "v1"])
    }

    func testAVoiceFromBeforeTheConversationComesFirst() {
        let messages = [message(5), message(6)]
        XCTAssertEqual(keys(messages, [anna: KnownVoice(profile: voice, since: 0)]), ["v1", "m5", "m6"])
        XCTAssertEqual(keys([], [ben: KnownVoice(profile: voice, since: 0)]), ["v2"])
    }

    func testVoicesThatArriveTogetherKeepOneOrder() {
        let voices = [ben: KnownVoice(profile: voice, since: 1), anna: KnownVoice(profile: voice, since: 1)]
        XCTAssertEqual(keys([message(1), message(2)], voices), ["m1", "v1", "v2", "m2"])
    }
}

final class TalkModeTests: XCTestCase {
    private let connected = RadioState.connected(localNode: NodeId(1), channels: [])

    private func mode(
        _ radio: RadioState? = nil, sound: SoundState = SoundState(), talk: TalkState = TalkState(),
        canListen: Bool = true
    ) -> TalkMode {
        TalkMode(radio: radio ?? connected, canListen: canListen, talk: talk, sound: sound)
    }

    func testNothingCanBeSaidUntilTheRadioIsConnected() {
        for radio in [RadioState.disconnected, .connecting, .reconnecting, .failed(.unreachable)] {
            // Not even with the microphone locked on: what is said then would go nowhere.
            XCTAssertEqual(mode(radio, talk: TalkState(isHandsFree: true)), .waiting, "\(radio)")
        }
    }

    func testTheButtonSaysWhatTheMicrophoneDoes() {
        XCTAssertEqual(mode(), .idle)
        XCTAssertEqual(mode(talk: TalkState(isHeld: true)), .held)
        XCTAssertEqual(mode(talk: TalkState(isHandsFree: true)), .handsFree)
        // Holding the button of a microphone that is locked on changes nothing that the user has to know.
        XCTAssertEqual(mode(talk: TalkState(isHeld: true, isHandsFree: true)), .held)
    }

    func testWhileAMessageIsSpokenTheButtonOffersToAnswer() {
        let speaking = SoundState(speakingFor: NodeId(2), speaking: 4)
        XCTAssertEqual(mode(sound: speaking), .answer)
        // Speech is cut off as soon as the button is held, and the screen may be a moment ahead of the speaker.
        XCTAssertEqual(mode(sound: speaking, talk: TalkState(isHeld: true)), .held)
    }

    func testWithoutAMicrophoneTheButtonLeadsToTheKeyboard() {
        XCTAssertEqual(mode(canListen: false), .noMicrophone)
        XCTAssertEqual(mode(.reconnecting, canListen: false), .waiting)
    }

    func testWhatTheButtonTakes() {
        XCTAssertEqual([TalkMode.idle, .answer, .held].map(\.canHold), [true, true, true])
        XCTAssertEqual([TalkMode.waiting, .noMicrophone, .handsFree].map(\.canHold), [false, false, false])
        XCTAssertEqual([TalkMode.idle, .answer, .held, .handsFree].map(\.canTalk), [true, true, true, true])
        XCTAssertEqual([TalkMode.waiting, .noMicrophone].map(\.canTalk), [false, false])
        XCTAssertEqual([TalkMode.held, .handsFree].map(\.isLive), [true, true])
        XCTAssertEqual([TalkMode.waiting, .noMicrophone, .idle, .answer].map(\.isLive), [false, false, false, false])
    }
}
