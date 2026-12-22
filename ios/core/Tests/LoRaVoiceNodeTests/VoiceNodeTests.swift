import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceRadio
import XCTest

/// One node, or several over a fake mesh, in virtual time. These are the tests of the Kotlin node, so that both
/// behave alike.
final class VoiceNodeTests: XCTestCase {
    private var world = World()
    private lazy var mesh = FakeMesh(world: world)
    private let neutral = testVoice(0)

    private func person(
        _ id: NodeId,
        voice: VoiceProfile? = nil,
        sharing: Sharing = .nobody,
        canSpeak: Bool = true,
        canListen: Bool = true,
        millisPerMessage: Int64? = 1_000,
        handsFree: Bool = true
    ) -> Person {
        Person(
            mesh,
            id,
            voice: voice,
            sharing: sharing,
            neutral: neutral,
            canSpeak: canSpeak,
            canListen: canListen,
            millisPerMessage: millisPerMessage,
            handsFree: handsFree
        )
    }

    func testTwoPeopleTalkInEachOthersVoices() {
        let annsVoice = testVoice(1)
        let bobsVoice = testVoice(2)
        let ann = person(annId, voice: annsVoice, sharing: .everyone)
        let bob = person(bobId, voice: bobsVoice, sharing: .only([annId]))
        world.settle()
        ann.ear.say("hello bob")
        world.advance(by: 20_000)
        bob.ear.say("hello ann")
        world.advance(by: 20_000)

        // Both held the first message until the voice had arrived.
        XCTAssertEqual(bob.mouth.texts, ["hello bob"])
        XCTAssertEqual(bob.mouth.spoken.single?.voice, annsVoice.embedding())
        XCTAssertEqual(ann.mouth.texts, ["hello ann"])
        XCTAssertEqual(ann.mouth.spoken.single?.voice, bobsVoice.embedding())
        XCTAssertEqual(mesh.sent.count, 6)
        XCTAssertEqual(ann.node.messages.first?.delivery, .heard)
        XCTAssertEqual(ann.node.messages.map(\.from), [nil, bobId])
    }

    func testALostProfileMeansANeutralVoiceUntilALaterRequestSucceeds() {
        let annsVoice = testVoice(1)
        let ann = person(annId, voice: annsVoice, sharing: .everyone)
        let bob = person(bobId)
        world.settle()
        mesh.isLost = { message, _ in message.isProfile }
        ann.ear.say("one")
        world.advance(by: 60_000)
        XCTAssertEqual(bob.mouth.spoken.single?.voice, neutral.embedding())

        // Within the retry delay nothing is asked.
        mesh.isLost = { _, _ in false }
        ann.ear.say("two")
        world.advance(by: 60_000)
        XCTAssertEqual(mesh.sent.filter(\.isRequest).count, 1)

        world.advance(by: 300_000)
        ann.ear.say("three")
        world.advance(by: 60_000)
        ann.ear.say("four")
        world.advance(by: 60_000)
        XCTAssertEqual(bob.mouth.texts, ["one", "two", "three", "four"])
        XCTAssertEqual(bob.mouth.spoken.last?.voice, annsVoice.embedding())
    }

    func testOverALossyMeshEverythingThatArrivesIsSpokenOnceInOrderAndNothingEchoes() {
        var dice = Dice(7)
        mesh.isLost = { _, _ in dice.roll(100) < 30 }
        let voices = [testVoice(1), testVoice(2)]
        let people = [
            person(annId, voice: voices[0], sharing: .everyone),
            person(bobId, voice: voices[1], sharing: .everyone),
        ]
        world.settle()
        for round in 0..<60 {
            people[round % 2].ear.say("message \(round)")
            world.advance(by: 45_000)
        }
        world.advance(by: 60_000)
        for (index, person) in people.enumerated() {
            let other = people[1 - index]
            let received = person.node.messages.filter { $0.from == other.id }.map(\.text)
            XCTAssertEqual(received, person.mouth.texts)
            XCTAssertTrue((15...29).contains(received.count), "30 were sent, and \(received.count) arrived")
            // With this much loss the voice still gets through in three quarters of an hour.
            XCTAssertEqual(person.mouth.spoken.last?.voice, voices[1 - index].embedding())
        }
        XCTAssertEqual(mesh.sent.filter { $0.text != nil }.count, 60)
    }

    func testTheFirstMessageWaitsTenSecondsForAVoiceAndNotLonger() {
        let me = person(annId)
        world.settle()
        me.hear("first")
        me.hear("second")
        world.advance(by: 9_999)
        XCTAssertTrue(me.mouth.spoken.isEmpty)
        world.advance(by: 5_000)
        XCTAssertEqual(me.mouth.texts, ["first", "second"])
        XCTAssertEqual(me.mouth.spoken.first?.at, 10_000)
        XCTAssertEqual(me.mouth.spoken.first?.voice, neutral.embedding())
    }

    func testARefusalEndsTheWaitAtOnce() {
        let me = person(annId)
        world.settle()
        me.hear("first")
        world.advance(by: 4_000)
        me.hear(.profileStatus(.unavailable), from: bobId)
        world.settle()
        XCTAssertEqual(me.mouth.spoken.single?.at, 4_000)
    }

    func testOneWaitingForAVoiceDoesNotHoldUpOthers() {
        let me = person(annId)
        world.settle()
        me.hear("bob 1")
        me.hear(.voiceProfile(testVoice(2)), from: bobId)
        world.advance(by: 5_000)
        me.hear("carol", from: carolId)
        me.hear("bob 2")
        world.advance(by: 2_000)
        XCTAssertEqual(me.mouth.texts, ["bob 1", "bob 2"])
        world.advance(by: 10_000)
        XCTAssertEqual(me.mouth.texts.last, "carol")
    }

    func testAReplyThatComesEarlyCancelsTheRequest() {
        let me = person(annId)
        world.settle()
        me.hear("hi")
        world.advance(by: 100)
        me.hear(.voiceProfile(testVoice(2)), from: bobId)
        world.advance(by: 20_000)
        XCTAssertTrue(mesh.sent.isEmpty)
        XCTAssertEqual(me.mouth.spoken.single?.voice, testVoice(2).embedding())
    }

    func testTurningSharingOffWithdrawsTheVoiceAtTheNextRequest() {
        let me = person(annId, voice: testVoice(1), sharing: .everyone)
        world.settle()
        let request = ControlPacket.profileRequest(ProfileRequest(modelId: 1, knownProfileId: 0))
        me.hear(request, from: bobId)
        world.advance(by: 300_000)
        me.share(SharedVoice(profile: testVoice(1), sharing: .nobody))
        world.settle()
        XCTAssertEqual(mesh.sent.count, 1)
        me.hear(request, from: bobId)
        world.advance(by: 10_000)
        XCTAssertEqual(mesh.sent.first?.packet, .voiceProfile(testVoice(1)))
        XCTAssertEqual(mesh.sent.last?.packet, .profileStatus(.unavailable))
        XCTAssertEqual(mesh.sent.count, 2)
    }

    func testNothingIsSpokenWhileTheUserTalks() {
        let me = person(annId)
        world.settle()
        me.hear("one")
        world.advance(by: 9_500)
        me.ear.begin("well")
        world.settle()
        XCTAssertEqual(me.node.sound.heard, "well")
        world.advance(by: 1_500)
        XCTAssertTrue(me.mouth.spoken.isEmpty)
        me.ear.say("well then")
        world.settle()
        XCTAssertEqual(me.mouth.texts, ["one"])
        XCTAssertNil(me.node.sound.heard)
        XCTAssertEqual(me.node.sound.speakingFor, bobId)
    }

    func testSpeechThatNeverEndsDoesNotBlockMessagesForEver() {
        let me = person(annId)
        world.settle()
        me.ear.begin("hm")
        me.hear("one")
        world.advance(by: 15_000)
        XCTAssertEqual(me.mouth.texts, ["one"])
    }

    func testTheMicrophoneIsOffUntilTheUserAsksForIt() {
        let me = person(annId, handsFree: false)
        world.settle()
        XCTAssertEqual(me.ear.microphones, 0)
        XCTAssertFalse(me.node.sound.isListening)

        me.tell(.talking(true))
        world.settle()
        XCTAssertEqual(me.ear.microphones, 1)
        XCTAssertTrue(me.node.sound.isListening)
        me.ear.begin("on my")
        world.settle()
        XCTAssertEqual(me.node.sound.heard, "on my")

        // Letting go sends what was begun, without waiting for a pause.
        me.tell(.talking(false))
        world.settle()
        XCTAssertEqual(me.ear.microphones, 0)
        XCTAssertFalse(me.node.sound.isListening)
        XCTAssertNil(me.node.sound.heard)
        XCTAssertEqual(me.node.messages.map(\.text), ["on my"])

        me.tell(.handsFree(true))
        world.settle()
        XCTAssertEqual(me.ear.microphones, 1)
        // The button changes nothing while the microphone stays on anyway.
        me.tell(.talking(true))
        me.tell(.talking(false))
        world.settle()
        XCTAssertEqual(me.ear.microphones, 1)
        me.tell(.handsFree(false))
        world.settle()
        XCTAssertEqual(me.ear.microphones, 0)
    }

    func testHoldingTheButtonCutsTheSpeakerOffAndKeepsItQuiet() {
        let me = person(annId, millisPerMessage: 5_000, handsFree: false)
        world.settle()
        me.hear("one")
        me.hear("two")
        world.advance(by: 11_000)
        XCTAssertEqual(me.mouth.texts, ["one"])
        let one = me.node.messages.first
        XCTAssertEqual(me.node.sound.speaking, one?.id)

        me.tell(.talking(true))
        world.settle()
        XCTAssertNil(me.node.sound.speaking)
        XCTAssertNil(me.node.sound.speakingFor)
        world.advance(by: 60_000)
        XCTAssertEqual(me.mouth.texts, ["one"])

        // What was cut off is not repeated by itself, and what waited follows.
        me.tell(.talking(false))
        world.settle()
        XCTAssertEqual(me.mouth.texts, ["one", "two"])
        XCTAssertFalse(me.node.messages.contains(where: \.isUnspoken))
    }

    func testAMessageIsSpokenAgainOnRequestBeforeTheOnesThatWait() throws {
        let me = person(annId, millisPerMessage: 1_000)
        world.settle()
        me.hear("one")
        world.advance(by: 15_000)
        XCTAssertEqual(me.mouth.texts, ["one"])
        let one = try XCTUnwrap(me.node.messages.single)
        XCTAssertEqual(one.voice, .neutral)

        // The second is being spoken and the third waits when the user asks for the first again.
        me.hear("two")
        me.hear("three")
        world.settle()
        me.tell(.speakAgain(id: one.id))
        // Asking twice does not speak it twice.
        me.tell(.speakAgain(id: one.id))
        me.tell(.speakAgain(id: -1))
        world.advance(by: 15_000)
        XCTAssertEqual(me.mouth.texts, ["one", "two", "one", "three"])

        // The user's own messages are not spoken.
        me.tell(.send("mine"))
        world.settle()
        me.tell(.speakAgain(id: try XCTUnwrap(me.node.messages.last).id))
        world.advance(by: 15_000)
        XCTAssertEqual(me.mouth.spoken.count, 4)
    }

    func testAVoiceThatArrivesIsShownAndNoLongerWhenItIsGone() throws {
        let bobsVoice = testVoice(2)
        let ann = person(annId)
        let bob = person(bobId, voice: bobsVoice, sharing: .everyone)
        world.settle()
        XCTAssertTrue(ann.node.voices.isEmpty)

        bob.ear.say("hello ann")
        world.advance(by: 30_000)
        let heard = try XCTUnwrap(ann.node.messages.single)
        XCTAssertEqual(ann.node.voices[bobId], KnownVoice(profile: bobsVoice, since: heard.id))
        XCTAssertEqual(heard.voice, .theirs)
        // Nobody asked for the voice of Ann, and she shares none.
        XCTAssertTrue(bob.node.voices.isEmpty)

        // A voice that is not confirmed for too long is forgotten, and the next message tells.
        mesh.isLost = { _, _ in true }
        world.advance(by: ProfileTiming.profileMaxAge)
        ann.hear("anyone", from: bobId)
        world.advance(by: 30_000)
        XCTAssertTrue(ann.node.voices.isEmpty)
        XCTAssertEqual(ann.node.messages.last?.voice, .neutral)
    }

    func testPausingStopsTheMicrophoneAndTheSpeaker() {
        let me = person(annId)
        world.settle()
        XCTAssertTrue(me.node.sound.isListening)

        me.tell(.paused(true))
        world.settle()
        XCTAssertEqual(me.ear.microphones, 0)
        XCTAssertFalse(me.node.sound.isListening)
        me.hear("wait")
        world.advance(by: 30_000)
        XCTAssertTrue(me.mouth.spoken.isEmpty)

        me.tell(.paused(false))
        world.settle()
        XCTAssertEqual(me.ear.microphones, 1)
        XCTAssertEqual(me.mouth.texts, ["wait"])
    }

    func testFailuresAreShownAndOvercome() {
        let me = person(annId)
        me.ear.failures = 1
        me.mouth.failures = 1
        world.settle()
        XCTAssertEqual(me.node.sound.problem, .listeningFailed)
        world.advance(by: VoiceNode.retryListening + 1)
        XCTAssertTrue(me.node.sound.isListening)
        XCTAssertNil(me.node.sound.problem)

        me.hear("one")
        world.advance(by: 11_000)
        XCTAssertEqual(me.node.sound.problem, .speakingFailed)
        me.hear("two")
        world.advance(by: 2_000)
        XCTAssertEqual(me.mouth.texts, ["two"])
        XCTAssertNil(me.node.sound.problem)
    }

    func testAMissingModelIsNotTakenForABrokenMicrophone() {
        let me = person(annId)
        me.ear.isModelMissing = true
        world.settle()
        XCTAssertEqual(me.node.sound.problem, .hearingModelMissing)
        me.ear.isModelMissing = false
        world.advance(by: VoiceNode.retryListening + 1)
        XCTAssertTrue(me.node.sound.isListening)
        XCTAssertNil(me.node.sound.problem)
    }

    func testAMessageToThisNodeAloneIsMarked() {
        let me = person(annId)
        world.settle()
        me.hear("psst", isDirect: true)
        me.hear("all of you")
        world.settle()
        XCTAssertEqual(me.node.messages.map(\.isDirect), [true, false])
    }

    func testMessagesWaitWhileThePhoneMayNotSpeakAndTheRadioGoesOn() {
        let me = person(annId)
        world.settle()
        me.mouth.isBlocked = true
        me.hear("one")
        world.advance(by: 60_000)
        me.hear("two")
        me.tell(.send("busy"))
        world.settle()
        XCTAssertTrue(me.node.sound.isBlocked)
        XCTAssertNil(me.node.sound.speakingFor)
        XCTAssertTrue((10...12).contains(me.mouth.attempts), "\(me.mouth.attempts) attempts")
        XCTAssertEqual(mesh.sent.last?.text, "busy")

        me.mouth.isBlocked = false
        world.advance(by: VoiceNode.retrySpeaking + 2_500)
        XCTAssertEqual(me.mouth.texts, ["one", "two"])
        XCTAssertFalse(me.node.sound.isBlocked)
        XCTAssertFalse(me.node.messages.contains(where: \.isUnspoken))
    }

    func testAMessageThatACallInterruptsIsRepeated() {
        let me = person(annId)
        world.settle()
        me.hear("one")
        world.advance(by: 10_500)
        me.mouth.isBlocked = true
        world.advance(by: 20_000)
        me.mouth.isBlocked = false
        world.advance(by: VoiceNode.retrySpeaking + 1_000)
        XCTAssertEqual(me.mouth.texts, ["one", "one"])
        world.advance(by: 60_000)
        XCTAssertEqual(me.mouth.spoken.count, 2)
    }

    func testMessagesThatWaitedTooLongAreMarkedAndNotSpoken() {
        let me = person(annId)
        world.settle()
        me.mouth.isBlocked = true
        me.hear("old")
        world.advance(by: 200_000)
        me.hear("new")
        world.advance(by: VoiceNode.maxDelay - 200_000 + VoiceNode.retrySpeaking)
        XCTAssertEqual(me.node.messages.map(\.isUnspoken), [true, false])

        me.mouth.isBlocked = false
        world.advance(by: VoiceNode.retrySpeaking + 2_000)
        XCTAssertEqual(me.mouth.texts, ["new"])

        me.mouth.isBlocked = true
        me.hear("last")
        world.advance(by: VoiceNode.maxDelay + VoiceNode.retrySpeaking)
        XCTAssertEqual(me.node.messages.last?.isUnspoken, true)
        XCTAssertFalse(me.node.sound.isBlocked)
    }

    func testTheQueueStaysBoundedWhileThePhoneMayNotSpeak() {
        let me = person(annId)
        world.settle()
        me.mouth.isBlocked = true
        for number in 0..<40 {
            me.hear("message \(number)")
            world.advance(by: 1_000)
        }
        me.mouth.isBlocked = false
        world.advance(by: 60_000)
        XCTAssertEqual(me.mouth.texts, (20..<40).map { "message \($0)" })
        XCTAssertEqual(me.node.messages.filter(\.isUnspoken).count, 20)
    }

    func testAMessageThatCannotBePreparedDoesNotEndTheNode() {
        let me = person(annId)
        world.settle()
        me.mouth.preparationFailures = 1
        me.hear("one")
        world.advance(by: 11_000)
        XCTAssertEqual(me.node.sound.problem, .speakingFailed)
        XCTAssertEqual(me.node.messages.single?.isUnspoken, true)
        me.hear("two")
        world.advance(by: 2_000)
        XCTAssertEqual(me.mouth.texts, ["two"])
    }

    func testAMessageWithoutConnectionIsNotSent() {
        let me = person(annId)
        world.settle()
        me.radio.state = .reconnecting
        me.tell(.send("anyone?"))
        world.settle()
        XCTAssertEqual(me.node.messages.single?.delivery, .notSent)

        me.radio.state = .connected(localNode: annId, channels: [])
        me.tell(.send("alone?"))
        world.settle()
        XCTAssertEqual(me.node.messages.last?.delivery, .sending)
        world.advance(by: 2_000)
        XCTAssertEqual(me.node.messages.last?.delivery, .notConfirmed)
    }

    func testLongSpeechBecomesSeveralMessagesInOrder() {
        let me = person(annId)
        world.settle()
        let text = (1...80).map { "word\($0)" }.joined(separator: " ")
        me.tell(.send(text))
        world.advance(by: 10_000)
        let parts = mesh.sent.compactMap(\.text)
        XCTAssertGreaterThan(parts.count, 1)
        XCTAssertTrue(parts.allSatisfy { $0.utf8.count <= 200 })
        XCTAssertEqual(parts.joined(separator: " "), text)
    }

    func testANodeThatCannotSpeakAsksForNoVoicesButSharesItsOwn() {
        let me = person(annId, voice: testVoice(1), sharing: .everyone, canSpeak: false)
        world.settle()
        me.hear("hi")
        world.advance(by: 60_000)
        XCTAssertTrue(mesh.sent.isEmpty)
        XCTAssertEqual(me.node.messages.single?.text, "hi")
        me.hear(.profileRequest(ProfileRequest(modelId: 1, knownProfileId: 0)), from: bobId)
        world.advance(by: 2_000)
        XCTAssertEqual(mesh.sent.single?.isProfile, true)
    }

    func testWithoutWhatItSpeaksWithTheNodeIsATextOnlyNodeUntilThatArrives() {
        let ann = person(annId, voice: testVoice(1), sharing: .everyone)
        let me = person(bobId)
        me.tell(.mouth(isReady: false))
        world.settle()
        XCTAssertFalse(me.node.canSpeak)
        ann.ear.say("one")
        world.advance(by: 60_000)
        // Shown and not spoken, which is nothing to mark, and nobody is asked for a voice.
        XCTAssertEqual(me.node.messages.single?.text, "one")
        XCTAssertEqual(me.node.messages.single?.isUnspoken, false)
        XCTAssertTrue(me.mouth.texts.isEmpty)
        XCTAssertFalse(mesh.sent.contains(where: \.isRequest))
        XCTAssertNil(me.node.wakeAt)

        me.tell(.mouth(isReady: true))
        XCTAssertTrue(me.node.canSpeak)
        world.advance(by: 60_000)
        // What came before is not made up for.
        XCTAssertTrue(me.mouth.texts.isEmpty)
        ann.ear.say("two")
        world.advance(by: 60_000)
        XCTAssertEqual(me.mouth.texts, ["two"])
        XCTAssertEqual(me.mouth.spoken.single?.voice, testVoice(1).embedding())
    }

    func testWhatWaitsToBeSpokenIsGivenUpWhenThePhoneCanNoLongerSpeak() throws {
        let me = person(annId, millisPerMessage: 5_000)
        world.settle()
        me.hear("one")
        world.advance(by: 11_000)
        me.hear("two")
        me.hear("three", from: carolId)
        world.settle()
        XCTAssertEqual(me.node.sound.speaking, me.node.messages.first?.id)
        me.tell(.mouth(isReady: false))
        // The one that was being spoken is cut off, and all three are marked.
        XCTAssertNil(me.node.sound.speaking)
        XCTAssertNil(me.node.sound.speakingFor)
        XCTAssertTrue(me.effects.contains { if case .stopSpeaking = $0 { return true } else { return false } })
        XCTAssertEqual(me.node.messages.map(\.isUnspoken), [true, true, true])
        world.advance(by: 120_000)
        XCTAssertEqual(me.mouth.texts, ["one"])
        XCTAssertNil(me.node.wakeAt)

        // Asked for by hand, they are spoken once the phone can speak again, and not before.
        me.tell(.speakAgain(id: try XCTUnwrap(me.node.messages.last?.id)))
        world.advance(by: 60_000)
        XCTAssertEqual(me.mouth.texts, ["one"])
        me.tell(.mouth(isReady: true))
        me.tell(.speakAgain(id: try XCTUnwrap(me.node.messages.last?.id)))
        world.advance(by: 60_000)
        XCTAssertEqual(me.mouth.texts, ["one", "three"])
        XCTAssertEqual(me.node.messages.map(\.isUnspoken), [true, true, false])
    }

    func testAPhoneThatCannotSpeakNowForgetsThatSpeakingFailedOrWasBlocked() {
        let me = person(annId)
        world.settle()
        me.mouth.isBlocked = true
        me.hear("one")
        world.advance(by: 20_000)
        XCTAssertTrue(me.node.sound.isBlocked)
        me.tell(.mouth(isReady: false))
        XCTAssertFalse(me.node.sound.isBlocked)
        XCTAssertNil(me.node.wakeAt)
        let attempts = me.mouth.attempts
        world.advance(by: 120_000)
        XCTAssertEqual(me.mouth.attempts, attempts)

        me.mouth.isBlocked = false
        me.mouth.failures = 1
        me.tell(.mouth(isReady: true))
        me.hear("two")
        world.advance(by: 20_000)
        XCTAssertEqual(me.node.sound.problem, .speakingFailed)
        me.tell(.mouth(isReady: false))
        XCTAssertNil(me.node.sound.problem)
    }

    func testWithoutAMicrophoneEverythingElseWorks() {
        let me = person(annId, canListen: false)
        world.settle()
        XCTAssertFalse(me.node.canListen)
        me.tell(.send("typed"))
        me.hear("heard")
        world.advance(by: 12_000)
        XCTAssertEqual(mesh.sent.first?.text, "typed")
        XCTAssertEqual(me.mouth.texts, ["heard"])
    }

    func testABacklogKeepsTheNewestMessages() {
        let me = person(annId, millisPerMessage: nil)
        world.settle()
        me.hear("first")
        world.advance(by: 10_001)
        XCTAssertEqual(me.mouth.texts, ["first"])
        // It is still being spoken when forty more arrive.
        for number in 0..<40 {
            me.hear("message \(number)")
        }
        world.settle()
        me.mouth.release()
        world.advance(by: 1_000)
        XCTAssertEqual(me.mouth.texts, ["first"] + (20..<40).map { "message \($0)" })
        XCTAssertEqual(me.node.messages.filter(\.isUnspoken).count, 40 - VoiceNode.maxUnspoken)
    }

    func testControlCharactersAreNotShownAndOwnOrImpossibleMessagesAreIgnored() throws {
        let me = person(annId)
        world.settle()
        me.hear("a\u{07}b\u{202E}c")
        me.hear("me", from: annId)
        me.hear("nobody", from: NodeId(0))
        me.hear("everybody", from: .broadcast)
        me.hear("\u{0}")
        world.settle()
        let shown = try XCTUnwrap(me.node.messages.single).text
        XCTAssertFalse(shown.unicodeScalars.contains { $0 == "\u{07}" || $0 == "\u{202E}" })
    }

    func testMessagesThatWaitedInTheRadioAreNotLost() {
        let me = person(annId)
        me.radio.state = .connecting
        world.settle()
        me.hear("too early to know who I am")
        world.settle()
        me.radio.state = .connected(localNode: annId, channels: [])
        me.hear("in time")
        world.settle()
        XCTAssertEqual(me.node.messages.map(\.text), ["in time"])
    }

    func testWhatIsSaidToOnePersonReachesThatPersonAlone() {
        let ann = person(annId)
        let bob = person(bobId)
        let carol = person(carolId)
        world.settle()
        ann.tell(.talkTo(bobId))
        ann.ear.say("only for you")
        world.settle()
        ann.tell(.send("typed for you"))
        world.advance(by: 20_000)
        XCTAssertEqual(bob.node.messages.map(\.text), ["only for you", "typed for you"])
        XCTAssertTrue(bob.node.messages.allSatisfy(\.isDirect))
        XCTAssertTrue(carol.node.messages.isEmpty)
        XCTAssertEqual(ann.node.messages.map(\.to), [bobId, bobId])
        XCTAssertTrue(ann.node.messages.allSatisfy { $0.delivery == .received })

        ann.tell(.talkTo(nil))
        ann.ear.say("for everyone")
        world.advance(by: 20_000)
        XCTAssertEqual(carol.node.messages.single?.text, "for everyone")
        XCTAssertEqual(bob.node.messages.last?.isDirect, false)
        XCTAssertEqual(ann.node.messages.last?.to, .some(nil))
        XCTAssertEqual(ann.node.messages.last?.delivery, .heard)
    }

    func testASentenceGoesToWhomItWasBegunFor() {
        let ann = person(annId)
        let bob = person(bobId)
        let carol = person(carolId)
        world.settle()
        ann.tell(.talkTo(bobId))
        ann.ear.begin("between you and")
        world.settle()
        // The user turns to everyone before the sentence is over.
        ann.tell(.talkTo(nil))
        ann.ear.say("between you and me")
        ann.ear.say("hello all")
        world.advance(by: 20_000)
        XCTAssertEqual(ann.node.messages.map(\.to), [bobId, nil])
        XCTAssertEqual(carol.node.messages.map(\.text), ["hello all"])
        XCTAssertEqual(bob.node.messages.map(\.text), ["between you and me", "hello all"])
    }

    func testASentenceForEveryoneDoesNotBecomePrivateAtItsEnd() {
        let ann = person(annId)
        let carol = person(carolId)
        world.settle()
        ann.ear.begin("hello")
        world.settle()
        ann.tell(.talkTo(bobId))
        ann.ear.say("hello all")
        world.advance(by: 20_000)
        XCTAssertEqual(ann.node.messages.single?.to, .some(nil))
        XCTAssertEqual(carol.node.messages.single?.text, "hello all")
    }

    func testAMessageThatOthersPassedOnIsReceivedWhenItsReceiverSaysSo() {
        let ann = person(annId)
        _ = person(bobId)
        ann.radio.receiverDelay = 30_000
        world.settle()
        ann.tell(.talkTo(bobId))
        ann.tell(.send("far away"))
        world.advance(by: 10_000)
        XCTAssertEqual(ann.node.messages.single?.delivery, .heard)
        world.advance(by: 30_000)
        XCTAssertEqual(ann.node.messages.single?.delivery, .received)
    }

    func testAMessageForSomebodyOutOfReachIsNotCalledReceived() {
        let ann = person(annId)
        world.settle()
        ann.tell(.talkTo(bobId))
        ann.tell(.send("anybody there"))
        world.advance(by: 20_000)
        XCTAssertEqual(ann.node.messages.single?.delivery, .notConfirmed)

        // A radio in between repeats it, which tells nothing about the receiver.
        mesh.relays = 1
        ann.tell(.send("and now"))
        world.advance(by: VoiceNode.receiverWait * 2)
        XCTAssertEqual(ann.node.messages.last?.delivery, .heard)
    }

    func testAMessageForANodeWithoutAKnownKeySaysWhyItDidNotGoOut() {
        let ann = person(annId)
        let bob = person(bobId)
        ann.radio.withoutKey.insert(bobId)
        world.settle()
        ann.tell(.talkTo(bobId))
        ann.tell(.send("psst"))
        world.advance(by: 20_000)
        XCTAssertEqual(ann.node.messages.single?.delivery, .noKey)
        XCTAssertTrue(bob.node.messages.isEmpty)
        XCTAssertTrue(mesh.sent.isEmpty)
    }

    func testNobodyTalksToThemselvesOrToEveryoneAlone() {
        let ann = person(annId)
        world.settle()
        ann.tell(.talkTo(annId))
        XCTAssertNil(ann.node.target)
        ann.tell(.talkTo(.broadcast))
        XCTAssertNil(ann.node.target)
        ann.tell(.talkTo(bobId))
        XCTAssertEqual(ann.node.target, bobId)
    }
}
