import Foundation
import LoRaVoiceModel
import LoRaVoiceNode
import LoRaVoiceProtocol
@testable import LoRaVoiceRadio
import XCTest

extension Desk {
    /// A control packet of the protocol, sent to this node alone.
    func control(_ packet: ControlPacket, from: NodeId, id: UInt32 = 88) -> MeshWire.FromRadio {
        var mesh = MeshWire.MeshPacket()
        mesh.from = from.raw
        mesh.to = annId.raw
        mesh.id = id
        // Bob has a key, so only what was encrypted for this node alone is taken for his.
        mesh.pkiEncrypted = true
        mesh.decoded = MeshWire.Data(port: MeshWire.Port.privateApp, payload: packet.bytes)
        return .packet(mesh)
    }

    /// The control packets that the app wrote to the radio.
    var controls: [ControlPacket] {
        link.written.compactMap { message in
            guard case .packet(let packet) = message, let data = packet.decoded,
                  data.port == MeshWire.Port.privateApp
            else {
                return nil
            }
            return ControlPacket.parse(data.payload)
        }
    }

    /// Bob asks for the voice of the user, long enough after the last time to be answered again, and time
    /// passes for the answer.
    func askForVoice(id: UInt32) {
        waker.advance(by: 600_000)
        feed(control(.profileRequest(ProfileRequest(modelId: 1, knownProfileId: 0)), from: bobId, id: id))
        waker.advance(by: 5_000)
    }

    var backbone: URL {
        URL(fileURLWithPath: "/models/voice-model/backbone.gguf")
    }

    var decoder: URL {
        URL(fileURLWithPath: "/models/voice-model/decoder.gguf")
    }
}

/// Speaking, and the user's own voice.
final class VoiceTests: XCTestCase {
    private let voice = (0..<192).map { Float(sin(Double($0) * 0.3)) }

    // MARK: - Speaking

    func testAMessageIsSpokenWithTheModelOfTheVoices() throws {
        let desk = Desk(speech: .ready)
        desk.connect()
        XCTAssertTrue(desk.model.canSpeak)
        XCTAssertTrue(desk.model.hasModels)
        desk.feed(desk.text("hello", from: bobId))
        // Bob is asked for his voice, and the message waits for it, but not for long.
        desk.waker.advance(by: 5_000)
        XCTAssertEqual(desk.controls, [.profileRequest(ProfileRequest(modelId: 1, knownProfileId: 0))])
        XCTAssertTrue(desk.mouth.asked.isEmpty)
        desk.waker.advance(by: 10_000)
        let neutral = testVoiceModel.neutralVoice.embedding()
        XCTAssertEqual(
            desk.mouth.asked, [.speak(1, "hello", voice: neutral, backbone: desk.backbone, decoder: desk.decoder)])
        let id = try XCTUnwrap(desk.model.messages.last?.id)
        XCTAssertEqual(desk.model.sound.speaking, id)
        XCTAssertEqual(desk.model.sound.speakingFor, bobId)
        XCTAssertEqual(desk.model.messages.last?.voice, .neutral)

        let before = desk.changes
        desk.mouth.report?(.spoken(utterance: 1, .finished))
        XCTAssertNil(desk.model.sound.speaking)
        XCTAssertGreaterThan(desk.changes, before)
        XCTAssertEqual(desk.model.messages.last?.isUnspoken, false)
    }

    func testAMessageIsSpokenInTheVoiceOfItsSender() {
        let desk = Desk(speech: .ready)
        desk.connect()
        desk.feed(desk.text("hello", from: bobId))
        desk.waker.advance(by: 5_000)
        desk.feed(desk.control(.voiceProfile(testVoice(7)), from: bobId))
        desk.waker.advance(by: 1_000)
        XCTAssertEqual(
            desk.mouth.asked,
            [.speak(1, "hello", voice: testVoice(7).embedding(), backbone: desk.backbone, decoder: desk.decoder)])
        XCTAssertEqual(desk.model.messages.last?.voice, .theirs)
        XCTAssertNotNil(desk.model.voices[bobId])
    }

    func testNumbersAreReadInTheLanguageThatTheUserSpeaks() {
        let settings = FakeSettings()
        settings.language = "de"
        let desk = Desk(settings: settings, installed: ["en", "de"], speech: .ready)
        desk.connect()
        desk.feed(desk.text("21 Meter \u{1F44D}", from: bobId))
        desk.waker.advance(by: 15_000)
        XCTAssertEqual(desk.mouth.spoken.map(\.text), ["einundzwanzig Meter"])
        desk.mouth.report?(.spoken(utterance: 1, .finished))

        desk.model.setLanguage("en")
        desk.feed(desk.text("3 of 21", from: bobId, id: 78))
        desk.waker.advance(by: 15_000)
        XCTAssertEqual(desk.mouth.spoken.map(\.text), ["einundzwanzig Meter", "three of twenty-one"])
        // What the screen shows is what was sent.
        XCTAssertEqual(desk.model.messages.map(\.text), ["21 Meter \u{1F44D}", "3 of 21"])
    }

    func testWithoutTheModelOfTheVoicesMessagesAreShownAndNobodyIsAskedForAVoice() {
        let desk = Desk(speech: .modelMissing)
        desk.connect()
        XCTAssertFalse(desk.model.canSpeak)
        XCTAssertFalse(desk.model.hasModels)
        XCTAssertTrue(desk.model.hasHearing)
        XCTAssertEqual(desk.model.missingModels.map(\.name), ["voice-model"])
        XCTAssertEqual(desk.model.voiceAvailability, .modelMissing)
        desk.feed(desk.text("one", from: bobId))
        desk.waker.advance(by: 30_000)
        XCTAssertEqual(desk.model.messages.map(\.text), ["one"])
        XCTAssertEqual(desk.model.messages.map(\.isUnspoken), [false])
        XCTAssertTrue(desk.mouth.asked.isEmpty)
        XCTAssertTrue(desk.controls.isEmpty)

        // The model arrives.
        desk.model.downloadModels()
        XCTAssertEqual(desk.shelf.asked, [.download(["voice-model"])])
        desk.shelf.installed.insert("voice-model")
        desk.shelf.report?(.idle)
        XCTAssertTrue(desk.model.canSpeak)
        XCTAssertTrue(desk.model.hasModels)
        XCTAssertEqual(desk.model.voiceAvailability, .ready)
        desk.feed(desk.text("two", from: bobId, id: 78))
        desk.waker.advance(by: 30_000)
        XCTAssertEqual(desk.mouth.spoken.map(\.text), ["two"])
        XCTAssertEqual(desk.controls.count, 1)
    }

    func testAPhoneThatCannotRunTheEngineNeedsNoModelForIt() {
        let desk = Desk(speech: .unsupported)
        desk.connect()
        XCTAssertFalse(desk.model.canSpeak)
        XCTAssertFalse(desk.model.isVoiceModelUsable)
        XCTAssertTrue(desk.model.missingModels.isEmpty)
        XCTAssertTrue(desk.model.hasModels)
        XCTAssertEqual(desk.model.voiceAvailability, .unsupported)
        desk.model.recordVoice()
        desk.model.toggleSample("Hello.")
        XCTAssertTrue(desk.recorder.asked.isEmpty)
        XCTAssertTrue(desk.mouth.asked.isEmpty)
    }

    func testDeletingTheModelOfTheVoicesLetsGoOfItFirst() {
        let desk = Desk(speech: .ready)
        desk.connect()
        desk.feed(desk.text("one", from: bobId))
        desk.waker.advance(by: 15_000)
        desk.mouth.clear()
        desk.model.deleteModel(testVoiceModel)
        // What is being spoken ends, and then the mouth lets go of the model, before the files are gone.
        XCTAssertEqual(desk.mouth.asked, [.stop(1), .close])
        XCTAssertEqual(desk.shelf.asked, [.delete("voice-model")])
        XCTAssertFalse(desk.model.canSpeak)
        XCTAssertNil(desk.model.sound.speaking)
        XCTAssertEqual(desk.model.messages.map(\.isUnspoken), [true])
        // What the mouth still says of what it was speaking is of no interest.
        desk.mouth.report?(.spoken(utterance: 1, .failed))
        XCTAssertNil(desk.model.sound.problem)
        XCTAssertEqual(desk.model.missingModels.map(\.name), ["voice-model"])
    }

    func testHoldingTheButtonStopsTheMouth() {
        let desk = Desk(speech: .ready)
        desk.connect()
        desk.feed(desk.text("one", from: bobId))
        desk.waker.advance(by: 15_000)
        desk.mouth.clear()
        desk.model.setTalking(true)
        XCTAssertEqual(desk.mouth.asked, [.stop(1)])
        // A report that was on its way is not taken for the end of anything else.
        desk.mouth.report?(.spoken(utterance: 1, .finished))
        desk.mouth.report?(.spoken(utterance: 0, .failed))
        desk.mouth.report?(.spoken(utterance: -1, .failed))
        desk.mouth.report?(.sound(utterance: 1))
        XCTAssertNil(desk.model.sound.problem)
        XCTAssertEqual(desk.model.sample, .idle(problem: nil))
    }

    func testAMouthThatFailsOrMayNotSpeakIsShown() {
        let desk = Desk(speech: .ready)
        desk.connect()
        desk.feed(desk.text("one", from: bobId))
        desk.waker.advance(by: 15_000)
        desk.mouth.report?(.spoken(utterance: 1, .failed))
        XCTAssertEqual(desk.model.sound.problem, .speakingFailed)
        XCTAssertEqual(desk.model.messages.map(\.isUnspoken), [true])

        desk.feed(desk.text("two", from: bobId, id: 78))
        desk.waker.advance(by: 5_000)
        XCTAssertEqual(desk.mouth.spoken.map(\.utterance), [1, 2])
        desk.mouth.report?(.spoken(utterance: 2, .blocked))
        XCTAssertTrue(desk.model.sound.isBlocked)
        // It is tried again.
        desk.waker.advance(by: VoiceNode.retrySpeaking + 1_000)
        XCTAssertEqual(desk.mouth.spoken.map(\.text), ["one", "two", "two"])
    }

    // MARK: - Hearing the own voice

    func testTheUserHearsASentenceInTheirVoice() {
        let desk = Desk(speech: .ready, voice: testVoice(5))
        XCTAssertEqual(desk.model.ownVoice, testVoice(5))
        var before = desk.changes
        desk.model.toggleSample("Hello, 2 of you.")
        XCTAssertEqual(desk.model.sample, .preparing)
        XCTAssertGreaterThan(desk.changes, before)
        XCTAssertEqual(
            desk.mouth.asked,
            [
                .speak(
                    -1, "Hello, two of you.", voice: testVoice(5).embedding(), backbone: desk.backbone,
                    decoder: desk.decoder)
            ])
        before = desk.changes
        desk.mouth.report?(.sound(utterance: -1))
        XCTAssertEqual(desk.model.sample, .speaking)
        XCTAssertGreaterThan(desk.changes, before)
        before = desk.changes
        desk.mouth.report?(.spoken(utterance: -1, .finished))
        XCTAssertEqual(desk.model.sample, .idle(problem: nil))
        XCTAssertGreaterThan(desk.changes, before)

        // The next one has a number of its own, and pressing again stops it.
        desk.mouth.clear()
        desk.model.toggleSample("Hello.")
        desk.model.toggleSample("Hello.")
        XCTAssertEqual(desk.mouth.asked.count, 2)
        XCTAssertEqual(desk.mouth.asked.last, .stop(-2))
        XCTAssertEqual(desk.model.sample, .idle(problem: nil))
        // What the mouth says of the one that was stopped is not about the next one.
        desk.model.toggleSample("Hello.")
        desk.mouth.report?(.spoken(utterance: -2, .failed))
        desk.mouth.report?(.sound(utterance: -2))
        XCTAssertEqual(desk.model.sample, .preparing)
        desk.mouth.report?(.spoken(utterance: -3, .blocked))
        XCTAssertEqual(desk.model.sample, .idle(problem: .blocked))
        desk.model.toggleSample("Hello.")
        desk.mouth.report?(.spoken(utterance: -4, .failed))
        XCTAssertEqual(desk.model.sample, .idle(problem: .failed))
    }

    func testWithoutAVoiceOrWithoutTheModelThereIsNothingToHear() {
        let none = Desk(speech: .ready)
        none.model.toggleSample("Hello.")
        XCTAssertTrue(none.mouth.asked.isEmpty)
        XCTAssertEqual(none.model.sample, .idle(problem: nil))

        let missing = Desk(speech: .modelMissing, voice: testVoice(5))
        missing.model.toggleSample("Hello.")
        XCTAssertTrue(missing.mouth.asked.isEmpty)

        // A sentence with nothing to say in it is none.
        let ready = Desk(speech: .ready, voice: testVoice(5))
        ready.model.toggleSample("\u{1F44D}")
        XCTAssertTrue(ready.mouth.asked.isEmpty)
        XCTAssertEqual(ready.model.sample, .idle(problem: nil))
    }

    func testAVoiceOfAnotherModelIsNotTheUsers() {
        let other = VoiceProfile.encode(modelId: 2, embedding: [Float](repeating: 0.1, count: 192))
        let desk = Desk(speech: .ready, voice: other)
        XCTAssertNil(desk.model.ownVoice)
    }

    // MARK: - Recording

    private func recorded(_ desk: Desk, seconds: Int = 10) {
        desk.model.recordVoice()
        desk.model.finishRecording()
        desk.recorder.report?(.recorded([Float](repeating: 0.1, count: seconds * 16_000)))
    }

    func testARecordingBecomesTheVoiceOfTheUser() throws {
        let desk = Desk(speech: .ready)
        desk.connect()
        desk.model.setHandsFree(true)
        desk.ear.report?(.microphone(isOn: true))
        desk.ear.clear()

        desk.model.recordVoice()
        XCTAssertEqual(desk.recorder.asked, [.record])
        XCTAssertEqual(desk.model.recording, .recording(seconds: 0, level: 0, levels: []))
        // The station lets go of the microphone meanwhile.
        XCTAssertEqual(desk.ear.asked, [.wantMicrophone(false)])
        desk.model.recordVoice()
        XCTAssertEqual(desk.recorder.asked, [.record])

        let before = desk.changes
        desk.recorder.report?(.progress(seconds: 0, level: 0.25))
        desk.recorder.report?(.progress(seconds: 0, level: 0.5))
        XCTAssertEqual(desk.model.recording, .recording(seconds: 0, level: 0.5, levels: [0.25, 0.5]))
        XCTAssertEqual(desk.changes, before + 2)
        for report in 2..<130 {
            desk.recorder.report?(.progress(seconds: report / 10, level: Float(report)))
        }
        // The newest hundred, each at its place in the ring.
        guard case .recording(let seconds, let level, let levels) = desk.model.recording else {
            return XCTFail("not recording")
        }
        XCTAssertEqual(seconds, 12)
        XCTAssertEqual(level, 129)
        XCTAssertEqual(levels.count, 100)
        XCTAssertEqual(levels[29], 129)
        XCTAssertEqual(levels[30], 30)
        XCTAssertEqual(levels[0], 100)

        desk.model.finishRecording()
        XCTAssertEqual(desk.recorder.asked, [.record, .finish])
        desk.recorder.report?(.recorded([Float](repeating: 0.1, count: 160_000)))
        XCTAssertEqual(desk.model.recording, .computing)
        let encoder = URL(fileURLWithPath: "/models/voice-model/encoder.gguf")
        XCTAssertEqual(desk.mouth.asked, [.makeVoice(samples: 160_000, encoder: encoder)])
        // It cannot be thrown away any more, and nothing else begins.
        desk.model.cancelRecording()
        desk.model.recordVoice()
        desk.model.deleteVoice()
        XCTAssertEqual(desk.model.recording, .computing)
        XCTAssertEqual(desk.ear.asked, [.wantMicrophone(false)])

        desk.mouth.report?(.voice(voice))
        let profile = try XCTUnwrap(VoiceProfile.encode(modelId: 1, embedding: voice))
        XCTAssertEqual(desk.model.ownVoice, profile)
        XCTAssertEqual(desk.voices.stored, profile)
        XCTAssertEqual(desk.model.recording, .idle(problem: nil))
        // The station has the microphone again.
        XCTAssertEqual(desk.ear.asked, [.wantMicrophone(false), .wantMicrophone(true)])
        // A second voice from the mouth is nobody's.
        desk.mouth.report?(.voice([Float](repeating: 0.5, count: 192)))
        XCTAssertEqual(desk.model.ownVoice, profile)
    }

    func testARecordingThatGivesNoVoiceSaysWhy() {
        let microphone = Desk(speech: .ready)
        microphone.model.recordVoice()
        microphone.recorder.report?(.failed)
        XCTAssertEqual(microphone.model.recording, .idle(problem: .microphone))

        let short = Desk(speech: .ready)
        recorded(short, seconds: 9)
        XCTAssertEqual(short.model.recording, .idle(problem: .short))
        XCTAssertTrue(short.mouth.asked.isEmpty)
        // The next attempt begins without the problem of the last.
        short.model.recordVoice()
        XCTAssertEqual(short.model.recording, .recording(seconds: 0, level: 0, levels: []))

        let failed = Desk(speech: .ready, voice: testVoice(5))
        recorded(failed)
        failed.mouth.report?(.voice(nil))
        XCTAssertEqual(failed.model.recording, .idle(problem: .failed))
        XCTAssertEqual(failed.model.ownVoice, testVoice(5))

        let strange = Desk(speech: .ready)
        recorded(strange)
        strange.mouth.report?(.voice([Float](repeating: .nan, count: 192)))
        XCTAssertEqual(strange.model.recording, .idle(problem: .failed))
        XCTAssertNil(strange.model.ownVoice)

        let full = Desk(speech: .ready, voice: testVoice(5))
        full.voices.isBroken = true
        recorded(full)
        full.mouth.report?(.voice(voice))
        XCTAssertEqual(full.model.recording, .idle(problem: .storage))
        XCTAssertEqual(full.model.ownVoice, testVoice(5))
    }

    func testARecordingCanBeThrownAway() {
        let desk = Desk(speech: .ready)
        desk.model.recordVoice()
        desk.recorder.report?(.progress(seconds: 3, level: 0.5))
        desk.model.cancelRecording()
        XCTAssertEqual(desk.recorder.asked, [.record, .cancel])
        XCTAssertEqual(desk.model.recording, .idle(problem: nil))
        // What the recorder still reports is of no interest, and without a recording there is nothing to end.
        desk.recorder.report?(.recorded([Float](repeating: 0.1, count: 160_000)))
        desk.recorder.report?(.progress(seconds: 4, level: 0.5))
        desk.recorder.report?(.failed)
        desk.model.finishRecording()
        desk.model.cancelRecording()
        XCTAssertEqual(desk.model.recording, .idle(problem: nil))
        XCTAssertEqual(desk.recorder.asked, [.record, .cancel])
        XCTAssertTrue(desk.mouth.asked.isEmpty)
        // The next recording begins with an empty ring.
        desk.model.recordVoice()
        desk.recorder.report?(.progress(seconds: 0, level: 0.75))
        XCTAssertEqual(desk.model.recording, .recording(seconds: 0, level: 0.75, levels: [0.75]))
    }

    func testRecordingNeedsTheMicrophoneAndTheModel() {
        let notAsked = Desk(microphone: .notAsked, speech: .ready)
        notAsked.model.recordVoice()
        XCTAssertEqual(notAsked.ear.asked, [.access])
        XCTAssertTrue(notAsked.recorder.asked.isEmpty)
        XCTAssertEqual(notAsked.model.recording, .idle(problem: nil))
        notAsked.ear.answer(.allowed)
        notAsked.model.recordVoice()
        XCTAssertEqual(notAsked.recorder.asked, [.record])

        let refused = Desk(microphone: .refused, speech: .ready)
        refused.model.recordVoice()
        XCTAssertTrue(refused.ear.asked.isEmpty)
        XCTAssertTrue(refused.recorder.asked.isEmpty)

        let missing = Desk(speech: .modelMissing)
        missing.model.recordVoice()
        XCTAssertTrue(missing.recorder.asked.isEmpty)
    }

    func testWhileTheUserRecordsNothingIsSpokenAndTheSampleEnds() {
        let desk = Desk(speech: .ready, voice: testVoice(5))
        desk.connect()
        desk.model.toggleSample("Hello.")
        desk.mouth.clear()
        desk.model.recordVoice()
        XCTAssertEqual(desk.mouth.asked, [.stop(-1)])
        XCTAssertEqual(desk.model.sample, .idle(problem: nil))
        // Nor does a sample begin.
        desk.model.toggleSample("Hello.")
        XCTAssertEqual(desk.mouth.asked, [.stop(-1)])

        desk.feed(desk.text("one", from: bobId))
        desk.waker.advance(by: 30_000)
        XCTAssertEqual(desk.mouth.spoken.count, 0)
        desk.model.cancelRecording()
        desk.waker.advance(by: 1_000)
        XCTAssertEqual(desk.mouth.spoken.map(\.text), ["one"])
    }

    func testTheVoiceIsDeleted() {
        let desk = Desk(speech: .ready, voice: testVoice(5))
        desk.model.toggleSample("Hello.")
        desk.voices.isBroken = true
        desk.model.deleteVoice()
        XCTAssertEqual(desk.model.sample, .idle(problem: nil))
        XCTAssertEqual(desk.model.recording, .idle(problem: .storage))
        XCTAssertEqual(desk.model.ownVoice, testVoice(5))

        desk.voices.isBroken = false
        let before = desk.changes
        desk.model.deleteVoice()
        XCTAssertNil(desk.model.ownVoice)
        XCTAssertNil(desk.voices.stored)
        XCTAssertEqual(desk.model.recording, .idle(problem: nil))
        XCTAssertGreaterThan(desk.changes, before)
    }

    func testWhatTheMicrophoneHandsOverIsKeptInPiecesOfATenthOfASecond() {
        var take = VoiceTake()
        XCTAssertEqual(VoiceTake.pieceSamples, 1_600)
        // Less than a piece is neither kept nor reported yet.
        XCTAssertEqual(take.add([Float](repeating: 0.25, count: 1_000), isOpen: { true }), [])
        XCTAssertEqual(take.samples.count, 0)
        XCTAssertEqual(
            take.add([Float](repeating: -0.5, count: 600), isOpen: { true }), [.progress(seconds: 0, level: 0.5)])
        XCTAssertEqual(take.samples.count, 1_600)
        XCTAssertEqual(take.samples[999], 0.25)
        XCTAssertEqual(take.samples[1_000], -0.5)

        // Several pieces at once, with a rest for the next time. The level is that of each piece alone.
        var loud = [Float](repeating: 0.1, count: 4_000)
        loud[1_700] = 0.75
        XCTAssertEqual(
            take.add(loud, isOpen: { true }),
            [.progress(seconds: 0, level: 0.1), .progress(seconds: 0, level: 0.75)])
        XCTAssertEqual(take.samples.count, 4_800)
        // Ten pieces are a second.
        let events = take.add([Float](repeating: 0, count: 11_200), isOpen: { true })
        XCTAssertEqual(events.count, 7)
        // The first of them begins with the rest of the time before.
        XCTAssertEqual(events.first, .progress(seconds: 0, level: 0.1))
        XCTAssertEqual(events.last, .progress(seconds: 1, level: 0))
        XCTAssertEqual(take.samples.count, 16_000)
        XCTAssertFalse(take.isFull)

    }

    func testTheLevelOfAPieceIsAlwaysFromNoneToAll() {
        // What is too loud to be true is as loud as it gets.
        var loud = VoiceTake()
        XCTAssertEqual(
            loud.add([Float](repeating: -3, count: 1_600), isOpen: { true }), [.progress(seconds: 0, level: 1)])
        XCTAssertEqual(
            loud.add([Float](repeating: .infinity, count: 1_600), isOpen: { true }),
            [.progress(seconds: 0, level: 1)])
        // What is no number is passed over.
        var broken = VoiceTake()
        XCTAssertEqual(
            broken.add([Float](repeating: .nan, count: 1_600), isOpen: { true }), [.progress(seconds: 0, level: 0)])
        var mixed = [Float](repeating: .nan, count: 1_600)
        mixed[800] = 0.5
        XCTAssertEqual(broken.add(mixed, isOpen: { true }), [.progress(seconds: 0, level: 0.5)])
        XCTAssertEqual(broken.samples.count, 3_200)
    }

    func testWhatThePhoneSaysItselfIsNotTheVoiceOfTheUser() {
        var take = VoiceTake()
        var answers = [true, false, false, true]
        var asked = 0
        let events = take.add((0..<6_400).map { Float($0 / 1_600) / 10 }, isOpen: {
            asked += 1
            return answers.removeFirst()
        })
        // Asked once for each piece, and only the first and the last are kept.
        XCTAssertEqual(asked, 4)
        XCTAssertEqual(events, [.progress(seconds: 0, level: 0), .progress(seconds: 0, level: 0.3)])
        XCTAssertEqual(take.samples.count, 3_200)
        XCTAssertEqual(take.samples[1_599], 0)
        XCTAssertEqual(take.samples[1_600], 0.3)
    }

    func testARecordingEndsAtItsLongest() {
        var take = VoiceTake()
        XCTAssertEqual(VoiceTake.maxSamples, 960_000)
        let events = take.add([Float](repeating: 0.5, count: 959_000), isOpen: { true })
        XCTAssertEqual(events.count, 599)
        XCTAssertFalse(take.isFull)
        // The piece that fills it is kept, and nothing after it.
        XCTAssertEqual(
            take.add([Float](repeating: 0.5, count: 5_000), isOpen: { true }), [.progress(seconds: 60, level: 0.5)])
        XCTAssertTrue(take.isFull)
        XCTAssertEqual(take.samples.count, 960_000)
        XCTAssertEqual(take.add([Float](repeating: 0.5, count: 5_000), isOpen: { XCTFail("asked"); return true }), [])
        XCTAssertEqual(take.samples.count, 960_000)
    }

    // MARK: - Giving it to others

    func testTheVoiceGoesOnlyToThoseWhomTheUserChose() {
        let desk = Desk(speech: .ready, voice: testVoice(5))
        desk.connect()
        XCTAssertEqual(desk.model.sharing, .nobody)
        desk.askForVoice(id: 88)
        XCTAssertFalse(desk.controls.contains(.voiceProfile(testVoice(5))))
        let refusals = desk.controls.count

        let shown = desk.changes
        desk.model.setSharing(.chosen)
        XCTAssertGreaterThan(desk.changes, shown)
        XCTAssertEqual(desk.model.sharing, .chosen)
        XCTAssertEqual(desk.settings.sharing, .chosen)
        XCTAssertEqual(desk.model.sharedWith, .only([]))
        desk.askForVoice(id: 89)
        XCTAssertFalse(desk.controls.contains(.voiceProfile(testVoice(5))))

        let before = desk.changes
        desk.model.setChosen(bobId, true)
        XCTAssertGreaterThan(desk.changes, before)
        XCTAssertEqual(desk.settings.chosenNodes, [bobId])
        XCTAssertEqual(desk.model.sharedWith, .only([bobId]))
        desk.askForVoice(id: 90)
        XCTAssertEqual(desk.controls.filter { $0 == .voiceProfile(testVoice(5)) }.count, 1)
        XCTAssertGreaterThan(desk.controls.count, refusals)

        desk.model.setChosen(bobId, false)
        desk.model.setChosen(bobId, false)
        XCTAssertEqual(desk.settings.chosenNodes, [])
        desk.model.setSharing(.everyone)
        XCTAssertEqual(desk.model.sharedWith, .everyone)
        desk.askForVoice(id: 91)
        XCTAssertEqual(desk.controls.filter { $0 == .voiceProfile(testVoice(5)) }.count, 2)
    }

    func testWhatIsSharedIsKeptFromOneStartToTheNext() {
        let settings = FakeSettings()
        settings.sharing = .everyone
        settings.chosenNodes = [carolId]
        let desk = Desk(settings: settings, speech: .ready, voice: testVoice(5))
        XCTAssertEqual(desk.model.sharing, .everyone)
        XCTAssertEqual(desk.model.chosenNodes, [carolId])
        desk.connect()
        desk.askForVoice(id: 88)
        XCTAssertTrue(desk.controls.contains(.voiceProfile(testVoice(5))))
    }

    func testANewVoiceIsTheOneThatOthersGetAndADeletedOneIsNot() throws {
        let settings = FakeSettings()
        settings.sharing = .everyone
        let desk = Desk(settings: settings, speech: .ready)
        desk.connect()
        recorded(desk)
        desk.mouth.report?(.voice(voice))
        let profile = try XCTUnwrap(VoiceProfile.encode(modelId: 1, embedding: voice))
        desk.askForVoice(id: 88)
        XCTAssertTrue(desk.controls.contains(.voiceProfile(profile)))

        desk.model.deleteVoice()
        desk.askForVoice(id: 89)
        XCTAssertEqual(desk.controls.filter { $0 == .voiceProfile(profile) }.count, 1)
    }

    func testAPhoneThatShowsTextOnlyStillGivesItsVoice() {
        let settings = FakeSettings()
        settings.sharing = .everyone
        let desk = Desk(settings: settings, speech: .modelMissing, voice: testVoice(5))
        desk.connect()
        desk.askForVoice(id: 88)
        XCTAssertTrue(desk.controls.contains(.voiceProfile(testVoice(5))))
    }

    // MARK: - Files that the user chose

    func testFilesThatTheUserChoseAreTakenForAllModels() {
        let desk = Desk(speech: .modelMissing)
        desk.connect()
        let files = [URL(fileURLWithPath: "/downloads/a.bin"), URL(fileURLWithPath: "/downloads/b.bin")]
        desk.model.takeFiles([])
        XCTAssertTrue(desk.shelf.asked.isEmpty)
        let before = desk.changes
        desk.model.takeFiles(files)
        XCTAssertEqual(
            desk.shelf.asked, [.take(files, for: ["hearing-en", "hearing-de", "hearing-ja", "voice-model"])])
        XCTAssertEqual(desk.model.taking, TakingState(isActive: true))
        XCTAssertGreaterThan(desk.changes, before)
        // One thing at a time.
        desk.model.takeFiles(files)
        desk.model.downloadModels()
        desk.model.deleteModel(Desk.hearing[0])
        XCTAssertEqual(desk.shelf.asked.count, 1)

        desk.shelf.report?(.idle)
        desk.shelf.installed.insert("voice-model")
        desk.shelf.reportTaking?(TakingState(isActive: true, installed: 1))
        XCTAssertEqual(desk.model.taking, TakingState(isActive: true, installed: 1))
        XCTAssertTrue(desk.model.isVoiceModelInstalled)
        XCTAssertTrue(desk.model.canSpeak)
        desk.shelf.reportTaking?(TakingState(installed: 1, notRecognised: 1))
        XCTAssertEqual(desk.model.taking, TakingState(installed: 1, notRecognised: 1))
        XCTAssertTrue(desk.model.hasModels)
    }

    func testFilesAreNotTakenWhileModelsAreDownloaded() {
        let desk = Desk(installed: [])
        desk.model.downloadModels()
        desk.model.takeFiles([URL(fileURLWithPath: "/downloads/a.bin")])
        XCTAssertEqual(desk.shelf.asked, [.download(["hearing-en"])])
        XCTAssertFalse(desk.model.taking.isActive)
    }
}
