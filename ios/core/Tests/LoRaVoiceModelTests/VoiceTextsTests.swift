import LoRaVoiceModel
import LoRaVoiceProtocol
import LoRaVoiceRadio
import XCTest

final class VoiceTextsTests: XCTestCase {
    func testFilesThatWereChosenAreCounted() {
        XCTAssertEqual(Texts.installed(files: 1), "1 file installed")
        XCTAssertEqual(Texts.installed(files: 3), "3 files installed")
        XCTAssertEqual(Texts.notRecognised(files: 1), "1 file is not one of the models this app uses")
        XCTAssertEqual(Texts.notRecognised(files: 2), "2 files are not models this app uses")
        XCTAssertEqual(Texts.voiceModel, "Voices")
    }

    func testWhyMessagesAreNotSpokenIsSaid() {
        XCTAssertNil(Texts.notSpoken(.ready))
        XCTAssertEqual(
            Texts.notSpoken(.modelMissing),
            "Messages are shown as text until the voice model is installed. Get it in the settings.")
        XCTAssertEqual(
            Texts.notSpoken(.unsupported),
            "This phone cannot speak messages. Its processor lacks instructions that the voice needs. "
                + "Sending and reading work.")
        XCTAssertNil(Texts.noVoice(.ready))
        XCTAssertEqual(Texts.noVoice(.modelMissing), "This needs the voice model. Install it first.")
        XCTAssertEqual(Texts.noVoice(.unsupported), "This phone cannot make voice profiles.")
    }

    func testARecordingIsDescribedInSeconds() {
        XCTAssertEqual(Texts.welcomeVoice(), "A recording of 10 seconds or more. Or skip it and sound neutral.")
        XCTAssertEqual(Texts.welcomeVoice(seconds: 1), "A recording of 1 second or more. Or skip it and sound neutral.")
        XCTAssertEqual(
            Texts.voiceIntro(),
            "Record yourself for 10 to 60 seconds. "
                + "The app turns the recording into a voice profile of 112 bytes and forgets the recording.")
        XCTAssertEqual(
            Texts.voiceIntro(from: 0, to: 1, bytes: 1),
            "Record yourself for 0 to 1 second. "
                + "The app turns the recording into a voice profile of 1 byte and forgets the recording.")

        XCTAssertEqual(Texts.recordingTime(seconds: 0), "0:00")
        XCTAssertEqual(Texts.recordingTime(seconds: 9), "0:09")
        XCTAssertEqual(Texts.recordingTime(seconds: 10), "0:10")
        XCTAssertEqual(Texts.recordingTime(seconds: 60), "1:00")
        XCTAssertEqual(Texts.recordingTime(seconds: 75), "1:15")
        XCTAssertEqual(Texts.recorded(seconds: 4), "Seconds recorded: 4. Needed: 10")

        XCTAssertEqual(Texts.recordingAdvice(seconds: 0), "Keep talking, 10 more seconds")
        XCTAssertEqual(Texts.recordingAdvice(seconds: 9), "Keep talking, 1 more second")
        XCTAssertEqual(Texts.recordingAdvice(seconds: 10), "That is enough. More makes it better, up to 60 seconds.")
        XCTAssertEqual(Texts.recordingAdvice(seconds: 45), "That is enough. More makes it better, up to 60 seconds.")
        XCTAssertEqual(
            Texts.recordingAdvice(seconds: 1, needed: 1, longest: 1),
            "That is enough. More makes it better, up to 1 second.")
    }

    func testAVoiceIsDescribedByItsNumbers() {
        XCTAssertEqual(
            Texts.voiceValues(192),
            "192 numbers, one stroke each. It is sent once to a radio that asks for it, if you allow that.")
        XCTAssertEqual(
            Texts.voiceValues(1),
            "1 number, drawn as a stroke. It is sent once to a radio that asks for it, if you allow that.")
        XCTAssertEqual(
            Texts.sampleSentence, "This is my voice, sent over the radio in a hundred and twelve bytes.")
    }

    func testEveryProblemWithTheVoiceHasItsWords() {
        XCTAssertEqual(Texts.voiceProblem(.microphone), "The microphone does not work or is not allowed.")
        XCTAssertEqual(Texts.voiceProblem(.short), "That was too short.")
        XCTAssertEqual(Texts.voiceProblem(.failed), "No voice profile could be made. Try again in a quiet place.")
        XCTAssertEqual(Texts.voiceProblem(.storage), "The voice profile could not be stored or deleted.")
        XCTAssertEqual(Texts.sampleProblem(.blocked), "Another app or a call is using the sound.")
        XCTAssertEqual(Texts.sampleProblem(.failed), "The voice could not be spoken. Close other apps and try again.")

        XCTAssertEqual(Texts.sample(.idle(problem: nil)), "Hear it")
        XCTAssertEqual(Texts.sample(.idle(problem: .failed)), "Hear it")
        XCTAssertEqual(Texts.sample(.preparing), "Loading the voice model")
        XCTAssertEqual(Texts.sample(.speaking), "Speaking in your voice")
    }

    func testWhoMayHaveTheVoiceIsSaidInWords() {
        XCTAssertEqual(SharingMode.allCases.map(Texts.sharing), ["Nobody", "Everyone who hears me", "Only radios I choose"])

        let id = NodeId(0x1111_1111)
        let named = RadioNode(id: id, name: "Bob \u{202E}", hasKey: true)
        XCTAssertEqual(Texts.choice(of: named, id: id), "Bob (!11111111)")
        let nameless = RadioNode(id: id, name: "  ", hasKey: true)
        XCTAssertEqual(Texts.choice(of: nameless, id: id), "!11111111")
        XCTAssertEqual(Texts.choice(of: nil, id: id), "!11111111")
    }
}
