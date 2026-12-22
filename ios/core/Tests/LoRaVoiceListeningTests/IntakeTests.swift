import LoRaVoiceListening
import LoRaVoiceNode
import XCTest

/// "Recognises" the numbers of the pieces in an utterance.
private final class NumberRecognizer: SpeechRecognizer {
    private var numbers: [Int] = []

    func add(_ samples: [Float]) -> [HeardSpeech] {
        numbers.append(Int(samples[0]))
        return []
    }

    func finish() -> [HeardSpeech] {
        defer { numbers = [] }
        return [.final(numbers.map(String.init).joined(separator: " "))]
    }
}

/// Guesses, and ends an utterance without a word.
private final class GuessingRecognizer: SpeechRecognizer {
    var guesses: [String] = []

    func add(_ samples: [Float]) -> [HeardSpeech] {
        defer { guesses = [] }
        return guesses.map(HeardSpeech.partial)
    }

    func finish() -> [HeardSpeech] {
        []
    }
}

private struct Broken: Error {}

private final class BrokenRecognizer: SpeechRecognizer {
    func add(_ samples: [Float]) throws -> [HeardSpeech] {
        throw Broken()
    }

    func finish() throws -> [HeardSpeech] {
        throw Broken()
    }
}

final class IntakeTests: XCTestCase {
    private func piece(_ number: Int) -> [Float] {
        [Float](repeating: Float(number), count: 4)
    }

    /// Records pieces 1, 2, 3 and so on, ends the recording, and returns the numbers in every utterance.
    private func utterances(
        _ count: Int, isUsable: (Int) -> Bool = { _ in true }, hasRoom: (Int) -> Bool = { _ in true }
    ) throws -> [[Int]] {
        var intake = Intake()
        var utterances = Utterances(NumberRecognizer())
        var heard: [HeardSpeech] = []
        for number in 1...count {
            for recorded in intake.take(piece(number), isUsable: isUsable(number), hasRoom: hasRoom(number)) {
                heard += try utterances.take(recorded)
            }
        }
        heard += try utterances.take(intake.end())
        return heard.map { speech in
            guard case .final(let text) = speech else {
                XCTFail("\(speech) is not finished")
                return []
            }
            return text.split(separator: " ").map { Int($0)! }
        }
    }

    func testEverythingIsOneUtteranceWhileNothingIsInTheWay() throws {
        XCTAssertEqual(try utterances(5), [[1, 2, 3, 4, 5]])
    }

    func testNothingRecordedWhileTheLoudspeakerPlaysIsRecognised() throws {
        let heard = try utterances(15) { !(4...8).contains($0) && !(12...14).contains($0) }
        // What is on both sides of the playback is not one utterance.
        XCTAssertEqual(heard, [[1, 2, 3], [9, 10, 11], [15]])
    }

    func testPlaybackBeforeAnythingWasSaidBeginsNothing() throws {
        // No utterance has begun, so there is none to end: the recogniser is not asked to finish twice.
        XCTAssertEqual(try utterances(4) { $0 > 2 }, [[3, 4]])
    }

    func testAPhoneThatIsTooSlowLosesAudioButDoesNotJoinWhatIsLeft() throws {
        let heard = try utterances(12) { _ in true } hasRoom: { !(5...7).contains($0) }
        XCTAssertEqual(heard, [[1, 2, 3, 4], [8, 9, 10, 11, 12]])
    }

    func testAudioThatIsLostAtTheEndOfPlaybackIsNotHeldAgainstWhatFollows() throws {
        // Piece 3 is the first that may be used again, and finds no room. Piece 4 begins the utterance.
        let heard = try utterances(5) { $0 != 2 } hasRoom: { $0 != 3 }
        XCTAssertEqual(heard, [[1], [4, 5]])
    }

    func testARecordingThatEndedLeavesNothingBehind() {
        var intake = Intake()
        XCTAssertEqual(intake.take(piece(1), isUsable: true, hasRoom: true), [.audio(piece(1))])
        XCTAssertEqual(intake.take(piece(2), isUsable: true, hasRoom: false), [])
        XCTAssertEqual(intake.end(), .gap)
        // The next recording begins as the first did: nothing is before it to be kept apart from.
        XCTAssertEqual(intake.take(piece(3), isUsable: true, hasRoom: true), [.audio(piece(3))])
    }

    func testTheOrderIsTheGapAndThenTheAudio() {
        var intake = Intake()
        XCTAssertEqual(intake.take(piece(1), isUsable: true, hasRoom: true), [.audio(piece(1))])
        XCTAssertEqual(intake.take(piece(2), isUsable: true, hasRoom: false), [])
        XCTAssertEqual(intake.take(piece(3), isUsable: true, hasRoom: true), [.gap, .audio(piece(3))])
        XCTAssertEqual(intake.take(piece(4), isUsable: false, hasRoom: true), [.gap])
        XCTAssertEqual(intake.take(piece(5), isUsable: false, hasRoom: true), [])
        XCTAssertEqual(intake.end(), .gap)
        // What is recorded next knows nothing of what was lost before.
        XCTAssertEqual(intake.take(piece(6), isUsable: true, hasRoom: true), [.audio(piece(6))])
    }

    func testAGuessIsCompletedWhenTheRecogniserEndsWithoutAWord() throws {
        let recognizer = GuessingRecognizer()
        var utterances = Utterances(recognizer)
        recognizer.guesses = ["hello", "hello th"]
        XCTAssertEqual(try utterances.take(.audio(piece(1))), [.partial("hello"), .partial("hello th")])
        XCTAssertEqual(try utterances.take(.audio(piece(2))), [])
        XCTAssertEqual(try utterances.take(.gap), [.final("hello th")])
        // It is completed once.
        XCTAssertEqual(try utterances.take(.gap), [])
    }

    func testAGuessThatTheRecogniserFinishedIsNotFinishedAgain() throws {
        final class Finishing: SpeechRecognizer {
            func add(_ samples: [Float]) -> [HeardSpeech] {
                [.partial("one"), .final("one two")]
            }

            func finish() -> [HeardSpeech] {
                []
            }
        }
        var utterances = Utterances(Finishing())
        XCTAssertEqual(try utterances.take(.audio(piece(1))), [.partial("one"), .final("one two")])
        XCTAssertEqual(try utterances.take(.gap), [])
    }

    func testARecogniserThatFailsIsNotHidden() {
        var utterances = Utterances(BrokenRecognizer())
        XCTAssertThrowsError(try utterances.take(.audio(piece(1))))
        XCTAssertThrowsError(try utterances.take(.gap))
    }

    func testAudioIsCutIntoPiecesOfOneLength() {
        var chunker = Chunker(size: 4)
        XCTAssertEqual(chunker.add([1, 2, 3]), [])
        XCTAssertEqual(chunker.add([4, 5, 6, 7, 8, 9]), [[1, 2, 3, 4], [5, 6, 7, 8]])
        XCTAssertEqual(chunker.add([]), [])
        XCTAssertEqual(chunker.add([10, 11, 12]), [[9, 10, 11, 12]])
        XCTAssertEqual(chunker.add([13]), [])
        // What is left when the microphone goes off does not begin the next recording.
        chunker.clear()
        XCTAssertEqual(chunker.add([20, 21, 22, 23]), [[20, 21, 22, 23]])
        var usual = Chunker()
        XCTAssertEqual(usual.add([Float](repeating: 0, count: 1_100)).map(\.count), [512, 512])
    }

    func testTheLevelIsTheLoudestSample() {
        XCTAssertEqual(Audio.level(of: []), 0)
        XCTAssertEqual(Audio.level(of: [0.1, -0.5, 0.25]), 0.5)
        // The fake samples of other tests are far louder than real ones can be.
        XCTAssertEqual(Audio.level(of: [3, -7]), 1)
        XCTAssertEqual(Audio.sampleRate * 32 / 1000, Audio.chunkSamples)
    }
}
