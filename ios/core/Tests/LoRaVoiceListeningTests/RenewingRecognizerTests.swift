@testable import LoRaVoiceListening
import LoRaVoiceNode
import XCTest

/// Audio is made of numbers: 0 is silence and others are words. Like Moonshine, it shows an utterance while it
/// lasts, ends it after a second of silence, and flushes it in ``finish()``.
private final class FakeMoonshine: SpeechRecognizer {
    private(set) var sessions: [[Float]] = [[]]
    /// How much silence ends an utterance.
    var pause = Audio.sampleRate
    private var words: [Int] = []
    private var silence = 0

    func add(_ samples: [Float]) -> [HeardSpeech] {
        sessions[sessions.count - 1].append(samples[0])
        let word = Int(samples[0])
        if word != 0 {
            silence = 0
            if words.last != word {
                words.append(word)
            }
            return [.partial(text)]
        }
        silence += samples.count
        return !words.isEmpty && silence >= pause ? finishWords() : []
    }

    func finish() -> [HeardSpeech] {
        sessions.append([])
        return words.isEmpty ? [] : finishWords()
    }

    private var text: String {
        words.map(String.init).joined(separator: " ")
    }

    private func finishWords() -> [HeardSpeech] {
        defer { words = [] }
        return [.final(text)]
    }
}

/// Says what a test tells it to: one answer for each piece of audio.
private final class ScriptedRecognizer: SpeechRecognizer {
    var answers: [[HeardSpeech]] = []
    private(set) var finished = 0

    func add(_ samples: [Float]) -> [HeardSpeech] {
        answers.isEmpty ? [] : answers.removeFirst()
    }

    func finish() -> [HeardSpeech] {
        finished += 1
        return []
    }
}

final class RenewingRecognizerTests: XCTestCase {
    private let chunk = Audio.chunkSamples
    private let moonshine = FakeMoonshine()
    private lazy var recognizer = RenewingRecognizer(moonshine)
    /// How many pieces of audio the test has handed in.
    private var given = 0

    /// Hears a word, or silence with 0, for so long, and returns the utterances that were finished meanwhile.
    private func hear(_ word: Int, seconds: Double) throws -> [String] {
        var finals: [String] = []
        for _ in 0..<Int(seconds * Double(Audio.sampleRate) / Double(chunk)) {
            given += 1
            for speech in try recognizer.add([Float](repeating: Float(word), count: chunk)) {
                if case .final(let text) = speech {
                    finals.append(text)
                }
            }
        }
        return finals
    }

    func testSessionsStayShortAndEveryWordIsHeardOnce() throws {
        var heard: [String] = []
        for word in 1...220 {
            heard += try hear(word, seconds: 0.5) + hear(0, seconds: 3.0)
        }
        XCTAssertEqual(heard, (1...220).map(String.init))
        XCTAssertEqual(moonshine.sessions.count, 5)
        // The new session begins with the silence that the voice detector wants to look back at.
        let lookBack = RenewingRecognizer.lookBackSamples / chunk
        XCTAssertEqual(Array(moonshine.sessions[1].prefix(lookBack)), [Float](repeating: 0, count: lookBack))
        XCTAssertGreaterThanOrEqual(moonshine.sessions[1].count, lookBack)
    }

    func testItWaitsForSilenceButNotForEver() throws {
        // The pauses end utterances but are too short to be sure that nobody has begun to speak again.
        var heard: [String] = []
        for word in 1...220 {
            heard += try hear(word, seconds: 0.5) + hear(0, seconds: 1.2)
        }
        heard += try hear(0, seconds: 3.0)
        XCTAssertEqual(heard, (1...220).map(String.init))
        XCTAssertEqual(moonshine.sessions.count, 3)
        // A session ends with its hundredth utterance.
        XCTAssertEqual(Set(moonshine.sessions[0]).subtracting([0]).count, 100)
        // Nobody was silent where the sessions end, so there was no silence to give to the next one again.
        XCTAssertEqual(moonshine.sessions.map(\.count).reduce(0, +), given)
    }

    func testAPauseInsideAnUtteranceIsNotTheSilenceBetweenTwo() throws {
        for word in 1...50 {
            _ = try hear(word, seconds: 0.5)
            _ = try hear(0, seconds: 1.2)
        }
        // Somebody thinks for a while in the middle of a sentence, and the recogniser waits for them.
        moonshine.pause = 4 * Audio.sampleRate
        _ = try hear(51, seconds: 0.5)
        XCTAssertEqual(try hear(0, seconds: 3.0), [])
        XCTAssertEqual(moonshine.sessions.count, 1)
        XCTAssertEqual(try hear(52, seconds: 0.5) + hear(0, seconds: 4.5), ["51 52"])
    }

    func testAnUtteranceThatBeganWithTheEndOfTheLastIsNotCutOff() throws {
        let scripted = ScriptedRecognizer()
        let recognizer = RenewingRecognizer(scripted)
        let piece = [Float](repeating: 1, count: chunk)
        scripted.answers = [[HeardSpeech]](repeating: [.final("one")], count: 99)
        // The hundredth utterance ends in the piece of audio in which the next one begins.
        scripted.answers += [[.final("one"), .partial("two")], [.partial("two three")], [.final("two three")]]
        for _ in 0..<101 {
            _ = try recognizer.add(piece)
        }
        XCTAssertEqual(scripted.finished, 0)
        XCTAssertEqual(try recognizer.add(piece), [.final("two three")])
        XCTAssertEqual(scripted.finished, 1)
    }

    func testWordsInProgressAreNeverCutOff() throws {
        for word in 1...49 {
            _ = try hear(word, seconds: 0.5)
            _ = try hear(0, seconds: 3.0)
        }
        _ = try hear(50, seconds: 0.5)
        _ = try hear(0, seconds: 1.2)
        _ = try hear(51, seconds: 20.0)
        XCTAssertEqual(moonshine.sessions.count, 1)
        XCTAssertEqual(try hear(0, seconds: 1.2), ["51"])
    }

    func testABreakInTheAudioBeginsANewCount() throws {
        for word in 1...49 {
            _ = try hear(word, seconds: 0.5)
            _ = try hear(0, seconds: 3.0)
        }
        _ = try hear(50, seconds: 0.5)
        XCTAssertEqual(try recognizer.finish(), [.final("50")])
        _ = try hear(0, seconds: 5.0)
        XCTAssertEqual(moonshine.sessions.count, 2)
    }

    func testOnlyAsMuchAudioIsKeptAsTheDetectorLooksBackAt() throws {
        // Pieces of another length than the look-back is a multiple of: the oldest goes when the rest is enough.
        let piece = [Float](repeating: 0, count: 3_000)
        for word in 1...50 {
            _ = try hear(word, seconds: 0.5)
            _ = try hear(0, seconds: 1.2)
        }
        for _ in 0..<20 {
            _ = try recognizer.add(piece)
        }
        XCTAssertEqual(moonshine.sessions.count, 2)
        // Three pieces are 9000 samples, and without the oldest of them the look-back would be too short.
        XCTAssertEqual(moonshine.sessions[1].count, 3 + 20 - 8)
    }
}
