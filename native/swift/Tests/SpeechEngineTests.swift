import Foundation
import XCTest

@testable import LoRaVoiceSpeech

/// The tests of `lib/tts` of the Android app, for the Swift side of the same library. Those that speak are
/// skipped unless LORAVOICE_MODELS_DIR names a directory with the files of `core/models.json`.
final class SpeechEngineTests: XCTestCase {
    private static let longText =
        "We have reached the north ridge and set up camp near the old hut. The weather is turning and we expect "
        + "snow before midnight. Please send the second team along the river path."

    private let even = [Float](repeating: 0.05, count: 192)

    private func models() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["LORAVOICE_MODELS_DIR"] else {
            throw XCTSkip("LORAVOICE_MODELS_DIR is not set")
        }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    private func engine() throws -> SpeechEngine {
        let models = try models()
        return try SpeechEngine.open(
            backbone: models.appendingPathComponent("backbone-ptq-out8.gguf"),
            decoder: models.appendingPathComponent("zac-keep2-q8.gguf")
        )
    }

    private func reason(_ work: () throws -> Void) -> SpeechEngineError.Reason? {
        do {
            try work()
            return nil
        } catch let error as SpeechEngineError {
            return error.reason
        } catch {
            XCTFail("\(error)")
            return nil
        }
    }

    func testThisComputerCanRunTheEngine() {
        XCTAssertTrue(SpeechEngine.isSupported)
        XCTAssertEqual(SpeechEngine.sampleRate, 44_100)
        XCTAssertEqual(SpeechEngine.voiceSize, 192)
    }

    func testFailuresSayWhatIsWrongWithoutAnyModel() {
        let missing = URL(fileURLWithPath: "/nonexistent/mödel-😀.gguf")
        XCTAssertThrowsError(try SpeechEngine.open(backbone: missing, decoder: missing)) { error in
            let error = error as? SpeechEngineError
            XCTAssertEqual(error?.reason, .model)
            XCTAssertTrue(error?.message.contains(missing.path) == true, error?.message ?? "")
        }
        XCTAssertEqual(
            reason { _ = try SpeechEngine.embedSpeaker(encoder: missing, recording: [Float](repeating: 0, count: 100)) },
            .argument
        )
        let second = [Float](repeating: 0.1, count: 16_000)
        XCTAssertEqual(reason { _ = try SpeechEngine.embedSpeaker(encoder: missing, recording: second) }, .model)
    }

    func testItSpeaksEmbedsItsOwnSpeechAndSpeaksInThatVoice() throws {
        let engine = try engine()
        defer { engine.close() }
        let neutral = (0..<192).map { $0 % 2 == 0 ? Float(0.05) : -0.05 }
        var chunks: [[Float]] = []
        XCTAssertTrue(
            try engine.speak("The second team takes the river path.", voice: neutral, seed: 1) {
                chunks.append($0)
                return true
            })
        let first = chunks.flatMap { $0 }
        XCTAssertGreaterThan(chunks.count, 1, "audio arrives in pieces")
        XCTAssertGreaterThan(first.count, SpeechEngine.sampleRate, "more than a second of audio")
        XCTAssertTrue(first.allSatisfy { abs($0) <= 1 })
        let power = first.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(first.count)
        XCTAssertGreaterThan(power.squareRoot(), 0.001, "not silent")

        var again: [Float] = []
        try engine.speak("The second team takes the river path.", voice: neutral, seed: 1) {
            again += $0
            return true
        }
        XCTAssertEqual(first, again)

        // 44.1 kHz audio taken for 16 kHz is a strange voice, but a valid recording.
        let voice = try SpeechEngine.embedSpeaker(
            encoder: try models().appendingPathComponent("spk-encoder.gguf"), recording: first)
        XCTAssertEqual(voice.count, 192)
        XCTAssertTrue(voice.allSatisfy(\.isFinite))
        XCTAssertTrue(voice.contains { $0 != 0 })

        var second = 0
        try engine.speak("Grüße, 今日は 😀.", voice: voice, maxSeconds: 2) {
            second += $0.count
            return true
        }
        XCTAssertGreaterThan(second, 0)
    }

    func testItStopsWhenTheSinkSaysSoAndWorksAfterwards() throws {
        let engine = try engine()
        defer { engine.close() }
        var samples = 0
        XCTAssertFalse(
            try engine.speak(Self.longText, voice: even) {
                samples += $0.count
                return false
            })
        XCTAssertGreaterThan(samples, 0)
        XCTAssertLessThan(samples, 5 * SpeechEngine.sampleRate)
        XCTAssertTrue(try engine.speak("Still here.", voice: even, maxSeconds: 2) { _ in true })
    }

    func testItCanBeClosedWhileItSpeaks() throws {
        let engine = try engine()
        let started = expectation(description: "the first sound")
        let ended = expectation(description: "the end")
        let worker = Worker(name: "test")
        var failure: SpeechEngineError.Reason?
        var isFirst = true
        worker.run {
            failure = self.reason {
                try engine.speak(Self.longText, voice: self.even) { _ in
                    if isFirst {
                        started.fulfill()
                    }
                    isFirst = false
                    return true
                }
            }
            ended.fulfill()
        }
        wait(for: [started], timeout: 120)
        engine.close()
        wait(for: [ended], timeout: 120)
        XCTAssertEqual(failure, .cancelled)
        engine.close()
        XCTAssertEqual(reason { try engine.speak("No.", voice: even) { _ in true } }, .cancelled)
    }

    func testTheMostExtremeVoiceThatAPacketCanCarryDoesNoHarm() throws {
        let engine = try engine()
        defer { engine.close() }
        let extreme = (0..<192).map { $0 % 2 == 0 ? Float(1000) : -1000 }
        var samples: [Float] = []
        try engine.speak("Hello.", voice: extreme, maxSeconds: 2) {
            samples += $0
            return true
        }
        XCTAssertTrue(samples.allSatisfy { $0.isFinite && abs($0) <= 1 })
        let beyond = [Float](repeating: 1001, count: 192)
        XCTAssertEqual(reason { try engine.speak("Hello.", voice: beyond) { _ in true } }, .argument)
        XCTAssertTrue(try engine.speak("Still here.", voice: even, maxSeconds: 2) { _ in true })
    }

    func testWrongParametersAreRefused() throws {
        let engine = try engine()
        defer { engine.close() }
        XCTAssertEqual(reason { try engine.speak("Hello.", voice: [0, 0, 0]) { _ in true } }, .argument)
        XCTAssertEqual(reason { try engine.speak("", voice: even) { _ in true } }, .argument)
        XCTAssertEqual(reason { try engine.speak("a\u{0}b", voice: even) { _ in true } }, .argument)
        XCTAssertEqual(reason { try engine.speak("Hello.", voice: even, maxSeconds: 0) { _ in true } }, .argument)
        let models = try models()
        let short = [Float](repeating: 0, count: 100)
        XCTAssertEqual(
            reason {
                _ = try SpeechEngine.embedSpeaker(
                    encoder: models.appendingPathComponent("spk-encoder.gguf"), recording: short)
            }, .argument)
    }

    func testTheWorkerDoesOneThingAfterAnotherAndEndsWithItsOwner() {
        let done = expectation(description: "all of it")
        let lock = NSLock()
        var order: [Int] = []
        var worker: Worker? = Worker(name: "test", stackSize: 1 << 20)
        for number in 0..<50 {
            worker?.run {
                lock.lock()
                order.append(number)
                lock.unlock()
                if number == 49 {
                    done.fulfill()
                }
            }
        }
        // What was handed in is still done.
        worker = nil
        wait(for: [done], timeout: 10)
        XCTAssertEqual(order, Array(0..<50))
    }
}
