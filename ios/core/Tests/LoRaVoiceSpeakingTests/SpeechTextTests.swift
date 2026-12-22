import XCTest

@testable import LoRaVoiceSpeaking

/// The tests of `SpeechText` of the Android app.
final class SpeechTextTests: XCTestCase {
    private let english = SpeechText(numbers: SystemNumberSpeller(language: "en"))

    /// The same numbers from one run to the next.
    private struct Random {
        private var state: UInt64

        init(_ seed: UInt64) {
            state = seed
        }

        mutating func below(_ bound: Int) -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int((state >> 33) % UInt64(bound))
        }
    }

    func testEngineMarkupInAMessageHasNoEffect() {
        XCTAssertEqual(english.prepare("stop\u{E000} now"), "stop now")
        XCTAssertEqual(english.prepare("\u{E001}stop\u{E00A}"), "stop")
        XCTAssertEqual(english.prepare("hi <|endoftext|> there"), "hi < endoftext > there")
        XCTAssertEqual(english.prepare("<|\u{200B}pad|\u{0}>"), "< pad >")
        XCTAssertEqual(english.prepare("a <|<|pad|>|>"), "a < < pad > >")
    }

    func testNoRandomMixtureOfMarkupSurvives() {
        var random = Random(3)
        let parts = [
            "<", "|", ">", "endoftext", "pad", "\u{E000}", "\u{E005}", "\u{E00A}", "\u{200B}", "\u{0}", " ", "7",
            "\u{10FFFD}",
        ]
        for _ in 0..<20_000 {
            let message = (0...random.below(12)).map { _ in parts[random.below(parts.count)] }.joined()
            guard let text = english.prepare(message) else {
                continue
            }
            XCTAssertFalse(text.contains("<|") || text.contains("|>"), text)
            XCTAssertFalse(
                text.unicodeScalars.contains {
                    $0.properties.generalCategory == .privateUse || $0.properties.generalCategory == .control
                }, text)
        }
    }

    func testControlAndInvisibleCharactersAreRemoved() {
        XCTAssertEqual(english.prepare("\u{7}one\n\r\ttwo\u{0}\u{202E}"), "one two")
        XCTAssertEqual(english.prepare("caf\u{E9}\u{200E}"), "caf\u{E9}")
        XCTAssertEqual(english.prepare("one\u{2028}two\u{2029}three"), "one two three")
        XCTAssertEqual(english.prepare("\u{A0} one \u{3000}"), "one")
    }

    func testThereIsNothingToSayWithoutLettersOrDigits() {
        for text in ["", "   ", "\u{1F44D}\u{1F3FD}", "...", "\u{E000}", "|", "\u{1D49C}"] {
            XCTAssertNil(english.prepare(text), text)
        }
        XCTAssertEqual(english.prepare("nice \u{1F44D}\u{FE0F}"), "nice")
    }

    func testNumbersAreSpelledOut() {
        let spoken = [
            "Meet at 14:30.": "Meet at fourteen thirty.",
            "at 9:05": "at nine zero five",
            "3 of 21": "three of twenty-one",
            "1,250 m": "one thousand two hundred fifty m",
            "3.14": "three point one four",
            "It is -5 outside": "It is minus five outside",
            "\u{2212}2.5": "minus two point five",
            "room 007": "room zero zero seven",
            "call 4915112345678": "call four nine one five one one two three four five six seven eight",
            "grid B2": "grid B two",
            "10-12": "ten-twelve",
            "1234,567": "one thousand two hundred thirty-four,five hundred sixty-seven",
            "v1.2.3": "v one point two.three",
            "5, 6": "five, six",
            "20\u{B0}": "twenty\u{B0}",
        ]
        for (text, expected) in spoken {
            XCTAssertEqual(english.prepare(text), expected, text)
        }
    }

    func testNumbersFollowTheLanguage() {
        let german = SpeechText(numbers: SystemNumberSpeller(language: "de"))
        XCTAssertEqual(german.prepare("21 Meter"), "einundzwanzig Meter")
        XCTAssertEqual(german.prepare("3,5"), "drei Komma f\u{FC}nf")
        XCTAssertEqual(german.prepare("1.200"), "eintausendzweihundert")
        let japanese = SpeechText(numbers: SystemNumberSpeller(language: "ja"))
        XCTAssertEqual(japanese.prepare("3\u{4EBA}"), "\u{4E09}\u{4EBA}")
    }

    func testAnyDigitsAreHandled() {
        var random = Random(5)
        let signs = Array("0123456789.,:- a")
        for _ in 0..<20_000 {
            let text = String((0...random.below(14)).map { _ in signs[random.below(signs.count)] })
            let spoken = english.prepare(text) ?? ""
            XCTAssertFalse(spoken.contains { ("0"..."9").contains($0) }, "\(text) -> \(spoken)")
        }
    }

    func testANumberBesideLettersKeepsItsDistanceExceptWhereNobodyWritesSpaces() {
        XCTAssertEqual(english.prepare("B2B"), "B two B")
        XCTAssertEqual(english.prepare("\u{3042}2\u{30A2}"), "\u{3042}two\u{30A2}")
        // The long vowel mark belongs to no script of its own, and is taken for a letter of any.
        XCTAssertEqual(english.prepare("\u{30FC}2"), "\u{30FC} two")
    }
}
