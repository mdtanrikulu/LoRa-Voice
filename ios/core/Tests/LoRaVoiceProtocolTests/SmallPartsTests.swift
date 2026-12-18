// SPDX-License-Identifier: GPL-3.0-or-later
import XCTest

@testable import LoRaVoiceProtocol

final class HalfDuplexGateTests: XCTestCase {
    /// A clock that the test moves.
    private final class Clock: @unchecked Sendable {
        var now: Int64 = -5_000
    }

    private let clock = Clock()
    private lazy var gate = HalfDuplexGate { [clock] in clock.now }

    func testTheMicrophoneIsOpenUntilSomethingPlays() {
        XCTAssertTrue(gate.isMicrophoneOpen)
    }

    func testInputIsDroppedDuringPlaybackAnd300MillisecondsAfter() {
        gate.playbackStarted()
        XCTAssertFalse(gate.isMicrophoneOpen)
        clock.now += 60_000
        XCTAssertFalse(gate.isMicrophoneOpen)
        gate.playbackEnded()
        clock.now += 299
        XCTAssertFalse(gate.isMicrophoneOpen)
        clock.now += 1
        XCTAssertTrue(gate.isMicrophoneOpen)
    }

    func testOverlappingPlaybackKeepsItClosedUntilTheLastOneEnds() {
        gate.playbackStarted()
        gate.playbackStarted()
        gate.playbackEnded()
        clock.now += 10_000
        XCTAssertFalse(gate.isMicrophoneOpen)
        gate.playbackEnded()
        clock.now += 300
        XCTAssertTrue(gate.isMicrophoneOpen)
    }
}

final class DisplayTextTests: XCTestCase {
    private func scalars(_ text: String) -> [UInt32] {
        text.unicodeScalars.map(\.value)
    }

    func testControlAndReorderingCharactersAreRemoved() {
        XCTAssertEqual("ab", DisplayText.clean("a\u{0}\u{7}\u{1B}\u{9B}b"))
        XCTAssertEqual(
            scalars("user txt.exe"),
            scalars(DisplayText.clean("user \u{202E}txt.exe\u{202C}\u{2066}\u{2069}"))
        )
        XCTAssertEqual(scalars("one two three"), scalars(DisplayText.clean("\u{FEFF}one\ntwo\tthree\u{0}\n")))
        XCTAssertEqual(scalars("a b"), scalars(DisplayText.clean("\u{A0} a\u{2028}b \u{3000}")))
    }

    func testOrdinaryTextOfAnyLanguageIsKept() {
        let family = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}"
        let texts = [
            "Gr\u{FC}\u{DF}e, 3 < 4!",
            "\u{4ECA}\u{65E5}\u{306F}\u{6674}\u{308C}\u{3002}",
            "\u{645}\u{6CC}\u{200C}\u{62E}\u{648}\u{627}\u{647}\u{645}",
            family,
        ]
        for text in texts {
            XCTAssertEqual(scalars(text), scalars(DisplayText.clean(text)))
        }
    }
}
