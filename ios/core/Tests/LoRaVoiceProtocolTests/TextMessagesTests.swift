// SPDX-License-Identifier: GPL-3.0-or-later
import XCTest

@testable import LoRaVoiceProtocol

final class TextMessagesTests: XCTestCase {
    private let alphabet = ["a", "b", "Z", " ", " ", "\n", ".", "!", "\u{2026}", "\u{3002}", "\u{FC}", "\u{4ECA}", "\u{1F600}"]

    func testRandomTextKeepsItsContentFitsTheLimitAndStaysValid() {
        var random = Seeded(11)
        for _ in 0..<5_000 {
            let text = (0..<Int.random(in: 0..<120, using: &random)).map { _ in
                alphabet.randomElement(using: &random) ?? ""
            }.joined()
            let limit = Int.random(in: 4..<60, using: &random)
            let messages = TextMessages.split(text, limit: limit)
            XCTAssertEqual(
                text.unicodeScalars.filter { $0 != " " && $0 != "\n" },
                messages.joined().unicodeScalars.filter { $0 != " " }
            )
            for message in messages {
                let bytes = Array(message.utf8)
                XCTAssertTrue((1...limit).contains(bytes.count))
                XCTAssertEqual(message, TextMessages.decode(bytes))
                XCTAssertFalse(message.hasPrefix(" ") || message.hasSuffix(" "))
                XCTAssertEqual([message], TextMessages.split(message, limit: limit))
            }
        }
    }

    func testPayloadsThatAreNotTextAreRefused() {
        XCTAssertNil(TextMessages.decode([]))
        XCTAssertNil(TextMessages.decode([0x68, 0xFF]))
        XCTAssertNil(TextMessages.decode(Array(Array("\u{FC}".utf8).prefix(1))))
        // A surrogate, and a longer form of a letter than the shortest, are not valid either.
        XCTAssertNil(TextMessages.decode([0xED, 0xA0, 0x80]))
        XCTAssertNil(TextMessages.decode([0xC1, 0xA1]))
        XCTAssertEqual("gr\u{FC}n", TextMessages.decode(Array("gr\u{FC}n".utf8)))
    }

    func testACutFallsBetweenCodePointsAndNotInsideOne() {
        // Four bytes each: with a limit of 10 only two fit.
        XCTAssertEqual(["\u{1F600}\u{1F600}", "\u{1F600}"], TextMessages.split("\u{1F600}\u{1F600}\u{1F600}", limit: 10))
        // A line break of two characters, which Swift treats as one, is whitespace like any other.
        XCTAssertEqual(["a b"], TextMessages.split("a\r\nb"))
    }
}
