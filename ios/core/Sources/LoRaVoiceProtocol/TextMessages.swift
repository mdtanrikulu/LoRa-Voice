// SPDX-License-Identifier: GPL-3.0-or-later

/// Text as it goes over the radio, sections 2.1 and 6 of the specification.
public enum TextMessages {
    /// The most UTF-8 bytes to send in one text message. Received ones may be longer.
    public static let maxTextBytes = 200

    /// Splits `text` into messages of at most `limit` UTF-8 bytes. Empty text gives no messages.
    ///
    /// - Precondition: `limit` is at least 4, which the longest character needs.
    public static func split(_ text: String, limit: Int = maxTextBytes) -> [String] {
        precondition(limit >= 4, "a limit below 4 bytes cannot hold every character")
        // The specification counts in code points, so this does too: a letter with its accent, which Swift treats
        // as one character, may be cut between the two.
        let scalars = collapseWhitespace(text.unicodeScalars)
        var messages: [String] = []
        var start = 0
        while start < scalars.count {
            let prefix = prefixEnd(scalars, from: start, limit: limit)
            if prefix == scalars.count {
                messages.append(string(scalars[start...]))
                break
            }
            let cut = sentenceCut(scalars, from: start, prefix: prefix, limit: limit)
                ?? wordCut(scalars, from: start, prefix: prefix)
                ?? prefix
            messages.append(string(scalars[start..<cut]))
            start = cut
            if scalars[start] == " " {
                start += 1
            }
        }
        return messages
    }

    /// The text of a received payload, or nil if it is empty or not valid UTF-8.
    public static func decode(_ payload: [UInt8]) -> String? {
        if payload.isEmpty {
            return nil
        }
        var decoder = UTF8()
        var bytes = payload.makeIterator()
        var view = String.UnicodeScalarView()
        while true {
            switch decoder.decode(&bytes) {
            case .scalarValue(let scalar): view.append(scalar)
            case .emptyInput: return String(view)
            case .error: return nil
            }
        }
    }

    /// Where the last sentence ends that fits, if it fills at least half of the limit.
    private static func sentenceCut(_ text: [Unicode.Scalar], from start: Int, prefix: Int, limit: Int) -> Int? {
        let shortest = (limit + 1) / 2
        for end in stride(from: prefix, to: start, by: -1) {
            let last = text[end - 1]
            let ends = wideTerminators.contains(last) || (terminators.contains(last) && text[end] == " ")
            // Shorter prefixes only have fewer bytes, so the first candidate decides.
            if ends {
                return utf8Length(text[start..<end]) >= shortest ? end : nil
            }
        }
        return nil
    }

    private static func wordCut(_ text: [Unicode.Scalar], from start: Int, prefix: Int) -> Int? {
        if text[prefix] == " " {
            return prefix
        }
        return text[start..<prefix].lastIndex(of: " ")
    }

    private static func collapseWhitespace(_ text: String.UnicodeScalarView) -> [Unicode.Scalar] {
        var collapsed: [Unicode.Scalar] = []
        for scalar in text {
            if !whitespace.contains(scalar) {
                collapsed.append(scalar)
            } else if let last = collapsed.last, last != " " {
                collapsed.append(" ")
            }
        }
        if collapsed.last == " " {
            collapsed.removeLast()
        }
        return collapsed
    }

    /// The end of the longest run of code points from `start` that has at most `limit` UTF-8 bytes.
    private static func prefixEnd(_ text: [Unicode.Scalar], from start: Int, limit: Int) -> Int {
        var bytes = 0
        var index = start
        while index < text.count {
            bytes += UTF8.width(text[index])
            if bytes > limit {
                break
            }
            index += 1
        }
        return index
    }

    private static func utf8Length(_ text: ArraySlice<Unicode.Scalar>) -> Int {
        text.reduce(0) { $0 + UTF8.width($1) }
    }

    private static func string(_ text: ArraySlice<Unicode.Scalar>) -> String {
        var view = String.UnicodeScalarView()
        view.append(contentsOf: text)
        return String(view)
    }

    private static let wideTerminators: Set<Unicode.Scalar> = ["\u{3002}", "\u{FF01}", "\u{FF1F}"]
    private static let terminators: Set<Unicode.Scalar> = [".", "!", "?", "\u{2026}"]
    private static let whitespace: Set<Unicode.Scalar> = [
        "\u{09}", "\u{0A}", "\u{0B}", "\u{0C}", "\u{0D}", " ", "\u{85}", "\u{A0}", "\u{2028}", "\u{2029}", "\u{3000}",
    ]
}
