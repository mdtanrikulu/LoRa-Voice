import Foundation

/// Prepares text for the speech model.
///
/// Messages come from the radio and are untrusted. The engine's tokeniser gives a meaning to the private-use
/// characters U+E000 to U+E00A (pronunciation, start and pause markers) and to the tokens `<|endoftext|>` and
/// `<|pad|>`, so neither may reach it from a message.
///
/// This is `SpeechText` of the Android app, and does what that does, character for character.
public final class SpeechText {
    private static let degreeSign: Unicode.Scalar = "\u{B0}"
    private static let longestNumber = 9
    private static let minusSigns: Set<Character> = ["-", "\u{2212}"]
    private static let variationSelectors: ClosedRange<UInt32> = 0xFE00...0xFE0F
    private static let time = expression(#"(?<![0-9:.,])([01]?[0-9]|2[0-3]):([0-5][0-9])(?![0-9:])"#)

    private let numbers: NumberSpeller
    private let number: NSRegularExpression
    private let grouped: NSRegularExpression

    public init(numbers: NumberSpeller) {
        self.numbers = numbers
        let decimal = NSRegularExpression.escapedPattern(for: String(numbers.decimalSeparator))
        let grouping = NSRegularExpression.escapedPattern(for: String(numbers.groupingSeparator))
        let groups = "[0-9]{1,3}(?:\(grouping)[0-9]{3})+(?![0-9])(?:\(decimal)[0-9]+)?"
        grouped = Self.expression(groups)
        number = Self.expression(#"(?:(?<![\p{L}\p{N}])[-\x{2212}])?(?:"# + groups + "|[0-9]+(?:\(decimal)[0-9]+)?)")
    }

    /// What to speak for a message, or nil if there is nothing to say, as in a message of emoji only.
    public func prepare(_ message: String) -> String? {
        let text = spellNumbers(readable(message))
        // Spelled numbers go through the filter too: some languages spell them with soft hyphens.
        let clean = Self.trimmed(Self.withSingleSpaces(readable(text)))
        return clean.unicodeScalars.contains(where: Self.isLetterOrDigit) ? clean : nil
    }

    private func readable(_ text: String) -> String {
        var result = String.UnicodeScalarView()
        for scalar in text.unicodeScalars {
            if scalar == "|" {
                // Half of every special token. Nobody misses the sign in speech.
                result.append(" ")
                continue
            }
            if scalar == Self.degreeSign {
                result.append(scalar)
                continue
            }
            switch scalar.properties.generalCategory {
            case .privateUse, .unassigned, .surrogate, .format:
                break
            case .control, .lineSeparator, .paragraphSeparator:
                result.append(" ")
            case .otherSymbol, .modifierSymbol:
                // Emoji and other pictures, with the characters that select and colour them.
                result.append(" ")
            default:
                if !Self.variationSelectors.contains(scalar.value) {
                    result.append(scalar)
                }
            }
        }
        return String(result)
    }

    private func spellNumbers(_ text: String) -> String {
        let withTimes = Self.replace(Self.time, in: text) { match, whole in
            let hour = whole.substring(with: match.range(at: 1))
            let minute = whole.substring(with: match.range(at: 2))
            let minutes = minute.hasPrefix("0") ? self.digits(minute) : self.numbers.spell(Int64(minute) ?? 0)
            return "\(self.numbers.spell(Int64(hour) ?? 0)) \(minutes)"
        }
        return Self.replace(number, in: withTimes) { match, whole in
            let value = whole.substring(with: match.range)
            let isNegative = value.first.map(Self.minusSigns.contains) ?? false
            let words = self.spellNumber(String(value.drop(while: Self.minusSigns.contains)), isNegative: isNegative)
            let before = match.range.location > 0 ? whole.character(at: match.range.location - 1) : nil
            let end = match.range.location + match.range.length
            let after = end < whole.length ? whole.character(at: end) : nil
            return (Self.needsSpace(before) ? " " : "") + words + (Self.needsSpace(after) ? " " : "")
        }
    }

    private func spellNumber(_ value: String, isNegative: Bool) -> String {
        let sign: Int64 = isNegative ? -1 : 1
        let all = NSRange(location: 0, length: (value as NSString).length)
        let isGrouped = grouped.firstMatch(in: value, options: .anchored, range: all)?.range == all
        let plain = isGrouped ? value.filter { $0 != numbers.groupingSeparator } : value
        let parts = plain.split(separator: numbers.decimalSeparator, omittingEmptySubsequences: false).map(String.init)
        let whole = parts[0]
        if (whole.count > 1 && whole.hasPrefix("0")) || plain.count > Self.longestNumber {
            // Codes and telephone numbers are read digit by digit.
            return parts.map(digits).joined(separator: ", ")
        }
        if parts.count > 1 {
            let decimal = plain.replacingOccurrences(of: String(numbers.decimalSeparator), with: ".")
            return numbers.spell(Double(sign) * (Double(decimal) ?? 0))
        }
        return numbers.spell(sign * (Int64(plain) ?? 0))
    }

    private func digits(_ value: String) -> String {
        value.compactMap(\.wholeNumberValue).map { numbers.spell(Int64($0)) }.joined(separator: " ")
    }

    // MARK: - Characters

    private static func expression(_ pattern: String) -> NSRegularExpression {
        // The patterns are written here, apart from the two separators, which are escaped.
        try! NSRegularExpression(pattern: pattern)
    }

    /// The text with every match replaced by what `with` makes of it.
    private static func replace(
        _ expression: NSRegularExpression, in text: String, with: (NSTextCheckingResult, NSString) -> String
    ) -> String {
        let whole = text as NSString
        var result = ""
        var position = 0
        for match in expression.matches(in: text, range: NSRange(location: 0, length: whole.length)) {
            result += whole.substring(with: NSRange(location: position, length: match.range.location - position))
            result += with(match, whole)
            position = match.range.location + match.range.length
        }
        return result + whole.substring(from: position)
    }

    /// Letters next to a number would run into its words, except in scripts written without spaces.
    private static func needsSpace(_ unit: unichar?) -> Bool {
        // Half of a character beyond the first 65536 is no letter, as on Android.
        guard let unit, let scalar = Unicode.Scalar(unit) else {
            return false
        }
        return isLetter(scalar) && !isWrittenWithoutSpaces(scalar.value)
    }

    private static func isLetter(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return true
        default: return false
        }
    }

    /// As on Android, where a character is one of the first 65536: others count as neither.
    private static func isLetterOrDigit(_ scalar: Unicode.Scalar) -> Bool {
        scalar.value <= 0xFFFF && (isLetter(scalar) || scalar.properties.generalCategory == .decimalNumber)
    }

    /// The letters of the Han, Hiragana and Katakana scripts among the first 65536 characters.
    private static func isWrittenWithoutSpaces(_ value: UInt32) -> Bool {
        switch value {
        case 0x3005, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF: return true
        case 0x3041...0x3096, 0x309D...0x309F: return true
        case 0x30A1...0x30FA, 0x30FD...0x30FF, 0x31F0...0x31FF, 0xFF66...0xFF6F, 0xFF71...0xFF9D: return true
        default: return false
        }
    }

    /// Every run of spaces, tabs and line ends as one space.
    private static func withSingleSpaces(_ text: String) -> String {
        var result = String.UnicodeScalarView()
        var isInRun = false
        for scalar in text.unicodeScalars {
            let isSpace = scalar == " " || (0x09...0x0D).contains(scalar.value)
            if !isSpace {
                result.append(scalar)
            } else if !isInRun {
                result.append(" ")
            }
            isInRun = isSpace
        }
        return String(result)
    }

    private static func trimmed(_ text: String) -> String {
        let scalars = text.unicodeScalars
        let isSpace: (Unicode.Scalar) -> Bool = {
            $0.properties.generalCategory == .spaceSeparator || (0x09...0x0D).contains($0.value)
                || (0x1C...0x1F).contains($0.value)
        }
        guard let first = scalars.firstIndex(where: { !isSpace($0) }),
              let last = scalars.lastIndex(where: { !isSpace($0) })
        else {
            return ""
        }
        return String(scalars[first...last])
    }
}
