import Foundation

/// Writes numbers as words of one language. The speech model reads words far more reliably than digits.
public protocol NumberSpeller {
    /// The sign between the whole and the fractional part, such as `.` in English and `,` in German.
    var decimalSeparator: Character { get }

    /// The sign between groups of three digits.
    var groupingSeparator: Character { get }

    func spell(_ number: Int64) -> String

    func spell(_ number: Double) -> String
}

/// Uses the number rules that come with the system.
public final class SystemNumberSpeller: NumberSpeller {
    private let formatter = NumberFormatter()
    public let decimalSeparator: Character
    public let groupingSeparator: Character

    /// - Parameter language: an ISO 639 code, such as `en` or `de`.
    public init(language: String) {
        let locale = Locale(identifier: language)
        formatter.locale = locale
        formatter.numberStyle = .spellOut
        decimalSeparator = locale.decimalSeparator?.first ?? "."
        groupingSeparator = locale.groupingSeparator?.first ?? ","
    }

    public func spell(_ number: Int64) -> String {
        formatter.string(from: NSNumber(value: number)) ?? String(number)
    }

    public func spell(_ number: Double) -> String {
        formatter.string(from: NSNumber(value: number)) ?? String(number)
    }
}
