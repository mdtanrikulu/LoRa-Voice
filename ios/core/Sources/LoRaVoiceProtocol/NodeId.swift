// SPDX-License-Identifier: GPL-3.0-or-later

/// A Meshtastic node number.
public struct NodeId: Hashable, Sendable, CustomStringConvertible {
    public let raw: UInt32

    public init(_ raw: UInt32) {
        self.raw = raw
    }

    public static let broadcast = NodeId(0xFFFF_FFFF)

    /// Whether a node can have this number. 0 and the broadcast address cannot be senders.
    public var isNode: Bool {
        raw != 0 && self != .broadcast
    }

    /// The form Meshtastic shows to users, for example `!1a2b3c4d`.
    public var description: String {
        let digits = String(raw, radix: 16)
        return "!" + String(repeating: "0", count: 8 - digits.count) + digits
    }

    /// Reads the form written by ``description``. The exclamation mark is optional.
    public static func parse(_ text: String) -> NodeId? {
        var digits = Substring(text)
        while let first = digits.first, first.isWhitespace {
            digits.removeFirst()
        }
        while let last = digits.last, last.isWhitespace {
            digits.removeLast()
        }
        if digits.first == "!" {
            digits.removeFirst()
        }
        // The length alone would let a plus sign through.
        guard digits.utf8.count == 8, digits.utf8.allSatisfy(isHexDigit) else {
            return nil
        }
        return UInt32(digits, radix: 16).map(NodeId.init)
    }

    private static func isHexDigit(_ byte: UInt8) -> Bool {
        switch byte {
        case UInt8(ascii: "0")...UInt8(ascii: "9"),
             UInt8(ascii: "a")...UInt8(ascii: "f"),
             UInt8(ascii: "A")...UInt8(ascii: "F"):
            return true
        default:
            return false
        }
    }
}
