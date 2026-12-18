// SPDX-License-Identifier: GPL-3.0-or-later

/// Makes text from the radio safe to show, section 7 of the specification.
public enum DisplayText {
    /// Removes control characters and the invisible ones that reorder a line, which could make a message read
    /// differently from what it says. Line breaks and tabs become spaces.
    public static func clean(_ text: String) -> String {
        var kept: [Unicode.Scalar] = []
        for scalar in text.unicodeScalars {
            switch scalar.value {
            case 0x0A, 0x0D, 0x09, 0x2028, 0x2029:
                kept.append(" ")
            case 0x00...0x1F, 0x7F...0x9F:
                // Control characters.
                continue
            case 0x061C, 0x200E, 0x200F, 0x202A...0x202E, 0x2066...0x2069, 0xFEFF:
                // The ones that change the direction of writing, and the byte order mark.
                continue
            default:
                kept.append(scalar)
            }
        }
        var trimmed = kept[...]
        while let first = trimmed.first, isSpace(first) {
            trimmed.removeFirst()
        }
        while let last = trimmed.last, isSpace(last) {
            trimmed.removeLast()
        }
        var view = String.UnicodeScalarView()
        view.append(contentsOf: trimmed)
        return String(view)
    }

    private static func isSpace(_ scalar: Unicode.Scalar) -> Bool {
        scalar.properties.generalCategory == .spaceSeparator
    }
}
