import CoreText
import LoRaVoiceProtocol
import SwiftUI

extension Color {
    init(hex: UInt32, opacity: Double = 1) {
        self.init(
            .sRGB,
            red: Double((hex >> 16) & 0xFF) / 255,
            green: Double((hex >> 8) & 0xFF) / 255,
            blue: Double(hex & 0xFF) / 255,
            opacity: opacity
        )
    }
}

/// The colours of LoRa-Voice that do not depend on day and night. They are the ones of the website and of the
/// Android app.
enum Brand {
    static let sun = Color(hex: sunHex)
    static let ink = Color(hex: inkHex)
    static let teal = Color(hex: 0x2F8F83)
    static let green = Color(hex: 0x16806F)
    static let lamp = Color(hex: 0x2CC48A)
    static let signal = Color(hex: 0xFF6A55)
    static let grey = Color(hex: 0xA9B9BC)

    /// For surfaces that are dark by day as well.
    static let softOnDark = Color(hex: 0xD5E3E4)
    static let hollow = Color(hex: 0x06222A)
    static let mint = Color(hex: 0x8FD4CB)
    static let onDark = Color(hex: 0xF2F8F7)
    static let quietOnDark = Color(hex: 0xB4CACC)
    static let lineOnDark = Color(hex: 0x35606A)
    static let chosenOnDark = Color(hex: 0x24504A)

    private static let sunHex: UInt32 = 0xFFCF33
    private static let inkHex: UInt32 = 0x0B2B33

    /// A colour between the ink and the sun: the ink at 0, the sun at 1.
    static func inkToSun(_ share: Double) -> Color {
        func part(_ shift: UInt32) -> Double {
            let from: Double = Double((inkHex >> shift) & 0xFF)
            let to: Double = Double((sunHex >> shift) & 0xFF)
            let way: Double = min(max(share, 0), 1)
            let value: Double = from + (to - from) * way
            return value / 255
        }
        return Color(.sRGB, red: part(16), green: part(8), blue: part(0), opacity: 1)
    }

    private static let voices = [
        Color(hex: 0xA478FF),
        Color(hex: 0xFF6A55),
        Color(hex: 0x37A9F5),
        Color(hex: 0x2CC48A),
        Color(hex: 0xFF9D2E),
        Color(hex: 0xFF74C3),
    ]

    /// The colour that stands for a node. It says nothing about who that is: several nodes share each colour.
    static func color(of node: NodeId) -> Color {
        voices[Int(node.raw % UInt32(voices.count))]
    }
}

/// The colours that follow day and night.
struct Palette {
    let isDark: Bool
    /// The sky of the scenes, and what is written on it.
    let sky: Color
    let onSky: Color
    let disc: Color
    let far: Color
    let farLight: Color
    let mid: Color
    let near: Color
    let ground: Color
    /// The surface that is dark by day as well: where the user's voice is recorded and shown.
    let deep: Color
    let soft: Color
    let ink: Color
    let quiet: Color
    let line: Color
    /// Bubbles and pills on the sky.
    let card: Color
    /// The most important button, and what is written on it.
    let main: Color
    let onMain: Color
    let activeStep: Color
    let track: Color
    let good: Color
    let bad: Color
    let shadow: Color

    static let day = Palette(
        isDark: false,
        sky: Brand.sun,
        onSky: Brand.ink,
        disc: Color(hex: 0xFFDF78),
        far: Color(hex: 0xF3AD2E),
        farLight: Color(hex: 0xF9C04A),
        mid: Brand.teal,
        near: Color(hex: 0x14595C),
        ground: Color(hex: 0xFFFFFF),
        deep: Color(hex: 0x0B3A42),
        soft: Color(hex: 0xFFF6D9),
        ink: Brand.ink,
        quiet: Color(hex: 0x48636A),
        line: Color(hex: 0xCFDADB),
        card: Color(hex: 0xFFFFFF),
        main: Brand.ink,
        onMain: Color(hex: 0xFFFFFF),
        activeStep: Color(hex: 0xF0A800),
        track: Color(hex: 0xE3ECEC),
        good: Color(hex: 0x0F6456),
        bad: Color(hex: 0xA3180C),
        shadow: Color(hex: 0x0B2B33, opacity: 0.27)
    )

    static let night = Palette(
        isDark: true,
        sky: Color(hex: 0x0E3540),
        onSky: Color(hex: 0xFFF4CF),
        disc: Color(hex: 0x174A55),
        far: Color(hex: 0x15505A),
        farLight: Color(hex: 0x1B5F69),
        mid: Color(hex: 0x124650),
        near: Color(hex: 0x0C3740),
        ground: Color(hex: 0x051D23),
        deep: Color(hex: 0x08303A),
        soft: Color(hex: 0x0A2B33),
        ink: Color(hex: 0xEAF4F2),
        quiet: Color(hex: 0xA5BDC0),
        line: Color(hex: 0x23474F),
        card: Color(hex: 0x0A2B33),
        main: Brand.sun,
        onMain: Brand.ink,
        activeStep: Brand.sun,
        track: Color(hex: 0x23474F),
        good: Color(hex: 0x7FD8C6),
        bad: Color(hex: 0xFFB3A8),
        shadow: Color(hex: 0x000000, opacity: 0.4)
    )

    /// The colours for a page on the dark surface, by day and by night: what is written on a page there, its
    /// lines and its buttons take them from here like on any other page.
    var onDeep: Palette {
        Palette(
            isDark: true,
            sky: Palette.night.sky,
            onSky: Palette.night.onSky,
            disc: Palette.night.disc,
            far: Palette.night.far,
            farLight: Palette.night.farLight,
            mid: Palette.night.mid,
            near: Palette.night.near,
            ground: deep,
            deep: deep,
            soft: Brand.chosenOnDark,
            ink: Brand.onDark,
            quiet: Brand.quietOnDark,
            line: Brand.lineOnDark,
            card: Brand.hollow,
            main: Brand.sun,
            onMain: Brand.ink,
            activeStep: Brand.sun,
            track: Brand.lineOnDark,
            good: Palette.night.good,
            bad: isDark ? bad : Brand.signal,
            shadow: Palette.night.shadow
        )
    }
}

private struct PaletteKey: EnvironmentKey {
    static let defaultValue = Palette.day
}

extension EnvironmentValues {
    /// The colours of the theme.
    var palette: Palette {
        get { self[PaletteKey.self] }
        set { self[PaletteKey.self] = newValue }
    }
}

/// The two typefaces of the website. One file holds every weight of each.
enum Typeface: String {
    case overpass = "Overpass"
    /// For bytes and seconds.
    case mono = "OverpassMono"

    /// The four letters "wght", by which a font file calls its weight.
    private static let weightAxis = 0x7767_6874

    private static var files: [Typeface: CTFontDescriptor?] = [:]
    private static var fonts: [String: Font] = [:]

    /// The font file of the app, or nil if the app was built without it.
    private var file: CTFontDescriptor? {
        if let known = Typeface.files[self] {
            return known
        }
        var found: CTFontDescriptor?
        if let url = Bundle.main.url(forResource: rawValue, withExtension: "ttf") {
            found = (CTFontManagerCreateFontDescriptorsFromURL(url as CFURL) as? [CTFontDescriptor])?.first
        }
        Typeface.files[self] = found
        return found
    }

    /// Only used on the main thread, as everything of the screens is.
    func font(size: CGFloat, weight: CGFloat) -> Font {
        let key = "\(rawValue) \(weight) \(size)"
        if let known = Typeface.fonts[key] {
            return known
        }
        let font: Font
        if let file {
            let axes = [NSNumber(value: Typeface.weightAxis): NSNumber(value: Double(weight))]
            let attributes = [kCTFontVariationAttribute as String: axes] as CFDictionary
            let exact = CTFontDescriptorCreateCopyWithAttributes(file, attributes)
            font = Font(CTFontCreateWithFontDescriptor(exact, size, nil))
        } else {
            let design = self == .mono ? Font.Design.monospaced : .default
            font = .system(size: size, weight: Typeface.systemWeight(weight), design: design)
        }
        Typeface.fonts[key] = font
        return font
    }

    /// The height of a line as the typeface itself sets it, for one unit of size.
    static let naturalLine: CGFloat = 1.266

    private static func systemWeight(_ weight: CGFloat) -> Font.Weight {
        switch weight {
        case ..<450: return .regular
        case ..<550: return .medium
        case ..<650: return .semibold
        case ..<750: return .bold
        case ..<825: return .heavy
        default: return .black
        }
    }
}

/// The few kinds of text. Sizes follow the font size the user chose for the phone.
struct Lettering {
    var face = Typeface.overpass
    var weight: CGFloat = 400
    var size: CGFloat = 16
    var line: CGFloat = 22
    /// Space between letters, as a share of the size.
    var tracking: CGFloat = 0

    static let body = Lettering()
    static let small = Lettering(size: 14, line: 19)
    static let label = Lettering(weight: 800, line: 20)
    static let button = Lettering(weight: 700, size: 17, line: 22)
    static let hero = Lettering(weight: 850, size: 36, line: 38, tracking: -0.022)
    static let title = Lettering(weight: 850, size: 30, line: 33, tracking: -0.02)
    static let heading = Lettering(weight: 850, size: 20, line: 24)
    static let mono = Lettering(face: .mono, weight: 700, size: 13, line: 18)

    /// The same kind with another size, line or weight.
    func with(size: CGFloat? = nil, line: CGFloat? = nil, weight: CGFloat? = nil) -> Lettering {
        var changed = self
        changed.size = size ?? self.size
        changed.line = line ?? self.line
        changed.weight = weight ?? self.weight
        return changed
    }
}

private struct Lettered: ViewModifier {
    let kind: Lettering
    let color: Color
    /// How much larger or smaller than usual the user wants text to be.
    @ScaledMetric(relativeTo: .body) private var scale: CGFloat = 1

    func body(content: Content) -> some View {
        let size = kind.size * scale
        // How much higher a line is to be than the typeface has it. Large text is set closer than that, and the
        // difference is then less than nothing.
        let gap = kind.line * scale - size * Typeface.naturalLine
        return content
            .font(kind.face.font(size: size, weight: kind.weight))
            .tracking(kind.tracking * size)
            .lineSpacing(gap)
            // Half of it above the first line and half below the last, as between the lines.
            .padding(.vertical, gap / 2)
            .foregroundColor(color)
    }
}

extension View {
    /// Sets text in one of the kinds of the app.
    func lettering(_ kind: Lettering, _ color: Color) -> some View {
        modifier(Lettered(kind: kind, color: color))
    }
}
