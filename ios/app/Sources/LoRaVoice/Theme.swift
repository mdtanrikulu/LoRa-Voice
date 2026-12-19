import LoRaVoiceProtocol
import SwiftUI

extension Color {
    init(hex: UInt32) {
        self.init(
            red: Double((hex >> 16) & 0xFF) / 255,
            green: Double((hex >> 8) & 0xFF) / 255,
            blue: Double(hex & 0xFF) / 255
        )
    }
}

/// The colours of LoRa-Voice that do not depend on day and night. They are the ones of the website and of the
/// Android app.
enum Brand {
    static let sun = Color(hex: 0xFFCF33)
    static let ink = Color(hex: 0x0B2B33)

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
    /// The sky of the scenes, and what is written on it.
    let sky: Color
    let onSky: Color
    let ground: Color
    let soft: Color
    let ink: Color
    let quiet: Color
    let line: Color
    let card: Color
    /// The most important button, and what is written on it.
    let main: Color
    let onMain: Color
    let good: Color
    let bad: Color

    static let day = Palette(
        sky: Brand.sun,
        onSky: Brand.ink,
        ground: Color.white,
        soft: Color(hex: 0xFFF6D9),
        ink: Brand.ink,
        quiet: Color(hex: 0x48636A),
        line: Color(hex: 0xCFDADB),
        card: Color.white,
        main: Brand.ink,
        onMain: Color.white,
        good: Color(hex: 0x0F6456),
        bad: Color(hex: 0xA3180C)
    )

    static let night = Palette(
        sky: Color(hex: 0x0E3540),
        onSky: Color(hex: 0xFFF4CF),
        ground: Color(hex: 0x051D23),
        soft: Color(hex: 0x0A2B33),
        ink: Color(hex: 0xEAF4F2),
        quiet: Color(hex: 0xA5BDC0),
        line: Color(hex: 0x23474F),
        card: Color(hex: 0x0A2B33),
        main: Brand.sun,
        onMain: Brand.ink,
        good: Color(hex: 0x7FD8C6),
        bad: Color(hex: 0xFFB3A8)
    )
}

private struct PaletteKey: EnvironmentKey {
    static let defaultValue = Palette.day
}

extension EnvironmentValues {
    var palette: Palette {
        get { self[PaletteKey.self] }
        set { self[PaletteKey.self] = newValue }
    }
}

/// The few kinds of text. They follow the text size that the user chose for the phone.
extension Font {
    static let lvHero = Font.largeTitle.weight(.black)
    static let lvTitle = Font.title.weight(.heavy)
    static let lvHeading = Font.title3.weight(.heavy)
    static let lvLabel = Font.subheadline.weight(.heavy)
    static let lvButton = Font.headline
    static let lvBody = Font.body
    static let lvSmall = Font.subheadline
}

/// The most important button of a screen.
struct MainButtonStyle: ButtonStyle {
    @Environment(\.palette) private var palette

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.lvButton)
            .foregroundColor(palette.onMain)
            .padding(.vertical, 14)
            .frame(maxWidth: .infinity)
            .background(palette.main.opacity(configuration.isPressed ? 0.7 : 1))
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
    }
}

/// A white field on the sky.
struct Card<Content: View>: View {
    @Environment(\.palette) private var palette
    private let content: Content

    init(@ViewBuilder content: () -> Content) {
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            content
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(palette.card)
        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
    }
}
