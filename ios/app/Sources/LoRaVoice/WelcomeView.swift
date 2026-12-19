import LoRaVoiceModel
import SwiftUI

/// The first screen: what the app does and the three things it needs.
struct WelcomeView: View {
    /// How much there is to download.
    let models: String
    let onStart: () -> Void
    @Environment(\.palette) private var palette

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    HStack(spacing: 10) {
                        Mark(size: 40)
                        Text("LoRa-Voice").lettering(.heading.with(size: 22), palette.onSky)
                    }
                    Text("Talk over LoRa, in your own voice")
                        .lettering(.hero, palette.onSky)
                        .padding(.top, 8)
                        .accessibilityAddTraits(.isHeader)
                    Text("You speak. Your radio sends the words as text. The other phone says them, in your voice.")
                        .lettering(.body.with(size: 17, line: 23), palette.onSky)
                    VStack(spacing: 0) {
                        Todo(number: 1, head: "A Meshtastic radio", text: "Switched on and near this phone.")
                        line
                        Todo(number: 2, head: "Get the models", text: models)
                        line
                        Todo(
                            number: 3, head: "Your voice",
                            text: "Not in the iPhone app yet: others hear you in a neutral voice."
                        )
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 2)
                    .surface(cardShape, fill: palette.card, shadow: palette.shadow, drop: 5)
                }
                .padding(EdgeInsets(top: 24, leading: 24, bottom: 12, trailing: 24))
                .pageWide()
            }
            VStack(spacing: 10) {
                // On the hills the button is the sun. On the sky by day it would not show.
                BrandButton("Set up", kind: .sun, action: onStart)
                Text("Nothing you say leaves this phone, except as text over your radio.")
                    .lettering(.small, Brand.softOnDark)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: .infinity)
            }
            .padding(EdgeInsets(top: 0, leading: 24, bottom: 16, trailing: 24))
            .pageWide()
        }
        .background { backdrop.ignoresSafeArea() }
    }

    private var line: some View {
        Rectangle().fill(palette.line).frame(height: 1)
    }

    /// The sky with the picture on it, from one edge of the screen to the other.
    private var backdrop: some View {
        GeometryReader { proxy in
            let share = CGFloat(Pictures.welcomeSceneShare)
            let unit: CGFloat = min(proxy.size.width / 390, proxy.size.height * share / 400)
            ZStack(alignment: .bottomLeading) {
                palette.sky
                WelcomeScene()
                // The label sits on the dotted line between the two radios, wherever the picture puts it.
                Text(Texts.bytes(Models.profileBytes))
                    .lettering(.mono, palette.ink)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 5)
                    .surface(Capsule(), fill: palette.card, shadow: palette.shadow)
                    .offset(x: proxy.size.width * 131 / 390, y: -unit * 304)
                    .accessibilityHidden(true)
            }
        }
    }
}

/// One of the things the app needs, with its number.
private struct Todo: View {
    let number: Int
    let head: String
    let text: String
    @Environment(\.palette) private var palette

    var body: some View {
        HStack(spacing: 12) {
            Text(String(number))
                .lettering(.label.with(weight: 850), Brand.ink)
                .frame(width: 34, height: 34)
                .background(Circle().fill(Brand.sun))
            VStack(alignment: .leading, spacing: 0) {
                Text(head).lettering(.label, palette.ink)
                Text(text).lettering(.small, palette.quiet)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.vertical, 6)
        .frame(minHeight: 56)
        .accessibilityElement(children: .combine)
    }
}
