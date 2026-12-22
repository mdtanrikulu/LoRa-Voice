import LoRaVoiceModel
import SwiftUI

/// The voice and who may have it, the radio, the channel, the models, and what this app is.
struct SettingsView: View {
    @ObservedObject var screen: Screen
    /// Shows the voice, or the way to one.
    let onVoice: () -> Void
    let onRadio: () -> Void
    let onBack: () -> Void
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        Page("Settings", onBack: onBack) {
            SectionTitle("Your voice")
            VoiceCard(screen: screen, onVoice: onVoice)

            SectionTitle("Who may have your voice")
            SharingChoice(screen: screen)

            SectionTitle("Radio")
            Text(Texts.name(of: model.chosen)).lettering(.label, palette.ink)
            BrandButton(model.chosen == nil ? "Choose radio" : "Choose another radio", kind: .plain, action: onRadio)

            SectionTitle("Channel")
            Text(
                "Messages are sent and received on this channel of the radio. Set channels up with the Meshtastic app."
            )
            .lettering(.small, palette.quiet)
            VStack(spacing: 8) {
                // Read here and not inside the loop: see `SharingChoice`.
                let channelIndex = model.channelIndex
                if !model.channels.contains(where: { $0.index == channelIndex }) {
                    ChoiceRow(Texts.channel(nil, index: channelIndex), isSelected: true) {}
                }
                ForEach(model.channels, id: \.index) { channel in
                    ChoiceRow(Texts.channel(channel, index: channel.index), isSelected: channel.index == channelIndex) {
                        model.useChannel(channel.index)
                    }
                }
            }

            SectionTitle("Models")
            LanguageRow(screen: screen)
            ModelsBlock(screen: screen, canDelete: true)
            ModelsButtons(screen: screen)

            SectionTitle("About")
            Text("Version \(version)").lettering(.body, palette.ink)
            Text("Free software under the GNU General Public License, version 3 or later.")
                .lettering(.small, palette.quiet)
            Text("Set in Overpass, under the SIL Open Font License 1.1.")
                .lettering(.small, palette.quiet)
        }
    }

    private var version: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? ""
    }
}

/// The voice of the user as a picture, or what it means to have none.
private struct VoiceCard: View {
    @ObservedObject var screen: Screen
    let onVoice: () -> Void
    @Environment(\.palette) private var palette

    var body: some View {
        let profile = screen.model.ownVoice
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 14) {
                if let profile {
                    VoicePrint(levels: profile.levels(), color: Brand.sun, strokes: 64, width: 3.4)
                        .frame(width: 72, height: 72)
                }
                VStack(alignment: .leading, spacing: 4) {
                    if let profile {
                        Text(Texts.bytes(profile.bytes.count)).lettering(.mono.with(size: 20, line: 24), Brand.sun)
                    }
                    Text(
                        profile == nil
                            ? "You have no voice profile. Others hear your messages in a neutral voice."
                            : "Your voice profile is stored on this phone."
                    )
                    .lettering(.body.with(size: 15), Brand.softOnDark)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .accessibilityElement(children: .combine)
            BrandButton(profile == nil ? "Record my voice" : "Show my voice", kind: .sun, action: onVoice)
        }
        .padding(14)
        .background(cardShape.fill(palette.isDark ? palette.soft : Brand.ink))
    }
}
