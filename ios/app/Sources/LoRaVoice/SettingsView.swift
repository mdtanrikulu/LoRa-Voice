import LoRaVoiceModel
import SwiftUI

/// The radio, the channel, the models, and what this app is.
struct SettingsView: View {
    @ObservedObject var screen: Screen
    let onRadio: () -> Void
    let onBack: () -> Void
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        Page("Settings", onBack: onBack) {
            SectionTitle("Radio")
            Text(Texts.name(of: model.chosen)).lettering(.label, palette.ink)
            BrandButton(model.chosen == nil ? "Choose radio" : "Choose another radio", kind: .plain, action: onRadio)

            SectionTitle("Channel")
            Text(
                "Messages are sent and received on this channel of the radio. Set channels up with the Meshtastic app."
            )
            .lettering(.small, palette.quiet)
            VStack(spacing: 8) {
                if !model.channels.contains(where: { $0.index == model.channelIndex }) {
                    ChoiceRow(Texts.channel(nil, index: model.channelIndex), isSelected: true) {}
                }
                ForEach(model.channels, id: \.index) { channel in
                    ChoiceRow(
                        Texts.channel(channel, index: channel.index), isSelected: channel.index == model.channelIndex
                    ) {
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
            Text(
                "This version for iPhone hears what you say and sends it as text, and shows messages as text. "
                    + "Speaking and your own voice are still to come."
            )
            .lettering(.small, palette.quiet)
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
