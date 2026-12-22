import LoRaVoiceModel
import LoRaVoiceProtocol
import SwiftUI

/// Whom to talk to: everyone on the channel, or one of the radios that the user's radio has heard.
struct PeopleView: View {
    @ObservedObject var screen: Screen
    let onBack: () -> Void
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        let people = model.people
        // How long ago a radio was heard changes without anything else changing.
        TimelineView(.periodic(from: Date(), by: 30)) { clock in
            Page("People", onBack: onBack) {
                ChoiceRow(
                    "Everyone on \(model.channelName)", detail: "All radios on this channel hear you.",
                    isSelected: model.target == nil
                ) {
                    choose(nil)
                }
                SectionTitle("One radio alone")
                Text(
                    model.isLicensed
                        ? "These are the radios that yours has heard. Choose one to talk to it alone. Your radio is a "
                            + "licensed amateur station and does not encrypt, so everyone on the channel can read such "
                            + "messages."
                        : "These are the radios that yours has heard. Choose one to talk to it alone. Your radio "
                            + "encrypts such messages, so that only that radio can read them."
                )
                .lettering(.small, palette.quiet)
                ForEach(people, id: \.id) { person in
                    ChoiceRow(
                        model.name(of: person.id),
                        detail: Texts.detail(
                            of: person,
                            privacy: People.privacy(of: person.id, nodes: model.nodes, isLicensed: model.isLicensed),
                            nowMillis: Int64(clock.date.timeIntervalSince1970 * 1_000)
                        ),
                        isSelected: model.target == person.id
                    ) {
                        screen.face(of: person.id, size: 40)
                    } onSelect: {
                        choose(person.id)
                    }
                }
                if !people.isEmpty {
                    Note(icon: .warning, text: "Radios choose their own names. A name does not prove who it is.")
                } else if model.isConnected {
                    Note(icon: .radio, text: "Your radio has not heard any other radio yet.")
                } else {
                    Note(icon: .radio, text: "The list comes from your radio. It shows when the radio is connected.")
                }
            }
        }
    }

    private func choose(_ node: NodeId?) {
        screen.model.talk(to: node)
        onBack()
    }
}
