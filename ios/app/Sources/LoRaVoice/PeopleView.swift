import LoRaVoiceModel
import LoRaVoiceProtocol
import LoRaVoiceRadio
import SwiftUI

/// Whom to talk to: everyone on the channel, or one of the radios that this one has heard.
struct PeopleView: View {
    @ObservedObject var screen: Screen
    @Environment(\.dismiss) private var dismiss
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        NavigationStack {
            List {
                Section {
                    Button {
                        choose(nil)
                    } label: {
                        row(
                            title: "Everyone on \(Texts.name(of: model.channel))",
                            detail: "All radios on this channel hear you.",
                            isChosen: model.target == nil
                        )
                    }
                }
                Section {
                    if model.people.isEmpty {
                        Text("Your radio has not heard any other radio yet.")
                            .font(.lvSmall)
                            .foregroundColor(palette.quiet)
                    }
                    ForEach(model.people, id: \.id) { person in
                        Button {
                            choose(person.id)
                        } label: {
                            row(
                                title: Texts.name(of: person, id: person.id),
                                detail: detail(of: person),
                                isChosen: model.target == person.id
                            )
                        }
                    }
                } header: {
                    Text("One radio alone")
                } footer: {
                    Text(explanation)
                }
            }
            .navigationTitle("People")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        dismiss()
                    }
                }
            }
        }
    }

    private var explanation: String {
        let privacy = screen.model.isLicensed
            ? "Your radio is a licensed amateur station and does not encrypt, so everyone on the channel can read such messages."
            : "Your radio encrypts such messages, so that only that radio can read them."
        return "These are the radios that yours has heard. Choose one to talk to it alone. \(privacy) "
            + "Radios choose their own names. A name does not prove who it is."
    }

    private func choose(_ node: NodeId?) {
        screen.model.talk(to: node)
        dismiss()
    }

    private func detail(of person: RadioNode) -> String {
        if !screen.model.isLicensed, !person.hasKey {
            return "Your radio does not know its key yet, so nothing can be sent to it alone."
        }
        let heard = Texts.heard(agoMillis: People.heardAgo(person, nowMillis: screen.now))
        return [heard, Texts.hops(person.hops)].compactMap { $0 }.joined(separator: ", ")
    }

    private func row(title: String, detail: String, isChosen: Bool) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.lvLabel)
                    .foregroundColor(palette.ink)
                if !detail.isEmpty {
                    Text(detail)
                        .font(.lvSmall)
                        .foregroundColor(palette.quiet)
                }
            }
            Spacer()
            if isChosen {
                Image(systemName: "checkmark")
                    .foregroundColor(palette.good)
            }
        }
    }
}
