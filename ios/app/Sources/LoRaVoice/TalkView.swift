import LoRaVoiceModel
import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceRadio
import SwiftUI

/// The conversation: what was said, whom the user talks to, and a line to write on.
struct TalkView: View {
    @ObservedObject var screen: Screen
    @Environment(\.palette) private var palette
    @State private var draft = ""
    @State private var showsPeople = false

    var body: some View {
        VStack(spacing: 0) {
            header
            feed
        }
        .background(palette.ground.ignoresSafeArea())
        .safeAreaInset(edge: .bottom) {
            composer
        }
        .sheet(isPresented: $showsPeople) {
            PeopleView(screen: screen)
                .environment(\.palette, palette)
        }
    }

    // MARK: The radio

    private var header: some View {
        let model = screen.model
        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .center, spacing: 12) {
                Text(Texts.name(of: model.chosen))
                    .font(.lvHeading)
                    .foregroundColor(palette.onSky)
                    .lineLimit(1)
                Spacer()
                Menu {
                    Button("Choose another radio", role: .destructive) {
                        model.forgetRadio()
                    }
                } label: {
                    Image(systemName: "ellipsis.circle")
                        .font(.lvHeading)
                        .foregroundColor(palette.onSky)
                }
                .accessibilityLabel("More")
            }
            Text(model.status ?? "Connected, on \(Texts.name(of: model.channel))")
                .font(.lvSmall)
                .foregroundColor(palette.onSky)
            if hasFailed, model.bluetooth == .on {
                Button("Try again") {
                    model.tryAgain()
                }
                .font(.lvButton)
                .foregroundColor(palette.onSky)
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(palette.sky.ignoresSafeArea(edges: .top))
    }

    private var hasFailed: Bool {
        if case .failed = screen.model.radio {
            return true
        }
        return false
    }

    // MARK: What was said

    private var feed: some View {
        let messages = screen.model.messages
        return ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 14) {
                    if messages.isEmpty {
                        Text("Nothing was said yet. What you write here is spoken by the Android app on the other side, and shown here.")
                            .font(.lvSmall)
                            .foregroundColor(palette.quiet)
                    }
                    ForEach(messages) { message in
                        MessageRow(message: message, label: label(of: message))
                            .id(message.id)
                    }
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .onChange(of: messages.count) { _ in
                if let last = messages.last {
                    withAnimation {
                        proxy.scrollTo(last.id, anchor: .bottom)
                    }
                }
            }
        }
    }

    /// Who said it, and to whom if not to everyone.
    private func label(of message: ChatMessage) -> String {
        let nodes = screen.model.nodes
        if let from = message.from {
            let name = Texts.name(of: nodes[from], id: from)
            return message.isDirect ? "\(name), to you alone" : name
        }
        if let to = message.to {
            return "You, to \(Texts.name(of: nodes[to], id: to)) alone"
        }
        return "You"
    }

    // MARK: What the user writes

    private var composer: some View {
        let model = screen.model
        let target = model.target.map { id in model.nodes[id] ?? RadioNode(id: id, name: nil) }
        return VStack(alignment: .leading, spacing: 10) {
            Button {
                showsPeople = true
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: target == nil ? "person.3.fill" : "person.fill")
                    Text(Texts.audience(target: target, privacy: model.privacy, channel: model.channel))
                        .font(.lvSmall)
                        .multilineTextAlignment(.leading)
                    Spacer()
                    Image(systemName: "chevron.up")
                }
                .foregroundColor(model.privacy == .noKey ? palette.bad : palette.ink)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Choose whom to talk to")
            HStack(alignment: .bottom, spacing: 10) {
                TextField("Message", text: $draft, axis: .vertical)
                    .lineLimit(1...4)
                    .textFieldStyle(.roundedBorder)
                Button("Send") {
                    send()
                }
                .font(.lvButton)
                .disabled(!canSendDraft)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(palette.card.ignoresSafeArea(edges: .bottom))
    }

    private var trimmedDraft: String {
        draft.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var canSendDraft: Bool {
        screen.model.canSend && !trimmedDraft.isEmpty
    }

    private func send() {
        guard canSendDraft else {
            return
        }
        screen.model.send(trimmedDraft)
        draft = ""
    }
}

/// One message, with who said it and what became of it.
struct MessageRow: View {
    let message: ChatMessage
    let label: String
    @Environment(\.palette) private var palette

    var body: some View {
        let isMine = message.from == nil
        VStack(alignment: isMine ? .trailing : .leading, spacing: 4) {
            HStack(spacing: 6) {
                if let from = message.from {
                    Circle()
                        .fill(Brand.color(of: from))
                        .frame(width: 10, height: 10)
                }
                Text(label)
                    .font(.lvLabel)
                    .foregroundColor(palette.quiet)
            }
            Text(message.text)
                .font(.lvBody)
                .foregroundColor(isMine ? palette.onMain : palette.ink)
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(isMine ? palette.main : palette.soft)
                .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            if let delivery = message.delivery {
                Text(Texts.delivery(delivery))
                    .font(.lvSmall)
                    .foregroundColor(isBad(delivery) ? palette.bad : palette.quiet)
            }
        }
        .frame(maxWidth: .infinity, alignment: isMine ? .trailing : .leading)
    }

    private func isBad(_ delivery: ChatMessage.DeliveryState) -> Bool {
        switch delivery {
        case .notConfirmed, .noKey, .notSent: return true
        case .sending, .received, .heard: return false
        }
    }
}
