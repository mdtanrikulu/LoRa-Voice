import LoRaVoiceModel
import LoRaVoiceNode
import LoRaVoiceProtocol
import SwiftUI

/// A walkie-talkie: the conversation under the sky, and the talk button on the hills.
struct TalkView: View {
    @ObservedObject var screen: Screen
    let onRadio: () -> Void
    let onPeople: () -> Void
    let onSettings: () -> Void

    @State private var isTyping = false
    @Environment(\.palette) private var palette

    var body: some View {
        VStack(spacing: 0) {
            TalkHeader(screen: screen, onRadio: onRadio, onPeople: onPeople, onSettings: onSettings)
            Conversation(screen: screen, isTyping: isTyping, onRadio: onRadio, onSettings: onSettings)
            if let target = screen.model.target {
                Alone(screen: screen, target: target)
                    .padding(.bottom, 12)
            }
            if isTyping {
                Typing(screen: screen) { isTyping = false }
            } else {
                Console(screen: screen) { isTyping = true }
            }
        }
        .pageWide()
        .background { backdrop }
    }

    /// The sky and the hills, from one edge of the screen to the other. They are behind the keyboard too, so they
    /// stay where they are when it comes up.
    private var backdrop: some View {
        ZStack(alignment: .bottom) {
            palette.sky
            Hills().frame(height: 330)
        }
        .ignoresSafeArea()
    }
}

/// The radio and how it is doing, which is also the way to another radio, and the people and the settings.
private struct TalkHeader: View {
    @ObservedObject var screen: Screen
    let onRadio: () -> Void
    let onPeople: () -> Void
    let onSettings: () -> Void
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        let isLost = model.isRadioLost
        let status = Texts.pill(
            radio: model.radio, bluetooth: model.bluetooth, hasRadio: model.chosen != nil, channel: model.channelName
        )
        HStack(spacing: 10) {
            Button(action: onRadio) {
                HStack(spacing: 10) {
                    Badge(
                        icon: .radio,
                        back: model.isConnected ? Brand.green : isLost ? Brand.signal : Brand.grey,
                        tint: model.isConnected ? .white : Brand.ink
                    )
                    VStack(alignment: .leading, spacing: 0) {
                        Text(Texts.name(of: model.chosen))
                            .lettering(.label.with(size: 15, line: 18), isLost ? .white : palette.ink)
                            .lineLimit(1)
                        Text(status)
                            .lettering(.small.with(size: 13, line: 16), isLost ? Brand.softOnDark : palette.quiet)
                            .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(EdgeInsets(top: 6, leading: 6, bottom: 6, trailing: 16))
                .surface(Capsule(), fill: isLost ? Brand.ink : palette.card, shadow: palette.shadow)
            }
            .buttonStyle(Pressable())
            .accessibilityElement(children: .combine)
            .accessibilityHint(model.chosen == nil ? "Choose radio" : "Choose another radio")
            RoundButton(icon: .people, label: "People", size: 52, action: onPeople)
            RoundButton(icon: .tune, label: "Settings", size: 52, action: onSettings)
        }
        .padding(EdgeInsets(top: 12, leading: 16, bottom: 0, trailing: 16))
    }
}

/// Whom the user talks to alone, where it cannot be overlooked, and the way back to everyone.
private struct Alone: View {
    @ObservedObject var screen: Screen
    let target: NodeId
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        HStack(spacing: 10) {
            screen.face(of: target, size: 40, back: Brand.hollow)
            Text("To \(model.name(of: target)) alone")
                .lettering(.label.with(size: 15, line: 18), .white)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button {
                model.talk(to: nil)
            } label: {
                Text("Everyone")
                    .lettering(.small.with(weight: 800), Brand.ink)
                    .padding(.horizontal, 16)
                    .frame(minHeight: 44)
                    .background(Capsule().fill(Brand.sun))
                    .contentShape(Capsule())
            }
            .buttonStyle(Pressable())
            .accessibilityLabel("Talk to everyone on \(model.channelName) again")
        }
        .padding(6)
        .surface(Capsule(), fill: Brand.ink, edge: Brand.color(of: target), edgeWidth: 3, shadow: palette.shadow)
        .padding(.horizontal, 16)
    }
}

/// The talk button with the way to typing on one side and the lock on the other, and what the button does.
private struct Console: View {
    @ObservedObject var screen: Screen
    let onType: () -> Void
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        let mode = model.talkMode
        let title = Texts.talkTitle(mode)
        let speaker = model.sound.speakingFor.map(model.name(of:))
        let isLocked = mode == .handsFree
        let isLit = isLocked || mode == .held
        VStack(spacing: 0) {
            HStack(spacing: 26) {
                RoundButton(icon: .keyboard, label: "Type a message", isEnabled: model.isConnected, action: onType)
                TalkButton(
                    mode: mode, size: 156, title: title,
                    onHold: { model.setTalking($0) }, onHandsFree: { model.setHandsFree($0) },
                    onAllow: { screen.allowMicrophone() }
                )
                RoundButton(
                    icon: isLocked ? .lock : .lockOpen,
                    label: isLocked ? "Switch the microphone off" : "Keep the microphone on",
                    back: isLit ? Brand.ink : nil,
                    tint: isLit ? Brand.sun : nil,
                    isEnabled: mode.canTalk
                ) {
                    model.setHandsFree(!isLocked)
                }
            }
            // What the button does is its name for a screen reader, so the title is not read twice.
            Text(title)
                .lettering(.heading.with(size: 22, line: 26), .white)
                .padding(.top, 18)
                .accessibilityHidden(true)
            Text(Texts.talkHint(mode, audience: model.audience, speaker: speaker))
                .lettering(.small, Brand.softOnDark)
                .multilineTextAlignment(.center)
                .padding(.top, 2)
        }
        .frame(maxWidth: .infinity)
        .padding(EdgeInsets(top: 0, leading: 16, bottom: 14, trailing: 16))
    }
}

private let fieldShape = RoundedRectangle(cornerRadius: 18)

/// Typing instead of talking: the text, how much of a message it fills, and the way back to the button.
private struct Typing: View {
    @ObservedObject var screen: Screen
    let onClose: () -> Void
    @State private var draft = ""
    @FocusState private var isFocused: Bool
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        let hint = model.target.map { "Message to \(model.name(of: $0)) alone" } ?? "Message to \(model.channelName)"
        let isBlank = draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                TextField("", text: $draft, prompt: Text(hint).foregroundColor(palette.quiet), axis: .vertical)
                    .lettering(.body, palette.ink)
                    .lineLimit(1...4)
                    .focused($isFocused)
                    .tint(palette.ink)
                    .padding(.horizontal, 18)
                    .padding(.vertical, 16)
                    .frame(minHeight: 56)
                    .surface(fieldShape, fill: palette.card, shadow: palette.shadow)
                    .accessibilityLabel(hint)
                RoundButton(
                    icon: .send, label: "Send", back: palette.main, tint: palette.onMain,
                    isEnabled: !isBlank && model.isConnected
                ) {
                    model.send(draft)
                    draft = ""
                }
            }
            HStack(spacing: 8) {
                SizeLine(text: draft)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button(action: onClose) {
                    Icon(.mic, color: palette.ink)
                        .frame(width: touchTarget, height: touchTarget)
                        .contentShape(Circle())
                }
                .buttonStyle(Pressable())
                .accessibilityLabel("Back to talking")
            }
            .padding(.leading, 14)
            .surface(fieldShape, fill: palette.card, shadow: palette.shadow)
        }
        .padding(EdgeInsets(top: 0, leading: 16, bottom: 14, trailing: 16))
        .onAppear {
            // The field takes the keyboard as soon as it shows, which is a moment after it appears.
            DispatchQueue.main.async { isFocused = true }
        }
    }
}

/// The size of a text that is not sent yet: of one message, or of how many it takes.
struct SizeLine: View {
    let text: String
    @Environment(\.palette) private var palette

    var body: some View {
        let size = Texts.size(of: text)
        HStack(spacing: 8) {
            Text(size.bytes).lettering(.mono, palette.ink)
            Text(size.messages).lettering(.small.with(size: 13), palette.quiet)
        }
        .accessibilityElement(children: .combine)
    }
}
