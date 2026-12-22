import LoRaVoiceModel
import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceRadio
import SwiftUI

/// How long the radio may take to connect before the screen offers advice.
private let patienceSeconds: UInt64 = 8

private let noticeShape = RoundedRectangle(cornerRadius: 18)
private let heardShape = Bubble(topLeft: 16, topRight: 16, bottomRight: 16, bottomLeft: 4)
private let sentShape = Bubble(topLeft: 16, topRight: 16, bottomRight: 4, bottomLeft: 16)

/// The conversation: who is speaking, the messages with the newest at the bottom, what the user is saying right
/// now, and what stands in the way of talking.
struct Conversation: View {
    @ObservedObject var screen: Screen
    /// The keyboard is up, which takes room from the conversation.
    let isTyping: Bool
    let onRadio: () -> Void
    let onSettings: () -> Void

    private static let end = "end"

    var body: some View {
        let model = screen.model
        let feed = model.feed
        let sound = model.sound
        let isLive = model.talkMode.isLive || sound.heard != nil
        VStack(spacing: 0) {
            if let speaking = model.messages.first(where: { $0.id == sound.speaking }), let from = speaking.from {
                Speaker(screen: screen, message: speaking, from: from)
                    .padding(EdgeInsets(top: 14, leading: 16, bottom: 0, trailing: 16))
            }
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: 14) {
                        if feed.isEmpty, !isLive {
                            NoMessages(reason: Texts.notSpoken(model.voiceAvailability), onSettings: onSettings)
                        }
                        ForEach(feed) { item in
                            switch item {
                            case .message(let message):
                                if let from = message.from {
                                    Heard(screen: screen, message: message, from: from)
                                } else {
                                    Sent(screen: screen, message: message)
                                }
                            case .voiceArrived(let node):
                                VoiceArrived(screen: screen, node: node)
                            }
                        }
                        if isLive {
                            Live(
                                title: model.target.map { "You, to \(model.name(of: $0)) alone, now" } ?? "You, now",
                                heard: sound.heard, isListening: sound.isListening, meter: screen.meter
                            )
                        }
                        Help(screen: screen, onRadio: onRadio, onSettings: onSettings)
                        Color.clear.frame(height: 1).id(Conversation.end)
                    }
                    .padding(EdgeInsets(top: 14, leading: 16, bottom: 18, trailing: 16))
                }
                .onAppear { proxy.scrollTo(Conversation.end, anchor: .bottom) }
                .onChange(of: feed.last?.id) { _ in toEnd(proxy) }
                .onChange(of: isLive) { _ in toEnd(proxy) }
                .onChange(of: isTyping) { _ in
                    // The keyboard needs a moment to take its room.
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { toEnd(proxy) }
                }
            }
        }
    }

    /// The newest is at the bottom, and that is where the eye should be when something new arrives.
    private func toEnd(_ proxy: ScrollViewProxy) {
        withAnimation(.easeOut(duration: 0.2)) {
            proxy.scrollTo(Conversation.end, anchor: .bottom)
        }
    }
}

extension Screen {
    /// The face of a sender: the picture of their voice if it is known, their colour and first letter if not.
    func face(of node: NodeId, size: CGFloat, back: Color? = nil) -> Face {
        Face(
            node: node, voice: model.voices[node]?.profile, letter: Texts.letter(of: model.nodes[node]), size: size,
            back: back
        )
    }
}

struct Face: View {
    let node: NodeId
    let voice: VoiceProfile?
    let letter: String
    let size: CGFloat
    /// What is behind it, or nil for the colour of a face in a bubble.
    var back: Color?
    @Environment(\.palette) private var palette

    var body: some View {
        let color = Brand.color(of: node)
        // By night a bubble is as dark as the ink.
        let fill = back ?? (palette.isDark ? Brand.hollow : Brand.ink)
        if let voice {
            VoiceAvatar(levels: voice.levels(), color: color, size: size, back: fill)
        } else {
            Text(letter)
                .font(Typeface.overpass.font(size: size * 0.42, weight: 800))
                .foregroundColor(color)
                .frame(width: size, height: size)
                .background(Circle().fill(fill))
                .accessibilityHidden(true)
        }
    }
}

// MARK: - What stands in the way

/// What stands in the way of talking, and what to do about it. Nothing, most of the time.
private struct Help: View {
    @ObservedObject var screen: Screen
    let onRadio: () -> Void
    let onSettings: () -> Void
    /// The radio has taken a while to connect.
    @State private var isSlow = false

    private static let checks = ["Is it switched on?", "Is it within a few steps?", "Is another app connected to it?"]
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        VStack(spacing: 10) {
            if model.chosen == nil {
                HelpCard(title: "No radio chosen", text: "Choose a radio first.") {
                    BrandButton("Choose radio", action: onRadio)
                }
            } else {
                switch model.bluetooth {
                case .off:
                    HelpCard(
                        title: "Bluetooth is off",
                        text: "The app talks to your radio over Bluetooth. "
                            + "Switch it on in the Control Centre or in the settings."
                    ) {}
                case .notAllowed:
                    HelpCard(
                        title: "Bluetooth is not allowed",
                        text: "The app talks to your radio over Bluetooth. Allow it to go on."
                    ) {
                        BrandButton("iPhone settings") { screen.openSettings() }
                    }
                case .missing:
                    HelpCard(
                        title: "This device has no Bluetooth",
                        text: "The app talks to your radio over Bluetooth. "
                            + "The simulator of Xcode has none: use an iPhone."
                    ) {}
                case .on, .unknown:
                    radioHelp(model.radio)
                }
            }
            switch model.sound.problem {
            case .hearingModelMissing?:
                // The words of the Android app. Here they also lead there.
                Remark(
                    "The speech recognition for your language is not installed. Get it in the settings.",
                    isBad: true, action: onSettings
                )
            case .listeningFailed?:
                Remark("The microphone or speech recognition does not work right now.", isBad: true)
            case .speakingFailed?:
                Remark("The last message could not be spoken.", isBad: true)
            case nil:
                EmptyView()
            }
            if model.sound.isBlocked {
                Remark("Another app or a call is using the sound. Messages will be spoken afterwards.")
            }
            if model.microphone == .refused, model.isConnected {
                // The phone asks once. After a no, the answer is changed where the phone keeps it.
                Remark("The microphone is not allowed. Press here to allow it in the iPhone settings of this app.") {
                    screen.openSettings()
                }
            }
        }
        .task(id: model.radio) {
            // Connecting takes a few seconds every time. Advice is for when it takes longer.
            isSlow = false
            try? await Task.sleep(nanoseconds: patienceSeconds * 1_000_000_000)
            if !Task.isCancelled {
                isSlow = true
            }
        }
    }

    @ViewBuilder private func radioHelp(_ radio: RadioState) -> some View {
        switch radio {
        case .connected:
            EmptyView()
        case .failed(.firmwareTooOld):
            HelpCard(title: "The radio needs an update", text: Texts.problem(.firmwareTooOld)) {
                BrandButton("Choose another radio", kind: .plain, action: onRadio)
            }
        case .failed(.unreachable):
            advice(title: "The radio does not answer", canRetry: true)
        case .reconnecting:
            advice(title: "The radio does not answer", canRetry: false)
        case .connecting, .disconnected:
            if isSlow {
                advice(title: "Connecting to the radio", canRetry: false)
            }
        }
    }

    private func advice(title: String, canRetry: Bool) -> some View {
        HelpCard(title: title, text: nil) {
            ForEach(Help.checks, id: \.self) { check in
                HStack(spacing: 10) {
                    Circle().fill(palette.ink).frame(width: 10, height: 10)
                    Text(check).lettering(.body, palette.ink)
                }
                .frame(minHeight: 30)
            }
            Color.clear.frame(height: 4)
            if canRetry {
                BrandButton("Try again") { screen.model.tryAgain() }
            }
            BrandButton("Choose another radio", kind: .plain, action: onRadio)
        }
    }
}

private struct HelpCard<Content: View>: View {
    private let title: String
    private let text: String?
    private let content: Content
    @Environment(\.palette) private var palette

    init(title: String, text: String?, @ViewBuilder content: () -> Content) {
        self.title = title
        self.text = text
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .lettering(.heading, palette.ink)
                .accessibilityAddTraits(.isHeader)
            if let text {
                Text(text)
                    .lettering(.body, palette.ink)
                    .padding(.bottom, 6)
            }
            content
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .surface(cardShape, fill: palette.card, shadow: palette.shadow, drop: 5)
    }
}

/// A short remark in the conversation, about something that is not a message.
private struct Remark: View {
    private let text: String
    private let isBad: Bool
    private let action: (() -> Void)?
    @Environment(\.palette) private var palette

    /// - Parameter action: what pressing the remark does, if it does anything.
    init(_ text: String, isBad: Bool = false, action: (() -> Void)? = nil) {
        self.text = text
        self.isBad = isBad
        self.action = action
    }

    var body: some View {
        if let action {
            Button(action: action) {
                words
            }
            .buttonStyle(Pressable())
            .frame(maxWidth: .infinity)
        } else {
            words.frame(maxWidth: .infinity)
        }
    }

    private var words: some View {
        Text(text)
            .lettering(.small.with(weight: 700), isBad ? palette.bad : palette.ink)
            .multilineTextAlignment(.center)
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .frame(minHeight: action == nil ? nil : touchTarget)
            .surface(noticeShape, fill: palette.card, shadow: palette.shadow)
    }
}

private struct NoMessages: View {
    /// Why messages are shown and not spoken, if they are not.
    let reason: String?
    let onSettings: () -> Void

    var body: some View {
        VStack(spacing: 10) {
            Remark("Messages appear here. They are not stored.")
            if let reason {
                Remark(reason, action: onSettings)
            }
        }
    }
}

// MARK: - Messages

/// The voice of a node arrived. It is also the moment to say what a voice does not prove.
private struct VoiceArrived: View {
    @ObservedObject var screen: Screen
    let node: NodeId
    @Environment(\.palette) private var palette

    var body: some View {
        HStack(spacing: 8) {
            screen.face(of: node, size: 32)
            VStack(alignment: .leading, spacing: 0) {
                Text(Texts.voiceArrived(from: screen.model.name(of: node), bytes: Models.profileBytes))
                    .lettering(.small.with(size: 13, weight: 700), palette.ink)
                Text("A familiar voice or name does not prove who sent a message.")
                    .lettering(.small.with(size: 12, line: 16), palette.quiet)
            }
        }
        .padding(EdgeInsets(top: 6, leading: 6, bottom: 6, trailing: 14))
        .surface(noticeShape, fill: palette.card, shadow: palette.shadow)
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
    }
}

/// A message of somebody else, with a border in their colour. Pressing the sender is the way to talk to them
/// alone.
private struct Heard: View {
    @ObservedObject var screen: Screen
    let message: ChatMessage
    let from: NodeId
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        let isSpeaking = model.sound.speaking == message.id
        let canAnswer = model.target != from
        let canRepeat = model.canSpeak && !isSpeaking
        VStack(alignment: .leading, spacing: 8) {
            Button {
                model.talk(to: from)
            } label: {
                HStack(spacing: 10) {
                    screen.face(of: from, size: 44)
                    VStack(alignment: .leading, spacing: 0) {
                        HStack(spacing: 8) {
                            if let name = Texts.ownName(of: model.nodes[from]) {
                                Text(name)
                                    .lettering(.label.with(size: 15), palette.ink)
                                    .lineLimit(1)
                            }
                            Text(String(describing: from))
                                .lettering(.mono.with(size: 12, weight: 500), palette.quiet)
                        }
                        Text(Texts.spoken(message, canSpeak: model.canSpeak))
                            .lettering(.small.with(size: 13), palette.quiet)
                    }
                }
                .contentShape(buttonShape)
            }
            .buttonStyle(Pressable())
            .disabled(!canAnswer)
            .accessibilityElement(children: .combine)
            .accessibilityHint("Talk to \(model.name(of: from)) alone")
            Text(message.text)
                .lettering(isSpeaking ? .body.with(size: 19, line: 25, weight: 600) : .body, palette.ink)
            HStack(spacing: 12) {
                HStack(spacing: 8) {
                    Text(Texts.bytes(message.text.utf8.count)).lettering(.mono, palette.ink)
                    if message.isDirect {
                        Text("to you alone").lettering(.small.with(size: 13), palette.quiet)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityElement(children: .combine)
                if !message.isDirect, canRepeat {
                    Pill(.again, "Again") { model.speakAgain(message.id) }
                }
            }
            // What came to the user alone is answered the same way, and the button says so.
            if message.isDirect, canAnswer || canRepeat {
                HStack(spacing: 10) {
                    Spacer(minLength: 0)
                    if canAnswer {
                        Pill(.reply, "Reply") { model.talk(to: from) }
                    }
                    if canRepeat {
                        Pill(.again, "Again") { model.speakAgain(message.id) }
                    }
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .surface(
            heardShape, fill: palette.card, edge: Brand.color(of: from), edgeWidth: 4, shadow: palette.shadow, drop: 5
        )
        .padding(.trailing, 40)
    }
}

/// A small button under a message.
private struct Pill: View {
    private let icon: Pictures.Icon
    private let text: String
    private let action: () -> Void
    @Environment(\.palette) private var palette

    init(_ icon: Pictures.Icon, _ text: String, action: @escaping () -> Void) {
        self.icon = icon
        self.text = text
        self.action = action
    }

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Icon(icon, size: 18, color: palette.ink)
                Text(text).lettering(.small.with(weight: 700), palette.ink)
            }
            .padding(.horizontal, 14)
            .frame(minHeight: 44)
            .surface(Capsule(), fill: .clear, edge: palette.ink)
        }
        .buttonStyle(Pressable())
    }
}

/// A message of the user, with its size and what became of it. One for a single node has a border in the colour
/// of that node, as the messages of that node have.
private struct Sent: View {
    @ObservedObject var screen: Screen
    let message: ChatMessage
    @Environment(\.palette) private var palette

    var body: some View {
        let to = message.to
        VStack(alignment: .leading, spacing: 3) {
            Text(to.map { "You, to \(screen.model.name(of: $0)) alone" } ?? "You")
                .lettering(.small.with(weight: 800), palette.quiet)
            Text(message.text).lettering(.body, palette.ink)
            HStack(spacing: 8) {
                Text(Texts.bytes(message.text.utf8.count)).lettering(.mono, palette.ink)
                if let delivery = message.delivery {
                    let outcome = Texts.delivery(delivery)
                    Text(outcome.text)
                        .lettering(
                            .small.with(size: 13, weight: outcome.isBad ? 700 : 400),
                            outcome.isBad ? palette.bad : palette.quiet
                        )
                }
            }
            .padding(.top, 5)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .surface(
            sentShape, fill: palette.card, edge: to.map(Brand.color(of:)), edgeWidth: 4, shadow: palette.shadow,
            drop: 5
        )
        .accessibilityElement(children: .combine)
        .frame(maxWidth: .infinity, alignment: .trailing)
        .padding(.leading, 48)
    }
}

/// What the user is saying right now, as far as it is recognised, and how much of a message it fills.
private struct Live: View {
    let title: String
    let heard: String?
    let isListening: Bool
    let meter: Meter
    @Environment(\.palette) private var palette

    var body: some View {
        let text = heard ?? ""
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Text(title)
                    .lettering(.small.with(weight: 800), palette.ink)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Level(meter: meter, isListening: isListening)
            }
            // Changes several times a second. Reading it out would keep a screen reader talking over the user.
            Text(text.isEmpty ? (isListening ? "Listening" : "Preparing the microphone") : text)
                .lettering(.body.with(size: 22, line: 28, weight: 700), text.isEmpty ? palette.quiet : palette.ink)
                .padding(.top, 6)
                .accessibilityHidden(!text.isEmpty)
            Capsule()
                .fill(palette.track)
                .frame(height: 8)
                .overlay(alignment: .leading) {
                    GeometryReader { proxy in
                        // The bar starts again with every message that the text fills.
                        Capsule()
                            .fill(Brand.teal)
                            .frame(width: proxy.size.width * CGFloat(Feed.share(ofMessage: text.utf8.count)))
                    }
                }
                .padding(.top, 14)
            SizeLine(text: text)
                .padding(.top, 6)
                .accessibilityHidden(true)
        }
        .padding(EdgeInsets(top: 14, leading: 16, bottom: 16, trailing: 16))
        .surface(sentShape, fill: palette.card, edge: palette.main, edgeWidth: 4, shadow: palette.shadow, drop: 5)
        .padding(.leading, 24)
    }
}

/// Bars that rise with what the microphone hears, which shows that it works. They say nothing to somebody who
/// cannot see them. They watch the level themselves: it changes too often for the rest of the screen to follow.
private struct Level: View {
    @ObservedObject var meter: Meter
    let isListening: Bool
    @Environment(\.palette) private var palette

    var body: some View {
        LevelBars(level: isListening ? meter.level : 0, color: palette.good)
            .frame(width: 32, height: 22)
            .accessibilityHidden(true)
    }
}

/// Who is speaking, large enough to see from an arm's length.
private struct Speaker: View {
    @ObservedObject var screen: Screen
    let message: ChatMessage
    let from: NodeId

    var body: some View {
        let color = Brand.color(of: from)
        let voice = message.voice == .theirs ? screen.model.voices[from]?.profile : nil
        HStack(spacing: 14) {
            ZStack {
                Circle().fill(color)
                Circle().fill(Brand.hollow).padding(4)
                if let voice {
                    VoicePrint(
                        levels: voice.levels(), color: color, strokes: 48, base: 50, reach: 70, width: 6, hollow: nil
                    )
                    .frame(width: 76, height: 76)
                } else {
                    screen.face(of: from, size: 76, back: Brand.hollow)
                }
            }
            .frame(width: 84, height: 84)
            VStack(alignment: .leading, spacing: 6) {
                Text(screen.model.name(of: from))
                    .lettering(.heading, .white)
                    .lineLimit(1)
                Text(voice == nil ? "Speaking, in a neutral voice" : "Speaking, in their voice")
                    .lettering(.small, Brand.softOnDark)
                Loop(seconds: 2.4, still: 0.45) { turn in
                    WaveBars(color: .white, played: Int(turn * Double(Pictures.wave.count)))
                }
                .frame(height: 30)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(14)
        .background(cardShape.fill(Brand.ink))
        .accessibilityElement(children: .combine)
    }
}
