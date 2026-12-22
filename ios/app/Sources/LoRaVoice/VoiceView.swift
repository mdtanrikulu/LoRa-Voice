import LoRaVoiceModel
import LoRaVoiceProtocol
import SwiftUI

/// Records the user's voice, shows it and lets them decide who may have it. A step of the setup, and there later.
struct VoiceView: View {
    @ObservedObject var screen: Screen
    let isSetup: Bool
    /// Leaves the screens of the voice, with or without one.
    let onDone: () -> Void
    /// The user wants another recording although there is a voice.
    @State private var isAgain = false
    @Environment(\.palette) private var palette
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        let model = screen.model
        Group {
            if !model.recording.isIdle {
                RecordingPage(screen: screen, isSetup: isSetup).onDeep(palette)
            } else if let profile = model.ownVoice, !isAgain {
                ReadyPage(screen: screen, profile: profile, isSetup: isSetup, onAgain: { isAgain = true }, onDone: onDone)
                    .onDeep(palette)
            } else {
                IntroPage(
                    screen: screen, isSetup: isSetup, onLeave: model.ownVoice == nil ? onDone : { isAgain = false }
                )
            }
        }
        .onChange(of: model.ownVoice) { _ in
            isAgain = false
        }
        .onChange(of: scenePhase) { phase in
            // Nobody listens to a sample of an app that is not on the screen, and nobody means to go on recording
            // there.
            if phase == .background {
                leave()
            }
        }
        .onDisappear(perform: leave)
    }

    private func leave() {
        screen.model.cancelRecording()
        screen.model.stopSample()
    }
}

// MARK: - Before a recording

/// Says what a voice profile is and what sharing it means, and asks for consent.
private struct IntroPage: View {
    @ObservedObject var screen: Screen
    let isSetup: Bool
    let onLeave: () -> Void
    /// Consent is asked for before every recording, since the next one may be of somebody else.
    @State private var hasConsent = false
    /// The phone is asking the user for the microphone, and the recording begins with a yes.
    @State private var isAsking = false
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        let hasVoice = model.ownVoice != nil
        let reason = Texts.noVoice(model.voiceAvailability)
        StepPage {
            Story(levels: model.ownVoice?.levels())
        } content: {
            if isSetup {
                StepBars(active: 2)
            }
            TitleBlock(title: "Give your messages your voice", text: Texts.voiceIntro())
            Note(
                icon: .warning,
                text: "Whoever receives the profile can make a machine say anything in your voice. "
                    + "You cannot reliably take it back. Nobody gets it until you choose so."
            )
            if case .idle(let problem?) = model.recording {
                Text(Texts.voiceProblem(problem)).lettering(.small.with(weight: 700), palette.bad)
            }
            if let reason {
                Text(reason).lettering(.body, palette.ink)
            } else {
                CheckRow(
                    "This is my own voice, and I agree that a voice profile is made from it and stored on this phone.",
                    isChecked: hasConsent
                ) { hasConsent = $0 }
                if model.microphone == .refused {
                    Text("Recording needs the microphone.").lettering(.small.with(weight: 700), palette.bad)
                    Text("Allow it in the iPhone settings of this app.").lettering(.small, palette.quiet)
                }
            }
        } buttons: {
            BrandButton(hasVoice ? "Record again" : "Record my voice", isEnabled: reason == nil && hasConsent) {
                record()
            }
            if model.microphone == .refused {
                TextLink("iPhone settings") { screen.openSettings() }
            }
            TextLink(isSetup && !hasVoice ? "Not now, sound neutral" : "Back", action: onLeave)
        }
        .onChange(of: model.microphone) { access in
            if isAsking, access == .allowed {
                model.recordVoice()
            }
            isAsking = false
        }
    }

    private func record() {
        // The first time the phone asks for the microphone, and the app model leaves it at that.
        isAsking = screen.model.microphone == .notAsked
        screen.model.recordVoice()
    }
}

/// A recording becomes a voice, and the voice fits into a few bytes: the story of this step as a picture.
private struct Story: View {
    /// The voice of the user, if there is one.
    let levels: [Int]?
    @Environment(\.palette) private var palette

    /// Without a voice of the user the picture shows one that nobody has.
    /// Every step says its type: left to itself, the compiler takes too long over sums like these.
    private static let nobody: [Int] = (0..<192).map { (index: Int) -> Int in
        let turn = Double(index)
        let wave: Double = sin(turn * 0.37) * cos(turn * 0.11)
        let level: Double = 7.5 + 6 * wave
        return Int(level.rounded())
    }

    var body: some View {
        HStack(spacing: 10) {
            WaveBars(color: .white, played: Pictures.wave.count).frame(width: 78, height: 54)
            Icon(.arrow, size: 22, color: Brand.mint)
            VoicePrint(levels: levels ?? Story.nobody, color: Brand.sun, strokes: 64, width: 3.4)
                .frame(width: 108, height: 108)
            Icon(.arrow, size: 22, color: Brand.mint)
            Text(Texts.bytes(Models.profileBytes))
                .lettering(.mono.with(size: 15), Brand.ink)
                .padding(.horizontal, 10)
                .padding(.vertical, 8)
                .background(RoundedRectangle(cornerRadius: 8).fill(Brand.sun))
        }
        .frame(maxWidth: .infinity)
        .frame(height: 156)
        .background(palette.deep)
        .accessibilityHidden(true)
    }
}

// MARK: - While recording

/// A ring that fills as the recording gets long enough, with a stroke for every moment of it.
private struct RecordingPage: View {
    @ObservedObject var screen: Screen
    let isSetup: Bool
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        let isComputing = model.recording == .computing
        let seconds = self.seconds
        StepPage {
            EmptyView()
        } content: {
            if isSetup {
                StepBars(active: 2)
            }
            HStack(alignment: .bottom) {
                Text(isComputing ? "Making your voice" : "Recording")
                    .lettering(.title, palette.ink)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityAddTraits(.isHeader)
                if !isComputing {
                    Text(Texts.recordingTime(seconds: seconds))
                        .lettering(.mono.with(size: 26, line: 30), Brand.sun)
                        .accessibilityHidden(true)
                }
            }
            ZStack {
                if isComputing {
                    Loop(seconds: 1.4, still: 1) { turn in
                        RecordingRing(heard: [], isComputing: true, share: turn)
                    }
                } else {
                    RecordingRing(heard: heard, isComputing: false, share: nil)
                }
                Icon(.mic, size: 44, color: .white)
            }
            .aspectRatio(1, contentMode: .fit)
            .frame(maxWidth: 300)
            .frame(maxWidth: .infinity)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(Texts.recorded(seconds: seconds))
            Text(isComputing ? "This takes a few seconds." : Texts.recordingAdvice(seconds: seconds))
                .lettering(.heading, palette.ink)
                .multilineTextAlignment(.center)
                .frame(maxWidth: .infinity)
            if !isComputing {
                Text("Speak normally in a quiet place, for example by describing your day. The words do not matter.")
                    .lettering(.body, palette.quiet)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: .infinity)
            }
        } buttons: {
            if !isComputing {
                HStack(spacing: 10) {
                    BrandButton("Cancel", kind: .plain) { model.cancelRecording() }
                    BrandButton("Finish", kind: .sun, isEnabled: seconds >= VoiceRecording.minSeconds) {
                        model.finishRecording()
                    }
                }
            }
            Text("The recording is not stored and never leaves this phone.")
                .lettering(.small, palette.quiet)
                .multilineTextAlignment(.center)
                .frame(maxWidth: .infinity)
                .padding(.top, 6)
        }
    }

    private var seconds: Int {
        if case .recording(let seconds, _, _) = screen.model.recording {
            return seconds
        }
        return 0
    }

    private var heard: [Float] {
        if case .recording(_, _, let levels) = screen.model.recording {
            return levels
        }
        return []
    }
}

// MARK: - The voice

/// Shows the voice that was made: its picture, its bytes and its sound, and asks who may have it.
private struct ReadyPage: View {
    @ObservedObject var screen: Screen
    let profile: VoiceProfile
    let isSetup: Bool
    let onAgain: () -> Void
    let onDone: () -> Void
    @State private var isDeleting = false
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        StepPage {
            EmptyView()
        } content: {
            Text("This is your voice")
                .lettering(.title, palette.ink)
                .accessibilityAddTraits(.isHeader)
            HStack(spacing: 16) {
                VoicePrint(levels: profile.levels(), color: Brand.sun)
                    .frame(width: 150, height: 150)
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel("A picture of your voice")
                VStack(alignment: .leading, spacing: 4) {
                    Text(Texts.bytes(profile.bytes.count)).lettering(.mono.with(size: 28, line: 30), Brand.sun)
                    Text(Texts.voiceValues(profile.dimension)).lettering(.body.with(size: 15), palette.quiet)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            HexStrip(packet: profile.bytes)
            if model.voiceAvailability == .ready {
                SampleButton(screen: screen)
            }
            if case .idle(let problem?) = model.recording {
                Text(Texts.voiceProblem(problem)).lettering(.small.with(weight: 700), palette.bad)
            }
            SectionTitle("Who may have your voice")
            SharingChoice(screen: screen)
        } buttons: {
            HStack(spacing: 10) {
                BrandButton("Record again", kind: .plain, action: onAgain)
                BrandButton(isSetup ? "Continue" : "Done", kind: .sun, action: onDone)
            }
            if !isSetup {
                TextLink("Delete my voice") { isDeleting = true }
            }
        }
        .alert("Delete your voice profile from this phone?", isPresented: $isDeleting) {
            Button("Delete", role: .destructive) { model.deleteVoice() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text(
                "Nodes that already have it learn of this only when they ask again, after a day or more, "
                    + "and a modified node can keep it for ever."
            )
        }
    }
}

/// The first bytes of the packet, in the colours of the website: what says that this is a voice, the model it is
/// for, the scale, and then the values, brighter the further they are from the middle.
private struct HexStrip: View {
    let packet: [UInt8]

    private static let rows = 2
    private static let columns = 13

    var body: some View {
        VStack(spacing: 3) {
            ForEach(0..<HexStrip.rows, id: \.self) { row in
                HStack(spacing: 3) {
                    ForEach(0..<HexStrip.columns, id: \.self) { column in
                        cell(row * HexStrip.columns + column)
                    }
                }
            }
        }
        .accessibilityHidden(true)
    }

    @ViewBuilder private func cell(_ index: Int) -> some View {
        if index < packet.count {
            let byte = packet[index]
            let colors = self.colors(of: byte, at: index)
            Text(String(format: "%02x", byte))
                .lettering(.mono.with(size: 11, line: 12), colors.front)
                .lineLimit(1)
                .frame(maxWidth: .infinity)
                .frame(height: 24)
                .background(RoundedRectangle(cornerRadius: 4).fill(colors.back))
        } else {
            Color.clear.frame(maxWidth: .infinity).frame(height: 24)
        }
    }

    private func colors(of byte: UInt8, at index: Int) -> (back: Color, front: Color) {
        switch index {
        case ..<4: return (Brand.quietOnDark, Brand.ink)
        case ..<8: return (Brand.mint, Brand.ink)
        case ..<12: return (.white, Brand.ink)
        default:
            // Two values to a byte, each from 0 to 15.
            let high = abs(Double(byte >> 4) - 7.5)
            let low = abs(Double(byte & 15) - 7.5)
            let strength: Double = (high + low) / 15
            return (Brand.inkToSun(0.2 + strength * 0.6), .white)
        }
    }
}

/// Speaks a sentence in the user's voice, or stops it.
private struct SampleButton: View {
    @ObservedObject var screen: Screen
    @Environment(\.palette) private var palette

    var body: some View {
        let sample = screen.model.sample
        let isBusy = !isIdle(sample)
        VStack(alignment: .leading, spacing: 8) {
            Button {
                screen.model.toggleSample(Texts.sampleSentence)
            } label: {
                HStack(spacing: 12) {
                    Icon(isBusy ? .stop : .play, size: 20, color: Brand.ink)
                        .frame(width: 44, height: 44)
                        .background(Circle().fill(Brand.sun))
                    VStack(alignment: .leading, spacing: 4) {
                        Text(Texts.sample(sample)).lettering(.body.with(weight: 600), palette.ink)
                        wave(isSpeaking: sample == .speaking).frame(height: 20)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(EdgeInsets(top: 8, leading: 8, bottom: 8, trailing: 12))
                .frame(minHeight: 60)
                .surface(noteShape, fill: .clear, edge: palette.line)
            }
            .buttonStyle(Pressable())
            if case .idle(let problem?) = sample {
                Text(Texts.sampleProblem(problem)).lettering(.small.with(weight: 700), Brand.softOnDark)
            }
        }
    }

    private func isIdle(_ sample: VoiceSample) -> Bool {
        if case .idle = sample {
            return true
        }
        return false
    }

    @ViewBuilder private func wave(isSpeaking: Bool) -> some View {
        if isSpeaking {
            Loop(seconds: 2.4, still: 1) { turn in
                WaveBars(color: Brand.sun, played: Int(turn * Double(Pictures.wave.count)))
            }
        } else {
            WaveBars(color: Brand.sun, played: 0)
        }
    }
}

/// Who may have the voice. Nobody, until the user says otherwise.
struct SharingChoice: View {
    @ObservedObject var screen: Screen
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        // What the rows show is read here and not inside the loops. SwiftUI draws the rows of a loop again only
        // if the loop differs from the one before, and one that holds nothing but the model never does: it is
        // the same model, whatever has changed inside it.
        let sharing = model.sharing
        let chosen = model.chosenNodes
        let known = model.nodes
        VStack(alignment: .leading, spacing: 8) {
            ForEach(SharingMode.allCases, id: \.self) { mode in
                ChoiceRow(Texts.sharing(mode), isSelected: sharing == mode) { model.setSharing(mode) }
            }
            if sharing == .chosen {
                let nodes = self.nodes
                if nodes.isEmpty {
                    Text("Radios appear here when yours is connected and knows them.")
                        .lettering(.small, palette.quiet)
                }
                ForEach(nodes, id: \.self) { node in
                    CheckRow(Texts.choice(of: known[node], id: node), isChecked: chosen.contains(node)) {
                        model.setChosen(node, $0)
                    }
                }
            }
        }
    }

    /// The radios that the user's radio knows, and those that were chosen before and are not known now: they
    /// have to stay in sight to be taken back.
    private var nodes: [NodeId] {
        let model = screen.model
        let known = model.people.map(\.id)
        let others = model.chosenNodes.subtracting(known).sorted { $0.raw < $1.raw }
        return known + others
    }
}
