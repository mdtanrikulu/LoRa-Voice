import LoRaVoiceModel
import SwiftUI

@main
struct LoRaVoiceApp: App {
    @StateObject private var screen = Screen()

    var body: some Scene {
        WindowGroup {
            RootView(screen: screen)
        }
    }
}

/// The screens that are opened on top of the first one.
private enum Route: Hashable {
    /// The radio, the models and the voice as steps of the setup.
    case setupRadio
    case setupModels
    case setupVoice
    case people
    case settings
    /// The voice, later.
    case voice
    /// Another radio, later.
    case radio
}

/// The setup comes first. After that the app is the conversation, with the people, the settings and the radio
/// one step away.
struct RootView: View {
    @ObservedObject var screen: Screen
    @State private var path: [Route] = []
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        let palette = colorScheme == .dark ? Palette.night : Palette.day
        NavigationStack(path: $path) {
            start
                .toolbar(.hidden, for: .navigationBar)
                .navigationDestination(for: Route.self) { route in
                    destination(route)
                        .toolbar(.hidden, for: .navigationBar)
                }
        }
        .environment(\.palette, palette)
        .tint(palette.main)
        .onChange(of: scenePhase) { phase in
            // Another app is on the screen, or this one again. A look at the notifications is neither.
            if phase != .inactive {
                screen.model.setOnScreen(phase == .active)
            }
        }
    }

    @ViewBuilder private var start: some View {
        if screen.model.isOnboarded {
            TalkView(screen: screen, onRadio: { go(.radio) }, onPeople: { go(.people) }, onSettings: { go(.settings) })
        } else {
            WelcomeView(models: Texts.welcomeModels(bytes: downloadSize)) {
                go(.setupRadio)
            }
        }
    }

    @ViewBuilder private func destination(_ route: Route) -> some View {
        switch route {
        case .setupRadio:
            RadioView(screen: screen, isSetup: true, onDone: { go(.setupModels) }, onLeave: { go(.setupModels) })
        case .setupModels:
            ModelsView(screen: screen, onContinue: { go(.setupVoice) })
        case .setupVoice:
            VoiceView(screen: screen, isSetup: true, onDone: finishSetup)
        case .voice:
            VoiceView(screen: screen, isSetup: false, onDone: goBack)
        case .radio:
            RadioView(screen: screen, isSetup: false, onDone: goBack, onLeave: goBack)
        case .people:
            PeopleView(screen: screen, onBack: goBack)
        case .settings:
            SettingsView(screen: screen, onVoice: { go(.voice) }, onRadio: { go(.radio) }, onBack: goBack)
        }
    }

    /// What the models for the language of the phone and for the voices take to download.
    private var downloadSize: Int64 {
        let model = screen.model
        let voice = model.isVoiceModelUsable ? model.voiceModel?.size ?? 0 : 0
        return (model.hearing?.model.size ?? 0) + voice
    }

    /// A screen that is opened twice by two quick taps would have to be left twice.
    private func go(_ route: Route) {
        if path.last != route {
            path.append(route)
        }
    }

    /// The second of two quick taps finds nothing left to close.
    private func goBack() {
        if !path.isEmpty {
            path.removeLast()
        }
    }

    /// Finishing the setup changes the first screen, which brings the user to where they talk.
    private func finishSetup() {
        screen.model.finishSetup()
        path = []
    }
}
