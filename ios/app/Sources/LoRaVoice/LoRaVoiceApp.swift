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

/// The radio has to be chosen first. After that the app is the conversation.
struct RootView: View {
    @ObservedObject var screen: Screen
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let palette = colorScheme == .dark ? Palette.night : Palette.day
        Group {
            if screen.model.chosen == nil {
                RadioView(screen: screen)
            } else {
                TalkView(screen: screen)
            }
        }
        .environment(\.palette, palette)
        .tint(palette.main)
    }
}
