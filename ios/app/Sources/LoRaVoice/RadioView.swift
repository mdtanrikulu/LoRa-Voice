import LoRaVoiceModel
import SwiftUI

/// Finds the radio: says what is needed, looks, and lets the user choose.
struct RadioView: View {
    @ObservedObject var screen: Screen
    @Environment(\.palette) private var palette

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                if screen.hasBegun {
                    search
                } else {
                    welcome
                }
            }
            .padding(24)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(palette.sky.ignoresSafeArea())
        .onAppear {
            if screen.hasBegun {
                screen.model.lookForRadios()
            }
        }
        .onDisappear {
            screen.model.stopLooking()
        }
    }

    @ViewBuilder private var welcome: some View {
        Text("LoRa-Voice")
            .font(.lvHero)
            .foregroundColor(palette.onSky)
        Text("Talk over LoRa with a Meshtastic radio.")
            .font(.lvHeading)
            .foregroundColor(palette.onSky)
        Text("This first version for iPhone sends and shows messages as text. Listening and speaking are not built yet.")
            .font(.lvBody)
            .foregroundColor(palette.onSky)
        Card {
            Text("A Meshtastic radio")
                .font(.lvLabel)
                .foregroundColor(palette.ink)
            Text("Switched on and near this phone.")
                .font(.lvSmall)
                .foregroundColor(palette.quiet)
        }
        Button("Choose radio") {
            screen.begin()
        }
        .buttonStyle(MainButtonStyle())
        Text("iOS asks whether the app may use Bluetooth. That is how it reaches the radio.")
            .font(.lvSmall)
            .foregroundColor(palette.onSky)
    }

    @ViewBuilder private var search: some View {
        let model = screen.model
        if let problem = bluetoothProblem {
            Text("Bluetooth is needed")
                .font(.lvTitle)
                .foregroundColor(palette.onSky)
            Text(problem)
                .font(.lvBody)
                .foregroundColor(palette.onSky)
        } else if model.found.isEmpty {
            Text("Looking for your radio")
                .font(.lvTitle)
                .foregroundColor(palette.onSky)
            Text("Switch your Meshtastic radio on and keep it close to this phone.")
                .font(.lvBody)
                .foregroundColor(palette.onSky)
            ProgressView()
            Card {
                Text("Is the radio on?")
                    .font(.lvLabel)
                    .foregroundColor(palette.ink)
                Text("Its screen or a lamp shows it. Charge it if nothing happens.")
                    .font(.lvSmall)
                    .foregroundColor(palette.quiet)
            }
            Card {
                Text("Is another app connected to it?")
                    .font(.lvLabel)
                    .foregroundColor(palette.ink)
                Text("A radio talks to one app at a time. Close the Meshtastic app, on other phones too.")
                    .font(.lvSmall)
                    .foregroundColor(palette.quiet)
            }
        } else {
            Text("Choose your radio")
                .font(.lvTitle)
                .foregroundColor(palette.onSky)
            Text("The name is on its screen, or on the label on its back.")
                .font(.lvBody)
                .foregroundColor(palette.onSky)
            ForEach(model.found) { radio in
                Button {
                    model.choose(radio)
                } label: {
                    Card {
                        Text(Texts.name(of: SavedRadio(id: radio.id, name: radio.name)))
                            .font(.lvLabel)
                            .foregroundColor(palette.ink)
                        Text(Texts.signal(radio.signal))
                            .font(.lvSmall)
                            .foregroundColor(palette.quiet)
                    }
                }
                .buttonStyle(.plain)
            }
            Text("iOS may ask for a PIN. It is on the screen of the radio. Radios without a screen use 123456, unless somebody changed it.")
                .font(.lvSmall)
                .foregroundColor(palette.onSky)
        }
    }

    /// What is wrong with Bluetooth, or nil if it can be used.
    private var bluetoothProblem: String? {
        switch screen.model.bluetooth {
        case .off, .notAllowed, .missing: return screen.model.status
        case .on, .unknown: return nil
        }
    }
}
