import LoRaVoiceModel
import LoRaVoiceRadio
import SwiftUI

/// How long to look or to try before the screen says that something may be wrong.
private let patienceSeconds: UInt64 = 8

/// How far the picture of the radio is drawn above the room it takes, where the clock is.
private let sceneHeadroom: CGFloat = 60

/// Finds the radio, tells what to do if none shows up, and connects to the one that is chosen.
struct RadioView: View {
    @ObservedObject var screen: Screen
    /// As a step of the setup, and not to choose another radio later.
    let isSetup: Bool
    /// Called when a radio is connected and the user goes on.
    let onDone: () -> Void
    /// Called when the user goes on or back without choosing one.
    let onLeave: () -> Void

    /// The radio that is marked in the list.
    @State private var marked: UUID?
    /// It has looked for a while without finding anything, or has tried for a while to connect.
    @State private var isSlow = false
    @State private var attempt = 0
    @Environment(\.palette) private var palette
    @Environment(\.openURL) private var openURL

    private var model: AppModel {
        screen.model
    }

    /// The app may look for radios.
    private var isAllowed: Bool {
        screen.hasBegun && model.bluetooth != .notAllowed
    }

    private var hasBluetooth: Bool {
        model.bluetooth == .on || model.bluetooth == .unknown
    }

    private var isConnecting: Bool {
        if case .connecting = model.trial {
            return true
        }
        return false
    }

    private var isSearching: Bool {
        isAllowed && hasBluetooth && model.trial == .idle && model.nearby.isEmpty
    }

    /// With one radio in reach there is nothing to choose.
    private var chosen: FoundRadio? {
        model.nearby.first { $0.id == marked } ?? (model.nearby.count == 1 ? model.nearby[0] : nil)
    }

    private var lamp: Color {
        switch model.trial {
        case .works: return Brand.lamp
        case .fails: return Brand.signal
        case .connecting: return Brand.sun
        case .idle: return model.nearby.isEmpty ? Color(hex: 0x31474C) : Brand.sun
        }
    }

    var body: some View {
        StepPage {
            // The list needs the room that the rings take while nothing is found.
            let height: CGFloat = isSearching || isConnecting ? 250 : 190
            palette.sky
                .frame(height: height)
                .overlay(alignment: .bottom) {
                    // The picture reaches up behind the clock, and the radio stands below it.
                    RadioScene(lamp: lamp, isSearching: isSearching || isConnecting)
                        .frame(height: height + sceneHeadroom)
                }
                .background(palette.sky.ignoresSafeArea(edges: .top))
        } content: {
            if isSetup {
                StepBars(active: 0)
            }
            texts
        } buttons: {
            buttons
        }
        .onAppear {
            if screen.hasBegun {
                model.lookForRadios()
            }
        }
        .onDisappear {
            // Also when the screen is left with a swipe: the app goes back to the radio that it has.
            model.stopLooking()
            model.endTrial()
        }
        .task(id: patience) {
            isSlow = false
            try? await Task.sleep(nanoseconds: patienceSeconds * 1_000_000_000)
            if !Task.isCancelled {
                isSlow = true
            }
        }
    }

    /// What the wait depends on: it starts anew when one of these changes.
    private struct Patience: Equatable {
        let attempt: Int
        let isConnecting: Bool
        let bluetooth: BluetoothState
        let isAllowed: Bool
    }

    private var patience: Patience {
        Patience(attempt: attempt, isConnecting: isConnecting, bluetooth: model.bluetooth, isAllowed: isAllowed)
    }

    // MARK: - What is said

    @ViewBuilder private var texts: some View {
        switch model.trial {
        case .connecting(let radio):
            TitleBlock(title: "Connecting to \(Texts.name(of: radio))")
            Text(isSlow ? "Still trying. If the iPhone asked for a PIN, enter it." : "This takes a few seconds.")
                .lettering(.body, palette.quiet)
            Note(icon: .key, text: pin)
        case .works(let radio):
            TitleBlock(title: "\(Texts.name(of: radio)) is connected")
            Text("It answered. The app uses this radio from now on.").lettering(.body, palette.quiet)
        case .fails(let radio, let problem):
            TitleBlock(title: "\(Texts.name(of: radio)) does not answer")
            Text(Texts.problem(problem)).lettering(.body, palette.quiet)
        case .idle:
            if !isAllowed {
                TitleBlock(
                    title: "Allow Bluetooth",
                    text: "The app finds your radio and talks to it over Bluetooth. It cannot work without this."
                )
                if model.bluetooth == .notAllowed {
                    Note(
                        icon: .warning,
                        text: "Bluetooth is switched off for LoRa-Voice. Allow it in the settings of the iPhone."
                    )
                }
            } else if model.nearby.isEmpty {
                if isSlow || !hasBluetooth {
                    TitleBlock(title: "No radio found yet", text: "Still looking. Most of the time it is one of these.")
                } else {
                    TitleBlock(
                        title: "Looking for your radio",
                        text: "Switch your Meshtastic radio on and keep it close to this phone."
                    )
                }
                checklist
            } else {
                TitleBlock(title: "Choose your radio", text: "The name is on its screen, or on the label on its back.")
                VStack(spacing: 10) {
                    // Read here and not inside the loop: see `SharingChoice`.
                    let inUse = model.radioInUse?.id
                    let chosenId = chosen?.id
                    ForEach(model.nearby) { radio in
                        // The radio that the app is connected to does not show itself to a search.
                        let isInUse = radio.id == inUse
                        ChoiceRow(
                            Texts.name(of: radio),
                            detail: isInUse ? "Connected" : Texts.signal(strength: radio.strength),
                            isSelected: radio.id == chosenId
                        ) {
                            if isInUse {
                                Badge(icon: .check, back: Brand.green, tint: .white, size: 28)
                            } else {
                                SignalBars(strength: radio.strength)
                            }
                        } onSelect: {
                            marked = radio.id
                        }
                    }
                }
                Note(icon: .key, text: pin)
            }
        }
    }

    private var pin: String {
        "The iPhone may ask for a PIN. It is on the screen of the radio. "
            + "Radios without a screen use 123456, unless somebody changed it."
    }

    private var checklist: some View {
        VStack(alignment: .leading, spacing: 14) {
            Check(
                number: 1, head: "Is the radio on?",
                text: "Its screen or a lamp shows it. Charge it if nothing happens."
            )
            Check(
                number: 2, head: "Is another app connected to it?",
                text: "A radio talks to one app at a time. Close the Meshtastic app, on other phones too."
            )
            switch model.bluetooth {
            case .off:
                Check(
                    number: 3, head: "Bluetooth is off",
                    text: "This phone finds radios over Bluetooth. "
                        + "Switch it on in the Control Centre or in the settings."
                )
            case .missing:
                Check(
                    number: 3, head: "This device has no Bluetooth",
                    text: "Radios are found over Bluetooth. The simulator of Xcode has none: use an iPhone."
                )
            case .on, .unknown, .notAllowed:
                Check(number: nil, head: "Bluetooth is on", text: "This phone can find radios.")
            }
        }
    }

    // MARK: - What can be done

    @ViewBuilder private var buttons: some View {
        switch model.trial {
        case .connecting:
            BrandButton("Cancel", kind: .plain) { model.endTrial() }
        case .works:
            BrandButton(isSetup ? "Continue" : "Done") {
                model.endTrial()
                onDone()
            }
        case .fails(let radio, _):
            BrandButton("Try again") { model.tryOut(radio) }
            TextLink("Choose another radio") {
                model.endTrial()
                lookAgain(keepingFound: true)
            }
        case .idle:
            if !isAllowed {
                if model.bluetooth == .notAllowed {
                    BrandButton("iPhone settings") { screen.openSettings() }
                } else {
                    BrandButton("Allow") { screen.begin() }
                }
            } else if model.nearby.isEmpty {
                BrandButton("Look again") { lookAgain(keepingFound: false) }
                TextLink("My radio is new") {
                    if let help = URL(string: "https://meshtastic.org/docs/getting-started/") {
                        openURL(help)
                    }
                }
            } else {
                BrandButton("Connect", isEnabled: chosen != nil) {
                    if let chosen {
                        model.tryOut(chosen)
                    }
                }
                TextLink("Look again") { lookAgain(keepingFound: false) }
            }
            // The setup can go on without a radio: the app then says what is missing, and the radio can be chosen
            // later.
            TextLink(isSetup ? "Not now" : "Back") {
                model.endTrial()
                onLeave()
            }
        }
    }

    private func lookAgain(keepingFound: Bool) {
        attempt += 1
        model.lookForRadios(keepingFound: keepingFound)
    }
}

/// A thing to check, with its number, or with a tick if it is fine.
private struct Check: View {
    let number: Int?
    let head: String
    let text: String
    @Environment(\.palette) private var palette

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            if let number {
                Text(String(number))
                    .lettering(.label.with(size: 18, weight: 850), palette.ink)
                    .frame(width: 40, height: 40)
                    .background(Circle().fill(palette.soft))
            } else {
                Badge(icon: .check, back: Brand.green, tint: .white)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(head).lettering(.label, palette.ink)
                Text(text).lettering(.body.with(size: 15), palette.quiet)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .accessibilityElement(children: .combine)
    }
}
