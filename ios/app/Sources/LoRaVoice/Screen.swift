import Combine
import Foundation
import LoRaVoiceModel
import UIKit

/// What the screens watch: the model of the app, with Bluetooth, the clock and the settings of this phone.
final class Screen: ObservableObject {
    let model: AppModel
    private let link = BluetoothLink()

    /// Whether the app has begun to use Bluetooth, which is when iOS asks the user about it.
    @Published private(set) var hasBegun: Bool

    init() {
        model = AppModel(
            link: link,
            settings: StoredSettings(),
            waker: MainQueueWaker(),
            neutralVoice: Models.neutralVoice
        )
        // Whoever has a radio or has allowed Bluetooth is asked nothing by using it.
        hasBegun = model.chosen != nil || BluetoothLink.isAllowed
        model.onChange = { [weak self] in self?.objectWillChange.send() }
        if hasBegun {
            link.activate()
        }
    }

    /// The user wants to find a radio.
    func begin() {
        hasBegun = true
        link.activate()
        model.lookForRadios()
    }

    /// How loud the microphone hears, from 0 to 1. This version does not listen.
    var level: Double {
        0
    }

    /// Opens the settings of the phone for this app, where Bluetooth is allowed.
    func openSettings() {
        if let settings = URL(string: UIApplication.openSettingsURLString) {
            UIApplication.shared.open(settings)
        }
    }
}
