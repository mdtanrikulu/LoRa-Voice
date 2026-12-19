import Combine
import Foundation
import LoRaVoiceModel

/// What the screens watch: the model of the app, with Bluetooth, the clock and the settings of this phone.
final class Screen: ObservableObject {
    let model: AppModel
    private let link = BluetoothLink()

    /// Whether the user has begun to set the app up, which is when iOS asks about Bluetooth.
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

    /// The user wants to choose a radio.
    func begin() {
        hasBegun = true
        link.activate()
        model.lookForRadios()
    }

    /// The time by the clock on the wall, in milliseconds, as radios count it.
    var now: Int64 {
        Int64(Date().timeIntervalSince1970 * 1_000)
    }
}
