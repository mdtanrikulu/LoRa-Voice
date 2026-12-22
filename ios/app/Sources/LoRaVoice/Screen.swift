import Combine
import Foundation
import LoRaVoiceModel
import LoRaVoiceProtocol
import UIKit

/// How loud the microphone hears, from 0 to 1. It changes many times a second, so what shows it watches this
/// and not the whole of the app.
final class Meter: ObservableObject {
    @Published var level: Double = 0
}

/// What the screens watch: the model of the app, with Bluetooth, the clock, the settings, the microphone, the
/// loudspeaker, the speech engine and the models of this phone.
final class Screen: ObservableObject {
    let model: AppModel
    let meter = Meter()
    private let link = BluetoothLink()
    /// Closed for the microphone while the phone itself speaks.
    private let gate = HalfDuplexGate { Int64(DispatchTime.now().uptimeNanoseconds / 1_000_000) }
    private let ear: PhoneEar
    private let mouth: PhoneMouth
    private let recorder: PhoneRecorder
    private let models = PhoneModels()

    /// Whether the app has begun to use Bluetooth, which is when iOS asks the user about it.
    @Published private(set) var hasBegun: Bool

    init() {
        ear = PhoneEar(gate: gate)
        mouth = PhoneMouth(gate: gate)
        recorder = PhoneRecorder(gate: gate)
        model = AppModel(
            link: link,
            settings: StoredSettings(),
            waker: MainQueueWaker(),
            ear: ear,
            mouth: mouth,
            recorder: recorder,
            shelf: models,
            voices: FileVoiceStore(file: Screen.voiceFile),
            voiceModel: Screen.voiceModel,
            hearing: Screen.hearing,
            phoneLanguages: Locale.preferredLanguages
        )
        ear.onLevel = { [meter] level in meter.level = Double(level) }
        // Whoever has a radio or has allowed Bluetooth is asked nothing by using it.
        hasBegun = model.chosen != nil || BluetoothLink.isAllowed
        model.onChange = { [weak self] in self?.changed() }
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

    /// Asks for the microphone. The phone asks once: after a no, it is allowed in the settings of the phone.
    func allowMicrophone() {
        if model.microphone == .refused {
            openSettings()
        } else {
            model.allowMicrophone()
        }
    }

    private func changed() {
        objectWillChange.send()
        // A download takes minutes, and a recording up to one. A phone that locks its screen meanwhile would
        // break them off.
        let isBusy = model.download.isActive || model.taking.isActive || !model.recording.isIdle
        if UIApplication.shared.isIdleTimerDisabled != isBusy {
            UIApplication.shared.isIdleTimerDisabled = isBusy
        }
    }

    /// The speech recognition models that this version of the app works with.
    private static let hearing: [HearingModel] = {
        guard
            let file = Bundle.main.url(forResource: "hearing-models", withExtension: "json"),
            let json = try? Data(contentsOf: file), let models = try? HearingModel.list(from: json)
        else {
            preconditionFailure("the list of speech recognition models of the app is not in order")
        }
        return models
    }()

    /// The model that speaks, as the registry of the project describes it: a copy of `core/models.json`.
    private static let voiceModel: VoiceModel = {
        guard
            let file = Bundle.main.url(forResource: "models", withExtension: "json"),
            let json = try? Data(contentsOf: file), let model = try? VoiceModel.read(from: json)
        else {
            preconditionFailure("the registry of the voice model of the app is not in order")
        }
        return model
    }()

    /// Where the user's own voice is kept: with the files of the app that the user does not see, and out of
    /// backups, as on Android. Whoever has it can speak in the voice of the user.
    private static let voiceFile: URL = {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        var directory = support.appendingPathComponent("voice", isDirectory: true)
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? directory.setResourceValues(values)
        return directory.appendingPathComponent("own.profile")
    }()

    /// Opens the settings of the phone for this app, where Bluetooth and the microphone are allowed.
    func openSettings() {
        if let settings = URL(string: UIApplication.openSettingsURLString) {
            UIApplication.shared.open(settings)
        }
    }
}
