import Foundation
import LoRaVoiceNode

/// Whether the app may use the microphone.
public enum MicrophoneAccess: Equatable, Sendable {
    /// The user has not been asked yet.
    case notAsked
    case allowed
    /// The user said no. The phone does not ask again: it is changed in the settings of the phone.
    case refused
}

/// What the ear reports.
public enum EarEvent: Equatable, Sendable {
    /// The user answered ``Ear/askForAccess()``.
    case access(MicrophoneAccess)

    /// The microphone went on or off.
    case microphone(isOn: Bool)

    case heard(HeardSpeech)

    /// Listening ended, which it does not do by itself: the model does not load, or the microphone does not
    /// work. Another app may have taken it for a moment.
    case failed
}

/// The microphone and the speech recognition of the phone, as ``AppModel`` uses them. Everything happens on the
/// main thread.
public protocol Ear: AnyObject {
    /// Takes what the ear reports. Set once, before anything else is asked of the ear.
    var report: ((EarEvent) -> Void)? { get set }

    var access: MicrophoneAccess { get }

    /// Asks the user whether the app may use the microphone, and reports the answer.
    func askForAccess()

    /// Begins to listen and keeps at it: loads the model, which takes a moment, and keeps it loaded so that the
    /// microphone can go on without a wait. The microphone is in use only while it is wanted. When it is no longer
    /// wanted, what was said so far is completed: every guess is followed by a finished utterance.
    ///
    /// - Parameter directory: where the files of the model are.
    func listen(with model: HearingModel, in directory: URL, microphoneWanted: Bool)

    /// The microphone is wanted from now on, or no longer.
    func wantMicrophone(_ isWanted: Bool)

    /// Stops listening, and lets go of the microphone and of the model. Nothing is reported of it any more.
    func stop()
}

/// The model files of the phone, as ``AppModel`` uses them. Everything happens on the main thread.
public protocol ModelShelf: AnyObject {
    /// Takes how a download goes. Set once, before anything else is asked of the shelf.
    var report: ((DownloadState) -> Void)? { get set }

    func isInstalled(_ model: HearingModel) -> Bool

    /// Where the files of a model are, or would be.
    func directory(of model: HearingModel) -> URL

    /// Downloads what is missing of these models, and reports how it goes.
    func download(_ models: [HearingModel])

    /// Stops downloading, and reports ``DownloadState/idle``. What has arrived is kept for the next time.
    func cancelDownload()

    /// Deletes a model and everything half downloaded of it.
    func delete(_ model: HearingModel)
}

/// A speech recognition model and whether it is on this phone.
public struct ModelStatus: Equatable, Sendable, Identifiable {
    public let model: HearingModel
    public let isInstalled: Bool

    public init(model: HearingModel, isInstalled: Bool) {
        self.model = model
        self.isInstalled = isInstalled
    }

    public var id: String {
        model.name
    }
}
