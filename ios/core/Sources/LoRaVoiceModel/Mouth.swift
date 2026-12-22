import Foundation
import LoRaVoiceNode
import LoRaVoiceProtocol

/// What the mouth reports.
public enum MouthEvent: Equatable, Sendable {
    /// The first sound of this is there.
    case sound(utterance: Int)

    /// What became of ``Mouth/speak(utterance:text:voice:backbone:decoder:)``.
    case spoken(utterance: Int, SpeechResult)

    /// What became of ``Mouth/makeVoice(of:encoder:)``: the voice, or nil if none could be made.
    case voice([Float]?)
}

/// The speech engine and the loudspeaker of the phone, as ``AppModel`` uses them. Everything happens on the main
/// thread.
public protocol Mouth: AnyObject {
    /// Takes what the mouth reports. Set once, before anything else is asked of the mouth.
    var report: ((MouthEvent) -> Void)? { get set }

    /// Whether this phone can run the speech engine at all.
    var isSupported: Bool { get }

    /// Speaks prepared text in a voice after what it was asked to speak before, and reports what became of it.
    /// The first time it loads the model, which takes seconds, and keeps it loaded.
    ///
    /// - Parameters:
    ///   - utterance: a number that the report repeats.
    ///   - voice: the values of a voice packet.
    func speak(utterance: Int, text: String, voice: [Float], backbone: URL, decoder: URL)

    /// Stops speaking this at once, or does not begin to. It is not reported any more.
    func stop(utterance: Int)

    /// Makes a voice of a recording at 16 kHz and reports it. The recording is the caller's no longer.
    func makeVoice(of recording: [Float], encoder: URL)

    /// Lets go of the model and of everything that waits to be spoken, of which nothing is reported any more.
    func close()
}

/// What the recorder reports.
public enum RecorderEvent: Equatable, Sendable {
    /// So many whole seconds are recorded, and this was the loudest sample of the last moment, from 0 to 1. Ten
    /// times a second.
    case progress(seconds: Int, level: Float)

    /// The recording at 16 kHz, after ``Recorder/finish()`` or when it is as long as it may be.
    case recorded([Float])

    /// The microphone does not work.
    case failed
}

/// Records a sample of the user's voice, in memory only. Everything happens on the main thread.
public protocol Recorder: AnyObject {
    /// Takes what the recorder reports. Set once, before anything else is asked of it.
    var report: ((RecorderEvent) -> Void)? { get set }

    /// Begins to record and reports how it goes.
    func record()

    /// Ends the recording and reports it.
    func finish()

    /// Ends the recording and throws it away. Nothing is reported of it any more.
    func cancel()
}

/// What a ``Recorder`` has of a recording so far: what the microphone hands over, cut into the pieces that are
/// reported, of which those are kept that the user spoke into.
public struct VoiceTake: Sendable {
    /// Samples in a piece: what is recorded between two reports.
    public static let pieceSamples = VoiceRecording.sampleRate / VoiceRecording.reportsPerSecond
    /// Samples in the longest recording.
    public static let maxSamples = VoiceRecording.maxSeconds * VoiceRecording.sampleRate

    /// The recording, at ``VoiceRecording/sampleRate``.
    public private(set) var samples: [Float] = []
    /// What does not fill a piece yet.
    private var rest: [Float] = []

    public init() {
        samples.reserveCapacity(VoiceTake.maxSamples)
    }

    /// The recording is as long as it may be, and nothing more is kept.
    public var isFull: Bool {
        samples.count >= VoiceTake.maxSamples
    }

    /// Takes what the microphone recorded, of any length, and returns what to report of it: the progress after
    /// every piece that is kept.
    ///
    /// - Parameter isOpen: whether the microphone hears the user now, and not the phone's own loudspeaker. Asked
    ///   once for every piece, and a piece for which the answer is no is thrown away.
    public mutating func add(_ recorded: [Float], isOpen: () -> Bool) -> [RecorderEvent] {
        guard !isFull else {
            return []
        }
        rest.append(contentsOf: recorded)
        var events: [RecorderEvent] = []
        var start = 0
        while rest.count - start >= VoiceTake.pieceSamples, !isFull {
            let piece = rest[start..<start + VoiceTake.pieceSamples]
            start += VoiceTake.pieceSamples
            guard isOpen() else {
                continue
            }
            samples.append(contentsOf: piece)
            // What is no number is passed over, and what is beyond what a microphone delivers is as loud as it
            // gets, so that the level is always one from 0 to 1.
            let loudest = piece.reduce(Float(0)) { $1.magnitude > $0 ? $1.magnitude : $0 }
            let level = min(loudest, 1)
            events.append(.progress(seconds: samples.count / VoiceRecording.sampleRate, level: level))
        }
        rest.removeFirst(start)
        if isFull {
            rest = []
        }
        return events
    }
}

/// Keeps the user's own voice from one start of the app to the next, as the 112-byte packet that other nodes may
/// ask for. The recording it was made from is never stored.
public protocol VoiceStore: AnyObject {
    /// The voice, or nil if there is none or it cannot be read.
    func load() -> VoiceProfile?

    func save(_ profile: VoiceProfile) throws

    func delete() throws
}

/// The voice in a file.
public final class FileVoiceStore: VoiceStore {
    private let file: URL

    public init(file: URL) {
        self.file = file
    }

    public func load() -> VoiceProfile? {
        guard let data = try? Data(contentsOf: file) else {
            return nil
        }
        return VoiceProfile.parse([UInt8](data))
    }

    public func save(_ profile: VoiceProfile) throws {
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        // Written beside its place and moved there, so that half a voice is never found.
        try Data(profile.bytes).write(to: file, options: .atomic)
    }

    public func delete() throws {
        guard FileManager.default.fileExists(atPath: file.path) else {
            return
        }
        try FileManager.default.removeItem(at: file)
    }
}

/// Whom the user gives their voice to.
public enum SharingMode: String, Equatable, Sendable, CaseIterable {
    case nobody
    case everyone
    /// The nodes that the user chose.
    case chosen
}

/// Whether the app can make a voice of a recording.
public enum VoiceAvailability: Equatable, Sendable {
    case ready
    /// The model of the voices is not on this phone.
    case modelMissing
    /// This phone cannot run the speech engine.
    case unsupported
}

/// Why an attempt gave no voice.
public enum VoiceProblem: Equatable, Sendable {
    /// The microphone does not work.
    case microphone
    /// The recording is shorter than ``VoiceRecording/minSeconds``.
    case short
    /// No voice could be made of the recording.
    case failed
    /// The voice could not be stored, or deleted.
    case storage
}

/// Recording the user's voice.
public enum VoiceRecording: Equatable, Sendable {
    /// Less than this gives a poor likeness.
    public static let minSeconds = 10
    /// The speaker encoder uses no more than this.
    public static let maxSeconds = 60
    /// How often a second the progress is reported.
    public static let reportsPerSecond = 10
    /// Samples per second of a recording.
    public static let sampleRate = 16_000
    /// As many reports as the shortest recording has.
    public static let ringSize = minSeconds * reportsPerSecond

    /// - Parameter problem: why the last attempt gave no voice.
    case idle(problem: VoiceProblem?)

    /// - Parameters:
    ///   - seconds: how long the recording is.
    ///   - level: the loudest sample of the last moment, from 0 to 1.
    ///   - levels: how loud it was, one value for each report of the recorder. Only the newest ``ringSize`` are
    ///     kept, each at its place in a ring, so that a picture of them can go round like a clock.
    case recording(seconds: Int, level: Float, levels: [Float])

    /// The recording is being turned into a voice.
    case computing

    public var isIdle: Bool {
        if case .idle = self {
            return true
        }
        return false
    }
}

/// Why the user did not hear a sentence in their voice.
public enum SampleProblem: Equatable, Sendable {
    /// The phone may not make sound now.
    case blocked
    case failed
}

/// Whether the user is hearing a sentence in their voice.
public enum VoiceSample: Equatable, Sendable {
    /// - Parameter problem: why the last attempt gave no sound.
    case idle(problem: SampleProblem?)

    /// The model is being loaded, or the first sound is being made.
    case preparing

    case speaking
}
