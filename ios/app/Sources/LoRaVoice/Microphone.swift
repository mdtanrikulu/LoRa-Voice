import AVFoundation
import LoRaVoiceListening
import LoRaVoiceModel

/// The microphone cannot be used now.
struct MicrophoneError: Error {}

/// A piece of audio that is handed over once.
private final class Once {
    private var buffer: AVAudioPCMBuffer?

    init(_ buffer: AVAudioPCMBuffer) {
        self.buffer = buffer
    }

    func take() -> AVAudioPCMBuffer? {
        defer { buffer = nil }
        return buffer
    }
}

/// Records from the microphone of the phone as the speech recognition wants it: one channel of 16 000 samples a
/// second.
///
/// It is started and stopped from one queue. What is recorded is handed over on a thread of the sound system.
final class Microphone {
    private var engine: AVAudioEngine?
    private var observers: [NSObjectProtocol] = []

    /// Whether the app may use the microphone.
    static var access: MicrophoneAccess {
        switch AVAudioSession.sharedInstance().recordPermission {
        case .granted: return .allowed
        case .denied: return .refused
        case .undetermined: return .notAsked
        @unknown default: return .notAsked
        }
    }

    /// Asks the user, and answers on the main thread.
    static func askForAccess(_ answer: @escaping (MicrophoneAccess) -> Void) {
        AVAudioSession.sharedInstance().requestRecordPermission { isAllowed in
            DispatchQueue.main.async {
                answer(isAllowed ? .allowed : .refused)
            }
        }
    }

    /// Begins to record.
    ///
    /// - Parameters:
    ///   - onAudio: gets what is recorded, a piece at a time and of any length, on a thread of the sound system.
    ///   - onLost: called on any thread when the phone takes the microphone away: a call comes in, or another
    ///     microphone is plugged in. It may be called more than once.
    func start(onAudio: @escaping ([Float]) -> Void, onLost: @escaping () -> Void) throws {
        stop()
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.record, mode: .default)
        try session.setActive(true)

        let engine = AVAudioEngine()
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        // Without a microphone the format is empty, and recording in it would end the app.
        guard
            format.sampleRate > 0, format.channelCount > 0,
            let wanted = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: Double(Audio.sampleRate), channels: 1,
                interleaved: false
            ),
            let converter = AVAudioConverter(from: format, to: wanted)
        else {
            try? session.setActive(false, options: .notifyOthersOnDeactivation)
            throw MicrophoneError()
        }
        input.installTap(onBus: 0, bufferSize: 1_024, format: format) { buffer, _ in
            if let samples = Microphone.convert(buffer, with: converter, to: wanted) {
                onAudio(samples)
            }
        }
        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            try? session.setActive(false, options: .notifyOthersOnDeactivation)
            throw error
        }
        self.engine = engine

        let center = NotificationCenter.default
        observers = [
            center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: nil) { note in
                let kind = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
                if kind == AVAudioSession.InterruptionType.began.rawValue {
                    onLost()
                }
            },
            // The phone stops the recording when the microphone changes, and says so with this.
            center.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) { _ in
                if !engine.isRunning {
                    onLost()
                }
            },
        ]
    }

    /// Stops recording. Nothing is handed over after it.
    func stop() {
        for observer in observers {
            NotificationCenter.default.removeObserver(observer)
        }
        observers = []
        guard let engine else {
            return
        }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        self.engine = nil
        // Music that the recording interrupted may go on.
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    /// What the microphone recorded, in the format of the speech recognition. The converter remembers the end of
    /// one piece for the beginning of the next.
    private static func convert(
        _ buffer: AVAudioPCMBuffer, with converter: AVAudioConverter, to format: AVAudioFormat
    ) -> [Float]? {
        let ratio: Double = format.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 32
        guard
            buffer.frameLength > 0, let converted = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity)
        else {
            return nil
        }
        // The converter asks until it is told that there is no more for now.
        let piece = Once(buffer)
        var failure: NSError?
        let status = converter.convert(to: converted, error: &failure) { _, inputStatus in
            let next = piece.take()
            inputStatus.pointee = next == nil ? .noDataNow : .haveData
            return next
        }
        guard status != .error, failure == nil, let channels = converted.floatChannelData else {
            return nil
        }
        return Array(UnsafeBufferPointer(start: channels[0], count: Int(converted.frameLength)))
    }
}
