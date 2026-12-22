import Foundation
import LoRaVoiceTTS

/// The speech engine could not do what was asked. ``message`` is for developers, not for users.
public struct SpeechEngineError: Error, Equatable, CustomStringConvertible {
    public enum Reason: Equatable, Sendable {
        /// A parameter is out of range, for example a recording that is too short.
        case argument

        /// A model file is missing, damaged or of another version.
        case model

        /// Inference failed, for example for lack of memory.
        case engine

        /// The engine was closed meanwhile.
        case cancelled

        /// This phone cannot run the engine at all.
        case unsupportedDevice
    }

    public let reason: Reason
    public let message: String

    public init(_ reason: Reason, _ message: String) {
        self.reason = reason
        self.message = message
    }

    public var description: String {
        "\(reason): \(message)"
    }

    /// The failure that the library reported last on this thread.
    fileprivate static func last(_ status: lv_status) -> SpeechEngineError {
        let reason: Reason
        switch status {
        case LV_ERR_ARGUMENT: reason = .argument
        case LV_ERR_MODEL: reason = .model
        case LV_ERR_CANCELLED: reason = .cancelled
        default: reason = .engine
        }
        return SpeechEngineError(reason, String(cString: lv_tts_last_error()))
    }
}

/// Speaks text in a given voice with the ZONOS3-Mini engine. This is `native/include/loravoice_tts.h` for Swift,
/// as `lib/tts` of the Android app is for Kotlin.
///
/// An engine holds its models in memory, most of a gigabyte, until ``close()``. Every call blocks until it is
/// done, so none belongs on the main thread; ``Worker`` has a thread for them. Calls may come from any thread
/// and run one after another.
public final class SpeechEngine: @unchecked Sendable {
    /// Samples per second of generated audio.
    public static let sampleRate = Int(LV_SAMPLE_RATE)

    /// The most that the engine allows, and a bound on how long a hostile message can talk. 200 bytes of prose
    /// take about 15 seconds, but 200 digits that are read out one by one take more than a minute.
    public static let maxSeconds = 120

    /// The number of values in a voice.
    public static let voiceSize = Int(LV_SPEAKER_DIM)

    /// Samples per second of a recording for ``embedSpeaker(encoder:recording:)``.
    public static let recordingSampleRate = 16_000

    /// Whether this phone can run the engine. Any other call fails if it cannot. Looked at once: the answer
    /// cannot change while the app runs.
    public static let isSupported: Bool = unsupported == nil

    /// Why this phone cannot run the engine, or nil if it can.
    private static let unsupported: String? = {
        if lv_tts_abi_version() != LV_TTS_ABI_VERSION {
            return "the speech library is of another version"
        }
        if !Processor.hasWhatTheEngineNeeds {
            return "the processor has no dot product or half precision instructions"
        }
        return nil
    }()

    /// Guards the handle. Held for as long as the engine speaks.
    private let lock = NSLock()
    private var handle: OpaquePointer?
    /// Guards ``isClosing``, which is asked for while the other lock is held.
    private let closingLock = NSLock()
    private var isClosing = false

    private init(handle: OpaquePointer) {
        self.handle = handle
    }

    deinit {
        lv_tts_close(handle)
    }

    /// Loads the backbone and the decoder, which takes seconds.
    ///
    /// - Throws: ``SpeechEngineError`` if the phone is not supported or a file cannot be used.
    public static func open(backbone: URL, decoder: URL) throws -> SpeechEngine {
        try checkSupported()
        var handle: OpaquePointer?
        let status = backbone.withUnsafeFileSystemRepresentation { backbonePath in
            decoder.withUnsafeFileSystemRepresentation { decoderPath in
                lv_tts_open(backbonePath, decoderPath, 0, &handle)
            }
        }
        guard status == LV_OK, let handle else {
            throw SpeechEngineError.last(status)
        }
        return SpeechEngine(handle: handle)
    }

    /// Computes the voice of a recording at 16 kHz. At least one second is needed, and only the first 60 seconds
    /// are used. The encoder is loaded for the call alone, since a phone does this rarely.
    ///
    /// - Throws: ``SpeechEngineError`` if the recording or the encoder file cannot be used.
    public static func embedSpeaker(encoder: URL, recording: [Float]) throws -> [Float] {
        try checkSupported()
        var voice = [Float](repeating: 0, count: voiceSize)
        let status = encoder.withUnsafeFileSystemRepresentation { path in
            lv_tts_embed_speaker(path, recording, recording.count, Int32(recordingSampleRate), &voice)
        }
        guard status == LV_OK else {
            throw SpeechEngineError.last(status)
        }
        return voice
    }

    /// Sends what the engine says about its work to `handler`, from any thread, or nowhere with nil. It is
    /// discarded otherwise. The handler must not call the engine.
    public static func setLog(_ handler: (@Sendable (String) -> Void)?) {
        Log.shared.set(handler)
    }

    /// Generates speech and hands it to `sink` piece by piece, on the thread of the caller: mono samples from -1
    /// to 1 at ``sampleRate``. Returns when everything has been handed over. `sink` says whether to go on, and
    /// may block to slow the engine down to the speed of playback.
    ///
    /// The text has to be prepared if it comes from somebody else: see `SpeechText` in `ios/core`. With the same
    /// seed, text and voice the audio is the same.
    ///
    /// - Returns: false if `sink` stopped it.
    /// - Throws: ``SpeechEngineError`` if generation fails, or with ``SpeechEngineError/Reason/cancelled`` if the
    ///   engine is closed meanwhile.
    @discardableResult
    public func speak(
        _ text: String, voice: [Float], seed: UInt32 = 0, maxSeconds: Int = SpeechEngine.maxSeconds,
        sink: ([Float]) -> Bool
    ) throws -> Bool {
        guard voice.count == Self.voiceSize else {
            throw SpeechEngineError(.argument, "a voice has \(Self.voiceSize) values, not \(voice.count)")
        }
        guard !text.utf8.contains(0) else {
            throw SpeechEngineError(.argument, "the text contains a zero byte")
        }
        lock.lock()
        defer { lock.unlock() }
        guard let handle, !closing else {
            throw SpeechEngineError(.cancelled, "the engine is closed")
        }
        var parameters = lv_tts_default_params()
        parameters.seed = seed
        parameters.max_seconds = Int32(clamping: maxSeconds)
        return try withoutActuallyEscaping(sink) { sink in
            let call = Call(engine: self, sink: sink)
            let status = lv_tts_synthesize(
                handle, text, voice, &parameters,
                { samples, count, context in
                    guard let samples, let context else {
                        return 1
                    }
                    let call = Unmanaged<Call>.fromOpaque(context).takeUnretainedValue()
                    return call.take(UnsafeBufferPointer(start: samples, count: count)) ? 0 : 1
                },
                Unmanaged.passUnretained(call).toOpaque()
            )
            if status == LV_OK {
                return true
            }
            if status == LV_ERR_CANCELLED, call.isStoppedBySink {
                return false
            }
            throw SpeechEngineError.last(status)
        }
    }

    /// Stops speech in progress and frees the models. Blocks until the engine has let go of them. Calling it
    /// again does nothing.
    public func close() {
        closingLock.lock()
        isClosing = true
        closingLock.unlock()
        lock.lock()
        lv_tts_close(handle)
        handle = nil
        lock.unlock()
    }

    private var closing: Bool {
        closingLock.lock()
        defer { closingLock.unlock() }
        return isClosing
    }

    private static func checkSupported() throws {
        if let unsupported {
            throw SpeechEngineError(.unsupportedDevice, unsupported)
        }
    }

    /// One call of ``speak(_:voice:seed:maxSeconds:sink:)``, for the function that the library calls with audio.
    private final class Call {
        private let engine: SpeechEngine
        private let sink: ([Float]) -> Bool
        private(set) var isStoppedBySink = false

        init(engine: SpeechEngine, sink: @escaping ([Float]) -> Bool) {
            self.engine = engine
            self.sink = sink
        }

        /// Whether to go on.
        func take(_ samples: UnsafeBufferPointer<Float>) -> Bool {
            if engine.closing {
                return false
            }
            if !sink(Array(samples)) {
                isStoppedBySink = true
                return false
            }
            return !engine.closing
        }
    }
}

/// Where the diagnostics of the engine go.
private final class Log: @unchecked Sendable {
    static let shared = Log()

    private let lock = NSLock()
    private var handler: (@Sendable (String) -> Void)?

    func set(_ handler: (@Sendable (String) -> Void)?) {
        lock.lock()
        self.handler = handler
        lock.unlock()
        if handler == nil {
            lv_tts_set_log_callback(nil, nil)
        } else {
            lv_tts_set_log_callback({ line, _ in
                if let line {
                    Log.shared.write(String(cString: line))
                }
            }, nil)
        }
    }

    private func write(_ line: String) {
        lock.lock()
        let handler = self.handler
        lock.unlock()
        handler?(line)
    }
}
