import LoRaVoiceNode

/// The audio that all of the listening works with: one channel of samples from -1 to 1.
public enum Audio {
    /// Samples a second.
    public static let sampleRate = 16_000

    /// The length of the pieces that the recogniser gets: 32 ms, the step of Moonshine's voice detector.
    public static let chunkSamples = 512

    /// How many pieces may wait for the recogniser, which is about ten seconds.
    public static let queuedChunks = 320

    /// The loudest sample of a piece of audio, from 0 to 1.
    public static func level(of samples: [Float]) -> Float {
        min(samples.reduce(0) { max($0, abs($1)) }, 1)
    }
}

/// Turns speech into text, one piece of audio after the other. It is used from one thread at a time.
public protocol SpeechRecognizer: AnyObject {
    /// Takes the next piece of audio and returns what has been recognised since the last call.
    func add(_ samples: [Float]) throws -> [HeardSpeech]

    /// Ends the utterance: returns what was said so far as finished, and begins anew with what comes next.
    func finish() throws -> [HeardSpeech]
}

extension HeardSpeech {
    var isFinal: Bool {
        if case .final = self {
            return true
        }
        return false
    }
}
