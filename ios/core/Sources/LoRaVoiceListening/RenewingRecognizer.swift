import LoRaVoiceNode

/// Starts a recogniser afresh from time to time, for one that remembers everything it has heard since the last
/// ``finish()`` and goes through all of it on every update, as Moonshine does.
///
/// It prefers to do so in silence. The new session then gets the end of that silence once more, since the voice
/// detector looks back by as much when somebody starts to speak. If nobody is silent for long enough it happens
/// right after an utterance, where what has been said since is recognised first and not repeated.
public final class RenewingRecognizer: SpeechRecognizer {
    static let preferredFinals = 50
    static let mostFinals = 100

    /// Text follows speech by about half a second, so a shorter silence might not be one.
    static let silenceSamples = Audio.sampleRate * 3 / 2

    /// As much as Moonshine's voice detector looks back by default.
    static let lookBackSamples = 8_192

    private let recognizer: SpeechRecognizer
    private var recent: [[Float]] = []
    private var recentSamples = 0
    private var finals = 0
    private var isBetweenUtterances = true
    /// Audio without text since the last utterance ended.
    private var silentSamples = 0

    public init(_ recognizer: SpeechRecognizer) {
        self.recognizer = recognizer
    }

    public func add(_ samples: [Float]) throws -> [HeardSpeech] {
        let heard = try recognizer.add(samples)
        finals += heard.filter(\.isFinal).count
        if let last = heard.last {
            isBetweenUtterances = last.isFinal
            silentSamples = 0
        } else if isBetweenUtterances {
            silentSamples += samples.count
        }
        recent.append(samples)
        recentSamples += samples.count
        while let oldest = recent.first, recentSamples - oldest.count >= Self.lookBackSamples {
            recentSamples -= oldest.count
            recent.removeFirst()
        }

        let isDue = finals >= Self.preferredFinals && silentSamples >= Self.silenceSamples
        let isOverdue = finals >= Self.mostFinals && heard.last?.isFinal == true
        guard isDue || isOverdue else {
            return heard
        }
        let silence = recent
        let rest = try finish()
        // Whatever is in the rest was in the recent audio too, and must not be heard twice.
        guard isDue, rest.isEmpty else {
            return heard + rest
        }
        return try heard + silence.flatMap { try add($0) }
    }

    public func finish() throws -> [HeardSpeech] {
        finals = 0
        silentSamples = 0
        isBetweenUtterances = true
        recent = []
        recentSamples = 0
        return try recognizer.finish()
    }
}
