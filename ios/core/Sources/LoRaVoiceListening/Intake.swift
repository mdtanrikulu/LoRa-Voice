import LoRaVoiceNode

/// What the recogniser is handed: audio, or the news that audio is missing.
public enum Recorded: Equatable, Sendable {
    case audio([Float])

    /// What follows does not continue what came before: the microphone went off, or audio was left out. The
    /// utterance ends here.
    case gap
}

/// Cuts audio into pieces of one length as it arrives, whatever the lengths in which the microphone delivers it.
public struct Chunker {
    private let size: Int
    private var rest: [Float] = []

    public init(size: Int = Audio.chunkSamples) {
        self.size = size
    }

    /// Returns the pieces that are full now. What is left over waits for more.
    public mutating func add(_ samples: [Float]) -> [[Float]] {
        rest += samples
        var chunks: [[Float]] = []
        var start = 0
        while rest.count - start >= size {
            chunks.append(Array(rest[start..<start + size]))
            start += size
        }
        rest.removeFirst(start)
        return chunks
    }

    /// Forgets what is left over, when the microphone goes off.
    public mutating func clear() {
        rest = []
    }
}

/// Decides what the recogniser gets of what the microphone records.
///
/// Whether a piece of audio may be used is decided at the moment it is recorded. Recognition runs behind, so a
/// check there would come too late and let the phone hear its own loudspeaker (section 4.4 of the specification).
/// And a phone that is too slow loses the newest audio, but does not join what is left on both sides of the hole
/// into one utterance.
public struct Intake {
    /// Audio was handed on since the last gap.
    private var inUtterance = false
    /// Audio was lost since audio was handed on.
    private var isMissing = false

    public init() {}

    /// Takes one piece of audio and returns what to hand on, in this order: nothing, a gap, audio, or both.
    ///
    /// - Parameters:
    ///   - isUsable: the microphone heard the user while this was recorded, from its beginning to its end, and
    ///     not the phone's own loudspeaker.
    ///   - hasRoom: the recogniser is not too far behind to be given more.
    public mutating func take(_ samples: [Float], isUsable: Bool, hasRoom: Bool) -> [Recorded] {
        var recorded: [Recorded] = []
        if !isUsable {
            isMissing = true
        }
        if isMissing, inUtterance {
            recorded.append(.gap)
            inUtterance = false
        }
        guard isUsable else {
            return recorded
        }
        // Waiting for room would lose audio too, but inside the recorder where nobody notices the hole.
        isMissing = !hasRoom
        if hasRoom {
            recorded.append(.audio(samples))
            inUtterance = true
        }
        return recorded
    }

    /// The microphone went off. Returns what to hand on, so that somebody who lets go of the talk button keeps
    /// their last words without waiting for a pause that the recogniser would notice.
    public mutating func end() -> Recorded {
        self = Intake()
        return .gap
    }
}

/// Hands what was recorded to a recogniser and returns what was said, in which every guess is followed by a
/// finished utterance sooner or later.
public struct Utterances {
    private let recognizer: SpeechRecognizer
    /// The last guess that no finished utterance has replaced yet.
    private var guess: String?

    public init(_ recognizer: SpeechRecognizer) {
        self.recognizer = recognizer
    }

    public mutating func take(_ recorded: Recorded) throws -> [HeardSpeech] {
        var heard: [HeardSpeech]
        switch recorded {
        case .audio(let samples): heard = try recognizer.add(samples)
        case .gap: heard = try recognizer.finish()
        }
        for speech in heard {
            if case .partial(let text) = speech {
                guess = text
            } else {
                guess = nil
            }
        }
        if recorded == .gap, let guess {
            // A recogniser that ends an utterance without a word would leave the guess standing for ever.
            heard.append(.final(guess))
            self.guess = nil
        }
        return heard
    }
}
