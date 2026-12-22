import LoRaVoiceProtocol

/// What the user shares of their voice.
public struct SharedVoice: Equatable, Sendable {
    public var profile: VoiceProfile?
    public var sharing: Sharing

    public init(profile: VoiceProfile? = nil, sharing: Sharing = .nobody) {
        self.profile = profile
        self.sharing = sharing
    }
}

/// A message of this session. Messages are kept in memory only.
public struct ChatMessage: Equatable, Identifiable, Sendable {
    public enum SpokenVoice: Equatable, Sendable {
        /// The voice that the sender shared. That anybody can send any voice, the specification says in section 7.
        case theirs
        case neutral
    }

    public enum DeliveryState: Equatable, Sendable {
        case sending

        /// The node that it was for confirmed it. Only a message for one node gets this far.
        case received

        /// Another node confirmed or repeated it.
        case heard

        /// No other node reported hearing it.
        case notConfirmed

        /// The radio lacks the key of the node that it was for, or that node the key of this radio.
        case noKey

        /// The radio did not take it.
        case notSent
    }

    public let id: Int
    /// The sender, or nil for a message of the user.
    public let from: NodeId?
    public let text: String
    public var delivery: DeliveryState?
    /// Somebody sent it to this node alone.
    public let isDirect: Bool
    /// The node that the user sent it to alone, or nil for a message to everyone and for one of somebody else.
    public let to: NodeId?
    /// It should have been spoken, but was not and will not be.
    public var isUnspoken: Bool
    /// The voice it was spoken with, or is being spoken with. Nil as long as it has not been spoken.
    public var voice: SpokenVoice?

    public init(
        id: Int,
        from: NodeId?,
        text: String,
        delivery: DeliveryState?,
        isDirect: Bool = false,
        to: NodeId? = nil,
        isUnspoken: Bool = false,
        voice: SpokenVoice? = nil
    ) {
        self.id = id
        self.from = from
        self.text = text
        self.delivery = delivery
        self.isDirect = isDirect
        self.to = to
        self.isUnspoken = isUnspoken
        self.voice = voice
    }
}

/// What the node is doing with sound right now.
public struct SoundState: Equatable, Sendable {
    /// The microphone is in use.
    public var isListening: Bool
    /// What the user is saying, as far as it is recognised.
    public var heard: String?
    /// The sender whose message is being spoken.
    public var speakingFor: NodeId?
    /// The id of that message.
    public var speaking: Int?
    /// Messages wait because another app, or a call, needs the loudspeaker.
    public var isBlocked: Bool
    public var problem: SoundProblem?

    public init(
        isListening: Bool = false,
        heard: String? = nil,
        speakingFor: NodeId? = nil,
        speaking: Int? = nil,
        isBlocked: Bool = false,
        problem: SoundProblem? = nil
    ) {
        self.isListening = isListening
        self.heard = heard
        self.speakingFor = speakingFor
        self.speaking = speaking
        self.isBlocked = isBlocked
        self.problem = problem
    }
}

public enum SoundProblem: Equatable, Sendable {
    case hearingModelMissing
    case listeningFailed
    case speakingFailed
}

/// How the user talks. The microphone is in use while one of the two is true, and off otherwise.
public struct TalkState: Equatable, Sendable {
    /// The talk button is held down.
    public var isHeld: Bool
    /// The microphone stays on without the button.
    public var isHandsFree: Bool

    public init(isHeld: Bool = false, isHandsFree: Bool = false) {
        self.isHeld = isHeld
        self.isHandsFree = isHandsFree
    }

    public var wantsMicrophone: Bool {
        isHeld || isHandsFree
    }
}

/// The voice of another node, for as long as this node keeps it.
public struct KnownVoice: Equatable, Sendable {
    public let profile: VoiceProfile
    /// The id of the newest message when the voice arrived, which tells where in the conversation that was.
    public let since: Int

    public init(profile: VoiceProfile, since: Int) {
        self.profile = profile
        self.since = since
    }
}

/// Speech that was recognised.
public enum HeardSpeech: Equatable, Sendable {
    /// A guess while the person is still speaking. The next one replaces it.
    case partial(String)

    /// A finished utterance.
    case final(String)
}
