import LoRaVoiceNode
import LoRaVoiceRadio

/// What the large button does, which follows from everything else on the screen.
public enum TalkMode: Equatable, Sendable {
    /// The radio is not connected, so what is said would go nowhere.
    case waiting

    /// This phone does not listen. The button leads to the keyboard.
    case noMicrophone

    case idle

    /// A message is being spoken. Holding the button cuts it off.
    case answer

    case held

    case handsFree

    public init(radio: RadioState, canListen: Bool, talk: TalkState, sound: SoundState) {
        if radio.localNode == nil {
            // Not even with the microphone locked on.
            self = .waiting
        } else if !canListen {
            self = .noMicrophone
        } else if talk.isHeld {
            // Speech is cut off as soon as the button is held, and the screen may be a moment ahead of the speaker.
            self = .held
        } else if talk.isHandsFree {
            self = .handsFree
        } else if sound.speaking != nil {
            self = .answer
        } else {
            self = .idle
        }
    }

    /// The microphone is on.
    public var isLive: Bool {
        self == .held || self == .handsFree
    }

    /// The button is held to talk, and not pressed.
    public var canHold: Bool {
        self == .idle || self == .answer || self == .held
    }

    /// The microphone can be locked on or off.
    public var canTalk: Bool {
        canHold || self == .handsFree
    }
}
