import Foundation
import LoRaVoiceProtocol
import LoRaVoiceRadio

/// The words about the user's voice, about who may have it and about the files of the models. They are the words
/// of the Android app.
extension Texts {
    // MARK: Models

    /// The name of the model that speaks.
    public static let voiceModel = "Voices"

    /// How many of the files that the user chose are in their place now.
    public static func installed(files count: Int) -> String {
        count == 1 ? "1 file installed" : "\(count) files installed"
    }

    /// How many of the files that the user chose are of no use to the app.
    public static func notRecognised(files count: Int) -> String {
        count == 1
            ? "1 file is not one of the models this app uses" : "\(count) files are not models this app uses"
    }

    /// Why messages are shown and not spoken, or nil if they are spoken.
    public static func notSpoken(_ availability: VoiceAvailability) -> String? {
        switch availability {
        case .ready:
            return nil
        case .modelMissing:
            return "Messages are shown as text until the voice model is installed. Get it in the settings."
        case .unsupported:
            return "This phone cannot speak messages. Its processor lacks instructions that the voice needs. "
                + "Sending and reading work."
        }
    }

    // MARK: The voice

    /// What the user hears in their own voice.
    public static let sampleSentence = "This is my voice, sent over the radio in a hundred and twelve bytes."

    /// What recording a voice takes, on the first screen.
    public static func welcomeVoice(seconds: Int = VoiceRecording.minSeconds) -> String {
        "A recording of \(seconds) \(seconds == 1 ? "second" : "seconds") or more. Or skip it and sound neutral."
    }

    /// What is recorded and what becomes of it.
    public static func voiceIntro(
        from shortest: Int = VoiceRecording.minSeconds, to longest: Int = VoiceRecording.maxSeconds,
        bytes: Int = Models.profileBytes
    ) -> String {
        "Record yourself for \(shortest) to \(longest) \(longest == 1 ? "second" : "seconds"). "
            + "The app turns the recording into a voice profile of \(Texts.bytes(bytes)) and forgets the recording."
    }

    /// How long a recording is, as a clock shows it.
    public static func recordingTime(seconds: Int) -> String {
        "\(seconds / 60):\(seconds % 60 < 10 ? "0" : "")\(seconds % 60)"
    }

    /// How long a recording is, for somebody who cannot see the ring.
    public static func recorded(seconds: Int, needed: Int = VoiceRecording.minSeconds) -> String {
        "Seconds recorded: \(seconds). Needed: \(needed)"
    }

    /// What to do while a recording runs.
    public static func recordingAdvice(
        seconds: Int, needed: Int = VoiceRecording.minSeconds, longest: Int = VoiceRecording.maxSeconds
    ) -> String {
        let missing = needed - seconds
        if missing > 0 {
            return "Keep talking, \(missing) more \(missing == 1 ? "second" : "seconds")"
        }
        return "That is enough. More makes it better, up to \(longest) \(longest == 1 ? "second" : "seconds")."
    }

    /// What the picture of a voice shows.
    public static func voiceValues(_ count: Int) -> String {
        count == 1
            ? "1 number, drawn as a stroke. It is sent once to a radio that asks for it, if you allow that."
            : "\(count) numbers, one stroke each. It is sent once to a radio that asks for it, if you allow that."
    }

    /// Why an attempt gave no voice.
    public static func voiceProblem(_ problem: VoiceProblem) -> String {
        switch problem {
        case .microphone: return "The microphone does not work or is not allowed."
        case .short: return "That was too short."
        case .failed: return "No voice profile could be made. Try again in a quiet place."
        case .storage: return "The voice profile could not be stored or deleted."
        }
    }

    /// Why the user did not hear their voice.
    public static func sampleProblem(_ problem: SampleProblem) -> String {
        switch problem {
        case .blocked: return "Another app or a call is using the sound."
        case .failed: return "The voice could not be spoken. Close other apps and try again."
        }
    }

    /// What the button that speaks in the user's voice says.
    public static func sample(_ sample: VoiceSample) -> String {
        switch sample {
        case .idle: return "Hear it"
        case .preparing: return "Loading the voice model"
        case .speaking: return "Speaking in your voice"
        }
    }

    /// Why no voice can be made here, or nil if one can.
    public static func noVoice(_ availability: VoiceAvailability) -> String? {
        switch availability {
        case .ready: return nil
        case .modelMissing: return "This needs the voice model. Install it first."
        case .unsupported: return "This phone cannot make voice profiles."
        }
    }

    // MARK: Who may have it

    public static func sharing(_ mode: SharingMode) -> String {
        switch mode {
        case .nobody: return "Nobody"
        case .everyone: return "Everyone who hears me"
        case .chosen: return "Only radios I choose"
        }
    }

    /// A radio that the user can choose: its name, if it has one, and its number, which is what tells two radios
    /// of one name apart.
    public static func choice(of node: RadioNode?, id: NodeId) -> String {
        guard let name = ownName(of: node) else {
            return id.description
        }
        return "\(name) (\(id))"
    }
}
