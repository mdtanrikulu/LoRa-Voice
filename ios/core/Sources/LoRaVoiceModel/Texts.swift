import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceRadio

/// What the app says to the user where it takes more than a fixed line, in the words of the Android app.
public enum Texts {
    // MARK: Names

    /// The name a node gave itself, cleaned, or nil if it has none. Names come from the radio and are untrusted:
    /// anyone can choose any name.
    public static func ownName(of node: RadioNode?) -> String? {
        let name = node?.name.map(DisplayText.clean) ?? ""
        return name.isEmpty ? nil : name
    }

    /// How a sender is called: by its name, or by its number if it has none.
    public static func name(of node: RadioNode?, id: NodeId) -> String {
        ownName(of: node) ?? String(describing: id)
    }

    /// The sign that stands for a sender whose voice is not known: the first letter or digit of its name.
    public static func letter(of node: RadioNode?) -> String {
        ownName(of: node)?.first { $0.isLetter || $0.isNumber }.map { String($0).uppercased() } ?? "?"
    }

    public static func name(of radio: SavedRadio?) -> String {
        guard let radio else {
            return "No radio chosen"
        }
        return radioName(radio.name)
    }

    public static func name(of radio: FoundRadio) -> String {
        radioName(radio.name)
    }

    private static func radioName(_ name: String?) -> String {
        let name = name.map(DisplayText.clean) ?? ""
        return name.isEmpty ? "Radio without a name" : name
    }

    /// The channel as it is called in a sentence: by its name, or by its number if it has none.
    ///
    /// - Parameters:
    ///   - channel: what the radio told of the channel, or nil if it has not.
    ///   - index: the number of the channel.
    public static func channel(_ channel: RadioChannel?, index: Int) -> String {
        let name = channel?.name.map(DisplayText.clean) ?? ""
        if !name.isEmpty {
            return name
        }
        return channel?.isPrimary ?? (index == 0) ? "Primary channel" : "Channel \(index)"
    }

    // MARK: The radio

    /// A few words on the connection, under the name of the radio.
    public static func pill(radio: RadioState, bluetooth: BluetoothState, hasRadio: Bool, channel: String) -> String {
        guard hasRadio else {
            return "Press to choose one"
        }
        switch bluetooth {
        case .off: return "Bluetooth is off"
        case .notAllowed: return "Bluetooth is not allowed"
        case .missing: return "No Bluetooth on this device"
        case .unknown, .on: break
        }
        switch radio {
        case .connected: return "Connected, \(channel)"
        case .failed(.firmwareTooOld): return "Radio needs an update"
        case .failed(.unreachable): return "Radio does not answer"
        case .reconnecting: return "Radio lost, trying again"
        case .disconnected, .connecting: return "Connecting"
        }
    }

    /// Why a radio that was tried out cannot be used.
    public static func problem(_ problem: RadioProblem) -> String {
        switch problem {
        case .firmwareTooOld:
            return "The firmware of the radio is too old. Update it with the Meshtastic app or web flasher."
        case .unreachable:
            return "Check that it is on and near, and that no other app is connected to it. "
                + "If the iPhone asked for a PIN, it has to be the right one."
        }
    }

    /// How well a radio is received, or nil if the phone could not tell.
    public static func signal(strength: Int) -> String? {
        switch strength {
        case ...0: return nil
        case 4...: return "Strong signal"
        case 3: return "Good signal"
        default: return "Weak signal"
        }
    }

    /// The three steps of the setup.
    public static let steps = ["Radio", "Models", "Voice"]

    /// Where the setup is, as one sentence for a screen reader.
    public static func step(_ active: Int) -> String {
        "Step \(active + 1) of \(steps.count): \(steps[active])"
    }

    // MARK: Talking

    /// What the large button does now.
    public static func talkTitle(_ mode: TalkMode) -> String {
        switch mode {
        case .waiting: return "Waiting for the radio"
        case .noMicrophone: return "Press to allow the microphone"
        case .idle: return "Hold to talk"
        case .answer: return "Hold to answer"
        case .held: return "Release to send"
        case .handsFree: return "Microphone is on"
        }
    }

    /// What to know about the button now.
    ///
    /// - Parameters:
    ///   - audience: who hears what the user says next, as ``audience(target:privacy:channel:)`` says it.
    ///   - speaker: the name of the sender whose message is being spoken.
    public static func talkHint(_ mode: TalkMode, audience: String, speaker: String?) -> String {
        switch mode {
        case .waiting: return "You can talk as soon as it is connected."
        case .noMicrophone: return "Or type your message."
        case .idle: return audience
        case .answer: return "\(speaker ?? "") is speaking. Holding cuts in."
        case .held: return "Slide to the lock to keep the microphone on."
        case .handsFree: return "What you say is sent. Press to switch it off."
        }
    }

    /// Who hears what the user says next, which is the one thing to know before talking.
    ///
    /// - Parameters:
    ///   - target: the name of the node that the user talks to alone, or nil if they talk to everyone.
    ///   - channel: the channel as ``channel(_:index:)`` calls it.
    public static func audience(target: String?, privacy: Privacy?, channel: String) -> String {
        guard let target, let privacy else {
            return "Everyone on \(channel) hears you."
        }
        switch privacy {
        case .encrypted: return "Only \(target) hears you."
        case .open: return "For \(target), but everyone on the channel can read it."
        case .noKey: return "Your radio does not know the key of \(target) yet."
        }
    }

    // MARK: Models

    /// A number of bytes as phones say how much room something takes: in thousands, and rounded.
    public static func size(bytes: Int64) -> String {
        switch bytes {
        case ..<1_000: return Texts.bytes(Int(bytes))
        case ..<999_500: return "\((bytes + 500) / 1_000) kB"
        case ..<999_500_000: return "\((bytes + 500_000) / 1_000_000) MB"
        default:
            let tenths = (bytes + 50_000_000) / 100_000_000
            return "\(tenths / 10).\(tenths % 10) GB"
        }
    }

    public static func download(bytes: Int64) -> String {
        "Download \(size(bytes: bytes))"
    }

    /// How much of a download is there.
    public static func progress(percent: Int, total: Int64) -> String {
        "\(size(bytes: total / 100 * Int64(percent))) of \(size(bytes: total))"
    }

    public static func percent(_ percent: Int) -> String {
        "\(percent) %"
    }

    /// How far a download is, for somebody who cannot see the bar.
    public static func downloading(percent: Int) -> String {
        "Downloading, \(percent) %"
    }

    public static func problem(_ problem: InstallProblem) -> String {
        switch problem {
        case .noSpace: return "Not enough free space on this phone."
        case .network: return "The download was interrupted. Trying again continues where it stopped."
        case .wrongContent: return "The server sent a wrong file. It was deleted."
        case .storage: return "A file could not be read or stored."
        }
    }

    /// The name of a speech recognition model.
    ///
    /// - Parameter language: the name of its language, in the language of the phone.
    public static func hearing(language: String) -> String {
        "Speech recognition, \(language)"
    }

    /// What there is to download, on the first screen.
    public static func welcomeModels(bytes: Int64) -> String {
        "\(size(bytes: bytes)) to download, once. After that the app needs no internet."
    }

    // MARK: Messages

    public static func bytes(_ count: Int) -> String {
        count == 1 ? "1 byte" : "\(count) bytes"
    }

    /// The size of a text that is not sent yet: of one message, or of how many it takes.
    public static func size(of text: String) -> (bytes: String, messages: String) {
        let count = text.utf8.count
        let messages = TextMessages.split(text).count
        if messages <= 1 {
            return ("\(count) of \(TextMessages.maxTextBytes) bytes", "in this message")
        }
        return (bytes(count), "in \(messages) messages")
    }

    /// What became of a message of the user, and whether that is bad news.
    public static func delivery(_ state: ChatMessage.DeliveryState) -> (text: String, isBad: Bool) {
        switch state {
        case .sending: return ("sending", false)
        case .received: return ("received", false)
        case .heard: return ("heard by another node", false)
        case .notConfirmed: return ("not confirmed", false)
        case .noKey: return ("not sent: your radio does not know the key of that radio yet", true)
        case .notSent: return ("not sent: the radio did not take it", true)
        }
    }

    /// How a message of somebody else was heard, or will be.
    public static func spoken(_ message: ChatMessage, canSpeak: Bool) -> String {
        if message.isUnspoken {
            return "not spoken"
        }
        switch message.voice {
        case .theirs?: return "in their voice"
        case .neutral?: return "in a neutral voice"
        case nil: return canSpeak ? "waiting to be spoken" : "as text"
        }
    }

    public static func voiceArrived(from name: String, bytes count: Int) -> String {
        "Voice of \(name) arrived, \(bytes(count))"
    }

    // MARK: People

    public static func heard(agoMillis: Int64?) -> String? {
        guard let agoMillis else {
            return nil
        }
        let minutes = agoMillis / 60_000
        let hours = minutes / 60
        let days = hours / 24
        if minutes < 1 {
            return "heard just now"
        } else if hours < 1 {
            return "heard \(minutes) \(minutes == 1 ? "minute" : "minutes") ago"
        } else if days < 2 {
            return "heard \(hours) \(hours == 1 ? "hour" : "hours") ago"
        }
        return "heard \(days) days ago"
    }

    public static func hops(_ hops: Int?) -> String? {
        switch hops {
        case nil: return nil
        case 0?: return "in direct reach"
        case 1?: return "over 1 other radio"
        case let hops?: return "over \(hops) other radios"
        }
    }

    /// The number of a radio if its name is shown above, when and how it was heard, and what stands in the way,
    /// on a line of its own.
    public static func detail(of person: RadioNode, privacy: Privacy, nowMillis: Int64) -> String {
        let number = ownName(of: person) == nil ? nil : String(describing: person.id)
        let heard = heard(agoMillis: People.heardAgo(person, nowMillis: nowMillis))
        let first = [number, heard, hops(person.hops)].compactMap { $0 }.joined(separator: ", ")
        let problem = privacy == .noKey
            ? "Your radio does not know its key yet, so nothing can be sent to it alone."
            : nil
        return [first.isEmpty ? nil : first, problem].compactMap { $0 }.joined(separator: "\n")
    }
}
