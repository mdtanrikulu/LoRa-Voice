import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceRadio

/// What the app says to the user where it takes more than a fixed line, in the words of the Android app.
public enum Texts {
    /// The name to show for a node. Names come from the radio and are untrusted, so they are cleaned.
    public static func name(of node: RadioNode?, id: NodeId) -> String {
        let name = node?.name.map(DisplayText.clean) ?? ""
        return name.isEmpty ? String(describing: id) : name
    }

    public static func name(of radio: SavedRadio?) -> String {
        let name = radio?.name.map(DisplayText.clean) ?? ""
        return name.isEmpty ? "Radio without a name" : name
    }

    public static func name(of channel: RadioChannel?) -> String {
        guard let channel else {
            return "the channel"
        }
        let name = channel.name.map(DisplayText.clean) ?? ""
        if !name.isEmpty {
            return name
        }
        return channel.isPrimary ? "Primary channel" : "Channel \(channel.index)"
    }

    /// One line on the state of the connection, or nil when all is well.
    public static func status(_ radio: RadioState, bluetooth: BluetoothState) -> String? {
        switch bluetooth {
        case .off: return "Bluetooth is off. This phone finds radios over Bluetooth."
        case .notAllowed: return "The app may not use Bluetooth. Allow it in the settings of the phone."
        case .missing: return "This device has no Bluetooth."
        case .unknown, .on: break
        }
        switch radio {
        case .disconnected: return "No radio chosen"
        case .connecting: return "Connecting to the radio. It has to be on and near."
        case .reconnecting: return "Connection to the radio lost. Trying again."
        case .failed(.firmwareTooOld):
            return "The firmware of the radio is too old. Update it with the Meshtastic app or web flasher."
        case .failed(.unreachable):
            return "The radio does not answer. Check that it is on and near, and that no other app is connected to it."
        case .connected: return nil
        }
    }

    public static func delivery(_ state: ChatMessage.DeliveryState) -> String {
        switch state {
        case .sending: return "sending"
        case .received: return "received"
        case .heard: return "heard by another node"
        case .notConfirmed: return "not confirmed"
        case .noKey: return "not sent: your radio does not know the key of that radio yet"
        case .notSent: return "not sent: the radio did not take it"
        }
    }

    /// Who hears what the user says next.
    public static func audience(target: RadioNode?, privacy: Privacy?, channel: RadioChannel?) -> String {
        guard let target, let privacy else {
            return "Everyone on \(name(of: channel)) hears you."
        }
        let name = name(of: target, id: target.id)
        switch privacy {
        case .encrypted: return "Only \(name) hears you."
        case .open: return "For \(name), but everyone on the channel can read it."
        case .noKey: return "Your radio does not know the key of \(name) yet."
        }
    }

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

    public static func signal(_ dBm: Int) -> String {
        if dBm >= -60 {
            return "Strong signal"
        }
        return dBm >= -80 ? "Good signal" : "Weak signal"
    }
}
