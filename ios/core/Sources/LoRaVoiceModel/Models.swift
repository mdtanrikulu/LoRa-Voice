import LoRaVoiceProtocol

/// What the app knows of the models without downloading anything.
public enum Models {
    /// The voice for senders whose own is not known: `neutral_voice.packet_hex` of the first model in
    /// `core/models.json`. A test keeps the two the same.
    public static let neutralVoice: VoiceProfile = {
        guard let profile = VoiceProfile.parse(bytes(neutralVoiceHex)) else {
            preconditionFailure("the neutral voice in this file is no voice packet")
        }
        return profile
    }()

    /// How many bytes a voice takes on the air.
    public static var profileBytes: Int {
        neutralVoice.bytes.count
    }

    static let neutralVoiceHex =
        "4c560201010002c0db24ec3d6a98777b16b769c89b5a694b687d469b82b98a648797ab77858cc638" +
        "8ab8164949984b57eb962a7558657ab844e625c8b7b3377a6a5a6664779b79a7bb6a66987b88a783" +
        "485466a7887a4788778677a86995a69f9d6c6ac688c55e8caa48669ab863ff09"

    static func bytes(_ hex: String) -> [UInt8] {
        var bytes: [UInt8] = []
        var rest = Substring(hex)
        while rest.count >= 2 {
            bytes.append(UInt8(rest.prefix(2), radix: 16) ?? 0)
            rest = rest.dropFirst(2)
        }
        return bytes
    }
}
