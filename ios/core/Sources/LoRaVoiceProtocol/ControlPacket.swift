// SPDX-License-Identifier: GPL-3.0-or-later

/// A packet on `PRIVATE_APP`, section 3 of the specification.
public enum ControlPacket: Equatable, Sendable {
    case voiceProfile(VoiceProfile)
    case profileRequest(ProfileRequest)
    case profileStatus(ProfileStatus)

    static let magic0: UInt8 = 0x4C
    static let magic1: UInt8 = 0x56
    static let version: UInt8 = 0x02
    static let typeVoiceProfile: UInt8 = 0x01
    static let typeProfileRequest: UInt8 = 0x02
    static let typeProfileStatus: UInt8 = 0x03
    static let headerSize = 4

    /// The packet as it goes over the radio.
    public var bytes: [UInt8] {
        switch self {
        case .voiceProfile(let profile): return profile.bytes
        case .profileRequest(let request): return request.bytes
        case .profileStatus(let status): return status.bytes
        }
    }

    /// Reads a packet. Returns nil for everything a receiver has to ignore: other applications share the port,
    /// so unreadable payloads are normal and not an error.
    public static func parse(_ payload: [UInt8]) -> ControlPacket? {
        guard payload.count >= headerSize else {
            return nil
        }
        guard payload[0] == magic0, payload[1] == magic1, payload[2] == version else {
            return nil
        }
        switch payload[3] {
        case typeVoiceProfile: return VoiceProfile.parse(payload).map(ControlPacket.voiceProfile)
        case typeProfileRequest: return ProfileRequest.parse(payload).map(ControlPacket.profileRequest)
        case typeProfileStatus: return ProfileStatus.parse(payload).map(ControlPacket.profileStatus)
        default: return nil
        }
    }

    static func header(_ type: UInt8) -> [UInt8] {
        [magic0, magic1, version, type]
    }
}

/// Asks a node for its voice profile.
public struct ProfileRequest: Equatable, Sendable {
    /// The voice model the requester can use.
    public let modelId: UInt16
    /// The profile the requester already holds, or 0.
    public let knownProfileId: UInt32

    public init(modelId: UInt16, knownProfileId: UInt32) {
        self.modelId = modelId
        self.knownProfileId = knownProfileId
    }

    static let size = 12

    public var bytes: [UInt8] {
        var packet = ControlPacket.header(ControlPacket.typeProfileRequest)
        packet.append(littleEndian: modelId)
        packet.append(littleEndian: UInt16(0))
        packet.append(littleEndian: knownProfileId)
        return packet
    }

    static func parse(_ payload: [UInt8]) -> ProfileRequest? {
        guard payload.count == size else {
            return nil
        }
        return ProfileRequest(modelId: payload.uint16(at: 4), knownProfileId: payload.uint32(at: 8))
    }
}

/// Answers a request without sending a profile.
public enum ProfileStatus: UInt8, Equatable, Sendable {
    /// The profile named in the request is current.
    case unchanged = 0x01
    /// The node shares no profile for the requested model.
    case unavailable = 0x02

    static let size = 8

    public var bytes: [UInt8] {
        ControlPacket.header(ControlPacket.typeProfileStatus) + [rawValue, 0, 0, 0]
    }

    static func parse(_ payload: [UInt8]) -> ProfileStatus? {
        payload.count == size ? ProfileStatus(rawValue: payload[4]) : nil
    }
}
