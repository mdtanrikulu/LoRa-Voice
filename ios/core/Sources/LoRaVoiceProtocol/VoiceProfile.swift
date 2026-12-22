// SPDX-License-Identifier: GPL-3.0-or-later

/// How a person sounds: a speaker embedding, quantised and packed for the radio (section 3.1).
///
/// This is biometric data. Do not log it, and do not store another person's profile without being asked to.
public struct VoiceProfile: Hashable, Sendable {
    private let packet: [UInt8]

    private init(packet: [UInt8]) {
        self.packet = packet
    }

    public var modelId: UInt16 {
        packet.uint16(at: Self.modelOffset)
    }

    public var dimension: Int {
        Int(packet[Self.dimensionOffset])
    }

    /// Checksum of the packet and name of the profile. It is not a signature.
    public var id: UInt32 {
        packet.uint32(at: packet.count - Self.checksumSize)
    }

    var scale: Float {
        Float(bitPattern: packet.uint32(at: Self.scaleOffset))
    }

    /// A value as it is packed: a whole number from 0 to 15, and the first of two is in the upper half of its byte.
    func quantised(_ index: Int) -> Int {
        let pair = Int(packet[Self.valuesOffset + index / 2])
        return (index % 2 == 0 ? pair >> 4 : pair) & 0xF
    }

    /// The values as they are packed, each from 0 to 15: enough to draw the voice, and as personal as the profile.
    public func levels() -> [Int] {
        (0..<dimension).map(quantised)
    }

    /// The embedding to give to the synthesiser. Do not normalise it: its length carries information.
    public func embedding() -> [Float] {
        let scale = Double(self.scale)
        return (0..<dimension).map { Float((Double(quantised($0)) - 7.5) * scale) }
    }

    /// The packet as it goes over the radio.
    public var bytes: [UInt8] {
        packet
    }

    /// The largest dimension that its field can hold.
    public static let maxDimension = 255

    /// Real scales stay near 0.1. Far larger values crash the engine, so a forged profile could do that.
    private static let maxScale: Float = 100
    /// How many steps the largest value is away from zero. What is beyond the eighth is clipped.
    private static let stepsToPeak = 8.75
    private static let modelOffset = 4
    private static let encodingOffset = 6
    private static let dimensionOffset = 7
    private static let scaleOffset = 8
    private static let valuesOffset = 12
    private static let encodingFourBit: UInt8 = 0x02
    private static let checksumSize = 4
    /// Bytes of a profile packet that are not embedding values.
    private static let overhead = 16

    /// Quantises `embedding`. Returns nil if it cannot be represented: it is all zero, too quiet or too loud, has
    /// a value that is not finite, or its checksum happens to be the reserved value 0. The user should record again
    /// then.
    ///
    /// - Precondition: `modelId` is not 0, and `embedding` has 1 to 255 values, and as many as the model has if the
    ///   model is registered.
    public static func encode(modelId: UInt16, embedding: [Float]) -> VoiceProfile? {
        precondition(modelId != 0, "not a model id: 0")
        precondition((1...maxDimension).contains(embedding.count), "an embedding has 1 to 255 values")
        if let dimension = VoiceModels.dimension(of: modelId) {
            precondition(embedding.count == dimension, "embeddings of this model have another length")
        }
        guard embedding.allSatisfy(\.isFinite) else {
            return nil
        }
        // Widths and rounding follow the specification exactly. The same embedding has to give the same profile
        // id on every platform.
        let peak = embedding.reduce(Float(0)) { max($0, abs($1)) }
        let scale = Float(Double(peak) / stepsToPeak)
        guard isUsable(scale) else {
            return nil
        }
        var packet = ControlPacket.header(ControlPacket.typeVoiceProfile)
        packet.append(littleEndian: modelId)
        packet.append(encodingFourBit)
        packet.append(UInt8(embedding.count))
        packet.append(littleEndian: scale.bitPattern)
        let quantised = embedding.map { value -> UInt8 in
            let step = (Double(value) / Double(scale)).rounded(.down) + 8
            return UInt8(min(max(step, 0), 15))
        }
        for index in stride(from: 0, to: quantised.count, by: 2) {
            let second = index + 1 < quantised.count ? quantised[index + 1] : 0
            packet.append(quantised[index] << 4 | second)
        }
        let id = CRC32.checksum(packet)
        guard id != 0 else {
            return nil
        }
        packet.append(littleEndian: id)
        return VoiceProfile(packet: packet)
    }

    /// Reads a profile packet, or returns nil if it is not a valid one.
    public static func parse(_ payload: [UInt8]) -> VoiceProfile? {
        guard (packetSize(1)...packetSize(maxDimension)).contains(payload.count) else {
            return nil
        }
        guard payload[0] == ControlPacket.magic0, payload[1] == ControlPacket.magic1 else {
            return nil
        }
        guard payload[2] == ControlPacket.version, payload[3] == ControlPacket.typeVoiceProfile else {
            return nil
        }
        guard payload[encodingOffset] == encodingFourBit else {
            return nil
        }
        let profile = VoiceProfile(packet: payload)
        guard profile.dimension != 0, payload.count == packetSize(profile.dimension) else {
            return nil
        }
        guard profile.modelId != 0 else {
            return nil
        }
        guard profile.dimension == VoiceModels.dimension(of: profile.modelId) ?? profile.dimension else {
            return nil
        }
        guard isUsable(profile.scale) else {
            return nil
        }
        if profile.dimension % 2 == 1, profile.quantised(profile.dimension) != 0 {
            return nil
        }
        guard profile.id != 0, profile.id == CRC32.checksum(payload.dropLast(checksumSize)) else {
            return nil
        }
        return profile
    }

    private static func isUsable(_ scale: Float) -> Bool {
        scale > 0 && scale <= maxScale
    }

    private static func packetSize(_ dimension: Int) -> Int {
        overhead + (dimension + 1) / 2
    }
}

/// A voice does not end up in logs by accident: none of the ways to print a value shows it.
extension VoiceProfile: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public var description: String {
        "VoiceProfile"
    }

    public var debugDescription: String {
        "VoiceProfile"
    }

    public var customMirror: Mirror {
        Mirror(self, children: [])
    }
}
