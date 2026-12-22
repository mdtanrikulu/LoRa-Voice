// SPDX-License-Identifier: GPL-3.0-or-later

/// The voice model registry, section 5 of the specification.
public enum VoiceModels {
    /// ZONOS3-Mini with the MECT-B2 speaker encoder.
    public static let zonos3Mini: UInt16 = 0x0001

    /// Length of the model's embeddings, or nil for a model that is not registered.
    public static func dimension(of modelId: UInt16) -> Int? {
        modelId == zonos3Mini ? 192 : nil
    }
}
