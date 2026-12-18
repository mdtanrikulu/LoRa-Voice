// SPDX-License-Identifier: GPL-3.0-or-later
import Foundation

/// The half-duplex rule, section 4.4 of the specification: microphone input is thrown away while the device plays
/// speech and for a short time after. Without it the device would transcribe its own loudspeaker and send the text
/// back, and two devices in one room would keep each other talking.
///
/// Thread safe. The clock returns milliseconds on a monotonic clock.
public final class HalfDuplexGate: @unchecked Sendable {
    public static let tailMillis: Int64 = 300

    private let tail: Int64
    private let clock: @Sendable () -> Int64
    private let lock = NSLock()
    private var playing = 0
    private var openAt: Int64?

    public init(tailMillis: Int64 = HalfDuplexGate.tailMillis, clock: @escaping @Sendable () -> Int64) {
        self.tail = tailMillis
        self.clock = clock
    }

    /// Call before the first sample reaches the loudspeaker.
    public func playbackStarted() {
        lock.lock()
        defer { lock.unlock() }
        playing += 1
    }

    /// Call when the last sample has been heard, not when it has been queued.
    ///
    /// - Precondition: a playback was started and has not ended yet.
    public func playbackEnded() {
        lock.lock()
        defer { lock.unlock() }
        precondition(playing > 0, "playbackEnded without playbackStarted")
        playing -= 1
        openAt = clock() + tail
    }

    /// Whether audio that the microphone delivers now may be used.
    public var isMicrophoneOpen: Bool {
        lock.lock()
        defer { lock.unlock() }
        guard playing == 0 else {
            return false
        }
        guard let openAt else {
            return true
        }
        return clock() >= openAt
    }
}
