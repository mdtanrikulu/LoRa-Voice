import AVFoundation
import LoRaVoiceProtocol

/// The loudspeaker cannot be used now.
struct LoudspeakerError: Error {}

/// The one connection of the app to the sound of the phone, which the microphone and the loudspeaker share.
///
/// It is set up for both at once, so that speech can begin while the microphone is on without the phone
/// changing anything underneath it. Sound comes from the loudspeaker and not from the earpiece, or from
/// headphones if there are any. Music of other apps pauses for as long as somebody here uses the sound, and goes
/// on after that.
///
/// Thread safe.
final class SoundSession {
    static let shared = SoundSession()

    private let lock = NSLock()
    private var users = 0

    private init() {}

    /// Before sound is recorded or made. Every call that returns is followed by one of ``end()``.
    ///
    /// - Throws: if the phone does not let the app use the sound now, for example during a call.
    func begin() throws {
        lock.lock()
        defer { lock.unlock() }
        let session = AVAudioSession.sharedInstance()
        if users == 0 {
            try session.setCategory(.playAndRecord, mode: .default, options: SoundSession.options)
        }
        do {
            // Also when it is in use already: a call may have taken it away meanwhile.
            try session.setActive(true)
        } catch {
            guard users == 0 else {
                throw error
            }
            // An app that is not on the screen may not silence others. It may speak over them, as a map does.
            try session.setCategory(
                .playAndRecord, mode: .default, options: SoundSession.options.union(.duckOthers)
            )
            try session.setActive(true)
        }
        users += 1
    }

    func end() {
        lock.lock()
        defer { lock.unlock() }
        guard users > 0 else {
            return
        }
        users -= 1
        if users == 0 {
            // Music that was interrupted may go on.
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
    }

    private static let options: AVAudioSession.CategoryOptions = [.defaultToSpeaker, .allowBluetoothA2DP]
}

/// One piece of speech on its way through the loudspeaker: mono, 44 100 samples a second or whatever it is told.
///
/// Whoever generates the speech writes it and waits until it has been heard, on one thread. It can be stopped
/// from any thread. The microphone is closed, by the gate, from the first sample until the last has been heard.
final class Playback {
    enum End {
        /// Everything that was written has been heard.
        case heard
        /// Somebody stopped it.
        case stopped
        /// The phone took the loudspeaker away: a call, or headphones that were pulled out.
        case lost
    }

    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private let gate: HalfDuplexGate
    private var observers: [NSObjectProtocol] = []

    private let condition = NSCondition()
    /// Pieces that are queued and not heard yet.
    private var waiting = 0
    /// How many samples were queued in all.
    private var written = 0
    private var end: End?
    private var hasSound = false

    /// Takes the loudspeaker, which pauses the music of other apps.
    ///
    /// - Throws: if the phone may not make sound now.
    init(gate: HalfDuplexGate, sampleRate: Int) throws {
        guard
            let format = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: 1, interleaved: false
            )
        else {
            throw LoudspeakerError()
        }
        self.format = format
        self.gate = gate
        try SoundSession.shared.begin()
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        engine.prepare()
        do {
            try engine.start()
        } catch {
            SoundSession.shared.end()
            throw error
        }
        player.play()

        let center = NotificationCenter.default
        observers = [
            center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: nil) {
                [weak self] note in
                let kind = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
                if kind == AVAudioSession.InterruptionType.began.rawValue {
                    self?.finish(.lost)
                }
            },
            // The phone stops what plays when the way out changes, and says so with this.
            center.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) {
                [weak self] _ in
                if self?.engine.isRunning == false {
                    self?.finish(.lost)
                }
            },
        ]
    }

    /// Queues samples from -1 to 1 behind what is queued, without waiting. Returns false if the playback is over,
    /// and nothing more will be heard.
    func write(_ samples: [Float]) -> Bool {
        let count = AVAudioFrameCount(samples.count)
        guard count > 0 else {
            return isGoing
        }
        guard
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count),
            let channels = buffer.floatChannelData
        else {
            finish(.lost)
            return false
        }
        samples.withUnsafeBufferPointer { source in
            if let first = source.baseAddress {
                channels[0].update(from: first, count: samples.count)
            }
        }
        buffer.frameLength = count

        condition.lock()
        guard end == nil else {
            condition.unlock()
            return false
        }
        if !hasSound {
            hasSound = true
            gate.playbackStarted()
        }
        waiting += 1
        written += samples.count
        condition.unlock()
        // Called when the piece has left the loudspeaker, and when the player is stopped before that.
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            self?.heard()
        }
        return true
    }

    /// Waits until everything that was written has been heard, or until the playback is over for another reason.
    func drain() -> End {
        condition.lock()
        defer { condition.unlock() }
        // What is queued takes no longer than all that was written. A player that lost it without a word must
        // not keep whoever waits here for ever, and with them everything that is spoken afterwards.
        let limit = Date().addingTimeInterval(Double(written) / format.sampleRate + 2)
        while waiting > 0, end == nil {
            if !condition.wait(until: limit) {
                end = .lost
            }
        }
        return end ?? .heard
    }

    /// Stops at once. What is queued is not heard.
    func stop() {
        finish(.stopped)
    }

    /// Lets go of the loudspeaker. Called once, by the thread that wrote, after everything else.
    func close() {
        for observer in observers {
            NotificationCenter.default.removeObserver(observer)
        }
        observers = []
        player.stop()
        engine.stop()
        condition.lock()
        let hadSound = hasSound
        hasSound = false
        if end == nil {
            end = .stopped
        }
        condition.unlock()
        if hadSound {
            gate.playbackEnded()
        }
        SoundSession.shared.end()
    }

    private var isGoing: Bool {
        condition.lock()
        defer { condition.unlock() }
        return end == nil
    }

    private func heard() {
        condition.lock()
        waiting -= 1
        condition.broadcast()
        condition.unlock()
    }

    private func finish(_ how: End) {
        condition.lock()
        guard end == nil else {
            condition.unlock()
            return
        }
        end = how
        condition.broadcast()
        condition.unlock()
        // Not under the lock: stopping calls back for every piece that is queued.
        player.stop()
    }
}
