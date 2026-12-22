import Foundation
import LoRaVoiceModel
import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceSpeech
import UIKit

/// The speech engine and the loudspeaker of this phone.
///
/// The engine blocks for as long as it generates, so it has a thread of its own, on which one thing is spoken
/// after the other. The model is loaded when the first thing is spoken, which takes seconds, and stays loaded
/// until it is deleted or the phone runs out of memory. What comes of it is reported on the main thread.
final class PhoneMouth: Mouth {
    var report: ((MouthEvent) -> Void)?
    let isSupported = SpeechEngine.isSupported

    private let gate: HalfDuplexGate
    private let worker = Worker(name: "com.loravoice.mouth")

    // Under `lock`: on the main thread and on the thread of the engine.
    private let lock = NSLock()
    /// What was asked for and has neither ended nor been stopped.
    private var wanted: Set<Int> = []
    private var playing: (utterance: Int, playback: Playback)?

    // On the thread of the engine.
    private var loaded: (backbone: URL, decoder: URL, engine: SpeechEngine)?

    // On the main thread.
    private var background = UIBackgroundTaskIdentifier.invalid
    private var observer: NSObjectProtocol?

    /// - Parameter gate: closed for the microphone while this speaks.
    init(gate: HalfDuplexGate) {
        self.gate = gate
        observer = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: .main
        ) { [weak self] _ in
            self?.makeRoom()
        }
    }

    func speak(utterance: Int, text: String, voice: [Float], backbone: URL, decoder: URL) {
        lock.lock()
        wanted.insert(utterance)
        lock.unlock()
        holdOn()
        worker.run {
            let result = self.speakNow(utterance, text, voice, backbone, decoder)
            DispatchQueue.main.async {
                self.ended(utterance, result)
            }
        }
    }

    func stop(utterance: Int) {
        lock.lock()
        wanted.remove(utterance)
        let playback = playing?.utterance == utterance ? playing?.playback : nil
        let isIdle = wanted.isEmpty
        lock.unlock()
        playback?.stop()
        if isIdle {
            letGo()
        }
    }

    func makeVoice(of recording: [Float], encoder: URL) {
        worker.run {
            let voice = try? SpeechEngine.embedSpeaker(encoder: encoder, recording: recording)
            DispatchQueue.main.async {
                self.report?(.voice(voice))
            }
        }
    }

    func close() {
        lock.lock()
        wanted = []
        let playback = playing?.playback
        lock.unlock()
        playback?.stop()
        letGo()
        // Behind what is being spoken, which ends with its next piece of sound.
        worker.run {
            self.unload()
        }
    }

    // MARK: - On the thread of the engine

    /// Speaks, and returns when it has been heard or will not be. Nil if it was stopped, of which nothing is
    /// reported.
    private func speakNow(
        _ utterance: Int, _ text: String, _ voice: [Float], _ backbone: URL, _ decoder: URL
    ) -> SpeechResult? {
        guard isWanted(utterance) else {
            return nil
        }
        // The loudspeaker first, as the Android app asks for the sound before it generates any: a phone that is
        // in a call need not load anything, and one that is not on the screen stays awake from here on.
        let playback: Playback
        do {
            playback = try Playback(gate: gate, sampleRate: SpeechEngine.sampleRate)
        } catch {
            return .blocked
        }
        defer { playback.close() }
        lock.lock()
        let isWanted = wanted.contains(utterance)
        if isWanted {
            playing = (utterance, playback)
        }
        lock.unlock()
        guard isWanted else {
            return nil
        }
        defer {
            lock.lock()
            playing = nil
            lock.unlock()
        }

        var hasSound = false
        do {
            let engine = try engine(backbone, decoder)
            // Another seed every time, so that a message that is heard again does not sound like a recording.
            let seed = UInt32.random(in: UInt32.min...UInt32.max)
            try engine.speak(text, voice: voice, seed: seed) { samples in
                guard self.isWanted(utterance) else {
                    return false
                }
                if !hasSound {
                    hasSound = true
                    self.tell(.sound(utterance: utterance), utterance)
                }
                return playback.write(samples)
            }
        } catch {
            // An engine that failed is loaded again the next time.
            unload()
            return self.isWanted(utterance) ? .failed : nil
        }
        guard self.isWanted(utterance) else {
            return nil
        }
        switch playback.drain() {
        case .heard: return .finished
        case .stopped: return nil
        case .lost: return .blocked
        }
    }

    private func engine(_ backbone: URL, _ decoder: URL) throws -> SpeechEngine {
        if let loaded, loaded.backbone == backbone, loaded.decoder == decoder {
            return loaded.engine
        }
        unload()
        let engine = try SpeechEngine.open(backbone: backbone, decoder: decoder)
        loaded = (backbone, decoder, engine)
        return engine
    }

    private func unload() {
        loaded?.engine.close()
        loaded = nil
    }

    private func isWanted(_ utterance: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return wanted.contains(utterance)
    }

    private var isIdle: Bool {
        lock.lock()
        defer { lock.unlock() }
        return wanted.isEmpty
    }

    // MARK: - On the main thread

    private func tell(_ event: MouthEvent, _ utterance: Int) {
        DispatchQueue.main.async {
            if self.isWanted(utterance) {
                self.report?(event)
            }
        }
    }

    private func ended(_ utterance: Int, _ result: SpeechResult?) {
        lock.lock()
        let wasWanted = wanted.remove(utterance) != nil
        let isIdle = wanted.isEmpty
        lock.unlock()
        if isIdle {
            letGo()
        }
        if wasWanted, let result {
            report?(.spoken(utterance: utterance, result))
        }
    }

    /// The phone is short of memory. The model is most of what the app holds, and it is loaded again when the
    /// next message is spoken.
    private func makeRoom() {
        worker.run {
            if self.isIdle {
                self.unload()
            }
        }
    }

    /// Asks the phone for time while something waits to be spoken, for when the app is not on the screen. From
    /// the first sound on the sound itself keeps the app awake.
    private func holdOn() {
        guard background == .invalid else {
            return
        }
        background = UIApplication.shared.beginBackgroundTask(withName: "speech") { [weak self] in
            self?.letGo()
        }
    }

    private func letGo() {
        guard background != .invalid else {
            return
        }
        UIApplication.shared.endBackgroundTask(background)
        background = .invalid
    }
}
