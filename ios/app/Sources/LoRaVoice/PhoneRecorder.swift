import Foundation
import LoRaVoiceModel
import LoRaVoiceProtocol

/// Records a sample of the user's voice with the microphone of this phone, in memory only.
///
/// The microphone is switched on a queue of its own, since that takes longer than the screen can wait. What is
/// recorded arrives on a thread of the sound system. What comes of it is reported on the main thread.
///
/// Every recording has a number. Whatever belongs to an older one is over, and nothing of it is reported.
final class PhoneRecorder: Recorder {
    var report: ((RecorderEvent) -> Void)?

    private let gate: HalfDuplexGate
    private let queue = DispatchQueue(label: "com.loravoice.recorder", qos: .userInitiated)

    // On the main thread.
    private var number = 0

    // On `queue`.
    private let microphone = Microphone()

    // Under `lock`: on the thread of the sound system, and on `queue`.
    private let lock = NSLock()
    /// The recording that runs, and its number.
    private var recording: Int?
    private var take = VoiceTake()

    /// - Parameter gate: closed while the phone itself speaks. What the microphone hears then is not the user.
    init(gate: HalfDuplexGate) {
        self.gate = gate
    }

    func record() {
        number += 1
        let number = self.number
        queue.async {
            self.start(number)
        }
    }

    func finish() {
        let number = self.number
        queue.async {
            self.complete(number)
        }
    }

    func cancel() {
        number += 1
        queue.async {
            _ = self.end()
        }
    }

    // MARK: - On `queue`

    private func start(_ number: Int) {
        _ = end()
        lock.lock()
        recording = number
        take = VoiceTake()
        lock.unlock()
        do {
            try microphone.start(
                onAudio: { [weak self] samples in self?.recorded(samples, number) },
                onLost: { [weak self] in
                    guard let self else {
                        return
                    }
                    self.queue.async {
                        self.fail(number)
                    }
                }
            )
        } catch {
            fail(number)
        }
    }

    /// Ends the recording that runs, if one does, and returns what it recorded.
    private func end() -> [Float] {
        lock.lock()
        let samples = take.samples
        recording = nil
        // Not kept for longer than it is needed: it is the voice of the user.
        take = VoiceTake()
        lock.unlock()
        microphone.stop()
        return samples
    }

    private func complete(_ number: Int) {
        guard isRecording(number) else {
            return
        }
        tell(.recorded(end()), number, isLast: true)
    }

    private func fail(_ number: Int) {
        guard isRecording(number) else {
            return
        }
        _ = end()
        tell(.failed, number, isLast: true)
    }

    private func isRecording(_ number: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return recording == number
    }

    // MARK: - Audio, on the thread of the sound system

    private func recorded(_ samples: [Float], _ number: Int) {
        lock.lock()
        defer { lock.unlock() }
        guard recording == number, !take.isFull else {
            return
        }
        // What the phone itself says is not the voice of the user.
        for event in take.add(samples, isOpen: { gate.isMicrophoneOpen }) {
            tell(event, number)
        }
        if take.isFull {
            // As long as a recording may be. The microphone is switched off where it was switched on.
            queue.async {
                self.complete(number)
            }
        }
    }

    // MARK: - To the main thread

    private func tell(_ event: RecorderEvent, _ number: Int, isLast: Bool = false) {
        DispatchQueue.main.async {
            guard number == self.number else {
                return
            }
            if isLast {
                // Whatever else was begun under this number is over.
                self.number += 1
            }
            self.report?(event)
        }
    }
}
