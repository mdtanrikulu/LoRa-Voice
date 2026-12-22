import Foundation
import LoRaVoiceListening
import LoRaVoiceModel
import LoRaVoiceNode
import LoRaVoiceProtocol

/// The microphone and the speech recognition of this phone.
///
/// Loading a model, starting the microphone and recognising speech all take longer than the screen can wait, so
/// each has a queue: `control` switches the microphone, and `work` loads the model and recognises. What comes of
/// it is reported on the main thread.
///
/// Every time listening begins or ends it gets a new number. Whatever was begun under an older number is over,
/// and nothing of it is reported.
final class PhoneEar: Ear {
    var report: ((EarEvent) -> Void)?
    /// How loud the microphone hears, from 0 to 1, many times a second. Called on the main thread.
    var onLevel: ((Float) -> Void)?

    private let control = DispatchQueue(label: "com.loravoice.ear.control", qos: .userInitiated)
    private let work = DispatchQueue(label: "com.loravoice.ear.work", qos: .userInitiated)

    // On the main thread.
    private var number = 0

    // On `control`.
    private let microphone = Microphone()
    private var isMicrophoneOn = false
    /// Listening up to this number is over, and the microphone does not go on for it.
    private var over = 0

    // Under `audioLock`: on the thread of the sound system, and on `control`.
    private let audioLock = NSLock()
    /// The number that the microphone records for. What it records for another is thrown away.
    private var recording: Int?
    private var chunker = Chunker()
    private var intake = Intake()
    /// Whether the gate was open when the piece before this one ended.
    private var wasOpen = true

    /// Closed while the phone itself speaks, and for a moment after: what the microphone hears then is not the
    /// user.
    private let gate: HalfDuplexGate

    init(gate: HalfDuplexGate) {
        self.gate = gate
    }

    // On `work`.
    /// The recogniser stays loaded for as long as it is for the same model, also while the microphone fails.
    private var loaded: (directory: URL, recognizer: SpeechRecognizer)?
    private var hearing: (number: Int, utterances: Utterances)?

    /// How many pieces of audio wait for the recogniser.
    private var backlog = 0
    private let backlogLock = NSLock()

    var access: MicrophoneAccess {
        Microphone.access
    }

    func askForAccess() {
        Microphone.askForAccess { [weak self] access in
            self?.report?(.access(access))
        }
    }

    func listen(with model: HearingModel, in directory: URL, microphoneWanted: Bool) {
        number += 1
        let number = self.number
        control.async {
            self.switchOff(endingBefore: number)
        }
        work.async {
            self.hearing = nil
            do {
                let recognizer = try self.recognizer(for: model, in: directory)
                self.hearing = (number, Utterances(recognizer))
            } catch {
                self.fail(number)
            }
        }
        if microphoneWanted {
            wantMicrophone(true)
        }
    }

    func wantMicrophone(_ isWanted: Bool) {
        let number = self.number
        control.async {
            if isWanted {
                self.switchOn(number)
            } else {
                self.switchOff(completing: number)
            }
        }
    }

    func stop() {
        number += 1
        let number = self.number
        control.async {
            self.switchOff(endingBefore: number)
        }
        work.async {
            self.hearing = nil
            self.loaded = nil
        }
    }

    // MARK: - The microphone, on `control`

    private func switchOn(_ number: Int) {
        guard number > over, !isMicrophoneOn else {
            return
        }
        audioLock.lock()
        recording = number
        chunker = Chunker()
        intake = Intake()
        wasOpen = gate.isMicrophoneOpen
        audioLock.unlock()
        do {
            try microphone.start(
                onAudio: { [weak self] samples in self?.recorded(samples, number) },
                onLost: { [weak self] in
                    guard let self else {
                        return
                    }
                    self.control.async {
                        self.lost(number)
                    }
                }
            )
        } catch {
            _ = endRecording()
            work.async {
                self.fail(number)
            }
            return
        }
        isMicrophoneOn = true
        tell(.microphone(isOn: true), number)
    }

    /// Switches the microphone off, and has the recogniser complete what was said.
    private func switchOff(completing number: Int) {
        guard isMicrophoneOn else {
            return
        }
        let end = endRecording()
        microphone.stop()
        isMicrophoneOn = false
        level(0)
        tell(.microphone(isOn: false), number)
        // No audio is handed on any more, so this is behind all of it.
        hand(end, number)
    }

    /// From here on nothing that the microphone records is used. Returns the end of what was.
    private func endRecording() -> Recorded {
        audioLock.lock()
        defer { audioLock.unlock() }
        recording = nil
        chunker.clear()
        return intake.end()
    }

    /// Switches the microphone off because listening ended, and nothing of it is wanted any more.
    private func switchOff(endingBefore number: Int) {
        over = max(over, number - 1)
        if isMicrophoneOn {
            _ = endRecording()
            microphone.stop()
            isMicrophoneOn = false
            level(0)
        }
    }

    /// The phone took the microphone away.
    private func lost(_ number: Int) {
        guard number > over, isMicrophoneOn else {
            return
        }
        work.async {
            self.fail(number)
        }
    }

    // MARK: - Audio, on the thread of the sound system

    private func recorded(_ samples: [Float], _ number: Int) {
        audioLock.lock()
        defer { audioLock.unlock() }
        guard recording == number else {
            return
        }
        for chunk in chunker.add(samples) {
            level(Audio.level(of: chunk))
            backlogLock.lock()
            let hasRoom = backlog < Audio.queuedChunks
            backlogLock.unlock()
            // Of use only if the phone was silent from its beginning to its end.
            let isOpen = gate.isMicrophoneOpen
            let isUsable = wasOpen && isOpen
            wasOpen = isOpen
            for recorded in intake.take(chunk, isUsable: isUsable, hasRoom: hasRoom) {
                hand(recorded, number)
            }
        }
    }

    private func hand(_ recorded: Recorded, _ number: Int) {
        backlogLock.lock()
        backlog += 1
        backlogLock.unlock()
        work.async {
            self.backlogLock.lock()
            self.backlog -= 1
            self.backlogLock.unlock()
            self.take(recorded, number)
        }
    }

    // MARK: - Recognition, on `work`

    private func recognizer(for model: HearingModel, in directory: URL) throws -> SpeechRecognizer {
        // What it heard last belongs to another time. One that cannot leave that behind is loaded again.
        if let loaded, loaded.directory == directory, (try? loaded.recognizer.finish()) != nil {
            return loaded.recognizer
        }
        loaded = nil
        let recognizer = RenewingRecognizer(try MoonshineRecognizer(directory: directory, size: model.sizeClass))
        loaded = (directory, recognizer)
        return recognizer
    }

    private func take(_ recorded: Recorded, _ number: Int) {
        guard hearing?.number == number else {
            return
        }
        do {
            for speech in try hearing?.utterances.take(recorded) ?? [] {
                tell(.heard(speech), number)
            }
        } catch {
            // A recogniser that failed once is not trusted again.
            loaded = nil
            fail(number)
        }
    }

    /// Listening under this number ends here.
    private func fail(_ number: Int) {
        if hearing?.number == number {
            hearing = nil
        }
        control.async {
            self.switchOff(endingBefore: number + 1)
        }
        tell(.failed, number)
    }

    // MARK: - To the main thread

    private func tell(_ event: EarEvent, _ number: Int) {
        DispatchQueue.main.async {
            guard number == self.number else {
                return
            }
            if event == .failed {
                // Whatever else was begun under this number is over.
                self.number += 1
            }
            self.report?(event)
        }
    }

    private func level(_ level: Float) {
        DispatchQueue.main.async {
            self.onLevel?(level)
        }
    }
}
