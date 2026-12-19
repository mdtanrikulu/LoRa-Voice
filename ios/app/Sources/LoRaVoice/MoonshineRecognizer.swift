import Foundation
import LoRaVoiceListening
import LoRaVoiceModel
import LoRaVoiceNode
import MoonshineVoice

/// Speech recognition with a Moonshine streaming model. Works offline.
///
/// Moonshine remembers everything it has heard since the stream was started: wrap it in a
/// ``RenewingRecognizer``.
final class MoonshineRecognizer: SpeechRecognizer {
    /// The stream keeps the model that it belongs to. Both are freed with this recogniser.
    private let stream: MoonshineVoice.Stream
    private var heard: [HeardSpeech] = []
    private var failure: Error?
    private var isStreaming = false

    /// Loads the model files in a directory, which takes a while.
    init(directory: URL, size: HearingSize) throws {
        let arch: ModelArch
        switch size {
        case .tiny: arch = .tinyStreaming
        case .small: arch = .smallStreaming
        case .medium: arch = .mediumStreaming
        }
        // The library would otherwise return the audio of every utterance with its text, and keep both.
        let options = [TranscriberOption(name: "return_audio_data", value: "false")]
        let transcriber = try Transcriber(modelPath: directory.path, modelArch: arch, options: options)
        stream = try transcriber.createStream()
        // Moonshine calls this while it is given audio, on the thread that gives it.
        stream.addListener { [weak self] event in
            self?.note(event)
        }
    }

    func add(_ samples: [Float]) throws -> [HeardSpeech] {
        if !isStreaming {
            // Starting the stream again clears its transcript.
            try stream.start()
            isStreaming = true
        }
        try stream.addAudio(samples, sampleRate: Int32(Audio.sampleRate))
        return try collect()
    }

    func finish() throws -> [HeardSpeech] {
        if isStreaming {
            isStreaming = false
            try stream.stop()
        }
        return try collect()
    }

    private func note(_ event: TranscriptEvent) {
        if let problem = event as? TranscriptError {
            failure = problem.error
            return
        }
        let text = event.line.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else {
            return
        }
        if event is LineCompleted {
            heard.append(.final(text))
        } else if event is LineTextChanged, !event.line.isComplete {
            heard.append(.partial(text))
        }
    }

    private func collect() throws -> [HeardSpeech] {
        defer {
            heard = []
            failure = nil
        }
        if let failure {
            throw failure
        }
        return heard
    }
}
