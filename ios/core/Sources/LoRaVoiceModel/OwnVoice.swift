import Foundation
import LoRaVoiceNode
import LoRaVoiceProtocol

/// The user's own voice: recording it, hearing it, keeping it and giving it to others. The recording exists only
/// in memory, and only until a voice is made of it.
extension AppModel {
    // MARK: - Giving it to others

    /// Whom the user gives their voice to, as the station wants to know it.
    public var sharedWith: Sharing {
        switch sharing {
        case .nobody: return .nobody
        case .everyone: return .everyone
        case .chosen: return .only(chosenNodes)
        }
    }

    public func setSharing(_ mode: SharingMode) {
        guard mode != sharing else {
            return
        }
        sharing = mode
        settings.sharing = mode
        shareVoice()
    }

    /// Adds a node to those that the user gives their voice to, or takes it away from them.
    public func setChosen(_ node: NodeId, _ isChosen: Bool) {
        guard chosenNodes.contains(node) != isChosen else {
            return
        }
        if isChosen {
            chosenNodes.insert(node)
        } else {
            chosenNodes.remove(node)
        }
        settings.chosenNodes = chosenNodes
        shareVoice()
    }

    /// Tells the station what the user shares of their voice.
    func shareVoice() {
        tell(.sharedVoice(SharedVoice(profile: ownVoice, sharing: sharedWith)))
    }

    // MARK: - Recording it

    /// Begins to record the user. Call only after the user has agreed. Without the permission for the
    /// microphone it asks for that, and the user begins again.
    public func recordVoice() {
        guard recording.isIdle, voiceAvailability == .ready else {
            return
        }
        guard microphone == .allowed else {
            allowMicrophone()
            return
        }
        stopSample()
        voiceLevels = []
        voiceReports = 0
        recording = .recording(seconds: 0, level: 0, levels: [])
        // The station neither listens nor begins to speak meanwhile.
        tell(.paused(true))
        recorder.record()
    }

    /// Ends the recording and makes a voice of it.
    public func finishRecording() {
        if case .recording = recording {
            recorder.finish()
        }
    }

    /// Ends the recording and throws it away.
    public func cancelRecording() {
        guard case .recording = recording else {
            return
        }
        recorder.cancel()
        endRecording(problem: nil)
    }

    func reported(_ event: RecorderEvent) {
        guard case .recording = recording else {
            // Nothing is being recorded any more.
            return
        }
        switch event {
        case .progress(let seconds, let level):
            if voiceLevels.count < VoiceRecording.ringSize {
                voiceLevels.append(level)
            } else {
                voiceLevels[voiceReports % VoiceRecording.ringSize] = level
            }
            voiceReports += 1
            recording = .recording(seconds: seconds, level: level, levels: voiceLevels)
            onChange?()
        case .failed:
            endRecording(problem: .microphone)
        case .recorded(let samples):
            guard samples.count >= VoiceRecording.minSeconds * VoiceRecording.sampleRate else {
                endRecording(problem: .short)
                return
            }
            guard let voiceModel, isVoiceModelInstalled else {
                endRecording(problem: .failed)
                return
            }
            recording = .computing
            mouth.makeVoice(of: samples, encoder: location(of: voiceModel.speakerEncoder, in: voiceModel))
            onChange?()
        }
    }

    /// The mouth made a voice of the recording, or could not.
    func voiceMade(_ values: [Float]?) {
        guard recording == .computing else {
            return
        }
        guard let values, let voiceModel,
              let profile = VoiceProfile.encode(modelId: voiceModel.id, embedding: values)
        else {
            endRecording(problem: .failed)
            return
        }
        do {
            try voiceStore.save(profile)
        } catch {
            endRecording(problem: .storage)
            return
        }
        ownVoice = profile
        shareVoice()
        endRecording(problem: nil)
    }

    private func endRecording(problem: VoiceProblem?) {
        recording = .idle(problem: problem)
        voiceLevels = []
        voiceReports = 0
        tell(.paused(false))
    }

    /// Deletes the user's voice. Others who have it keep it until they forget it.
    public func deleteVoice() {
        guard recording.isIdle else {
            return
        }
        stopSample()
        do {
            try voiceStore.delete()
        } catch {
            recording = .idle(problem: .storage)
            onChange?()
            return
        }
        ownVoice = nil
        recording = .idle(problem: nil)
        shareVoice()
    }

    // MARK: - Hearing it

    /// Speaks a sentence in the user's voice, or stops doing so. The first time takes seconds, since the model
    /// has to be loaded.
    public func toggleSample(_ text: String) {
        if sampleUtterance != nil {
            stopSample()
            return
        }
        guard let ownVoice, let voiceModel, voiceAvailability == .ready, recording.isIdle,
              let prepared = preparer.prepare(text)
        else {
            return
        }
        lastSample -= 1
        sampleUtterance = lastSample
        sample = .preparing
        mouth.speak(
            utterance: lastSample, text: prepared, voice: ownVoice.embedding(),
            backbone: location(of: voiceModel.backbone, in: voiceModel),
            decoder: location(of: voiceModel.decoder, in: voiceModel)
        )
        onChange?()
    }

    public func stopSample() {
        guard let utterance = sampleUtterance else {
            return
        }
        sampleUtterance = nil
        mouth.stop(utterance: utterance)
        sample = .idle(problem: nil)
        onChange?()
    }

    /// What became of the sentence in the user's voice.
    func sampleEnded(_ result: SpeechResult) {
        sampleUtterance = nil
        switch result {
        case .finished: sample = .idle(problem: nil)
        case .blocked: sample = .idle(problem: .blocked)
        case .failed: sample = .idle(problem: .failed)
        }
        onChange?()
    }
}
