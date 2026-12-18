package com.loravoice.app.ui.voice

import androidx.annotation.StringRes
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.loravoice.app.AppContainer
import com.loravoice.app.R
import com.loravoice.app.ui.asStateOf
import com.loravoice.app.voice.VoiceRecorder
import com.loravoice.protocol.VoiceProfile
import com.loravoice.stt.Microphone
import com.loravoice.tts.SpeechEngine
import com.loravoice.tts.SpeechEngineException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch
import java.io.IOException

sealed interface RecordingState {
    /** @property problem why the last attempt gave no voice, as a string resource. */
    data class Idle(
        @StringRes val problem: Int? = null,
    ) : RecordingState

    /**
     * @property levels how loud it was, from 0 to 1, one value for each report of the recorder. Only the newest
     *   [RING_SIZE] are kept, each at its place in a ring, so that a picture of them can go round like a clock.
     */
    data class Recording(val progress: VoiceRecorder.Progress, val levels: List<Float> = emptyList()) : RecordingState {
        companion object {
            /** As many reports as the shortest recording has. */
            const val RING_SIZE = VoiceRecorder.MIN_SECONDS * VoiceRecorder.CHUNKS_PER_SECOND
        }
    }

    /** The recording is being turned into a profile. */
    data object Computing : RecordingState
}

enum class VoiceAvailability { READY, MODEL_MISSING, UNSUPPORTED }

/** Whether the user is hearing a sentence in their voice. */
sealed interface SampleState {
    /** @property problem why the last attempt gave no sound, as a string resource. */
    data class Idle(
        @StringRes val problem: Int? = null,
    ) : SampleState

    /** The model is being loaded, or the first sound is being made. */
    data object Preparing : SampleState

    data object Speaking : SampleState
}

data class VoiceState(
    /** The user's voice. It is personal: show it, but do not log it. */
    val profile: VoiceProfile? = null,
    val availability: VoiceAvailability = VoiceAvailability.READY,
    val recording: RecordingState = RecordingState.Idle(),
    val sample: SampleState = SampleState.Idle(),
) {
    val hasVoice: Boolean get() = profile != null
}

/** Records the user and makes a voice profile of it. The recording exists only in memory and only until then. */
class VoiceViewModel(private val container: AppContainer) : ViewModel() {
    private val recording = MutableStateFlow<RecordingState>(RecordingState.Idle())
    private val sample = MutableStateFlow<SampleState>(SampleState.Idle())
    private var job: Job? = null
    private var sampleJob: Job? = null

    @Volatile
    private var isFinished = false

    private val availability = container.models.revision.map {
        val voice = container.catalog.voice
        val encoder = container.models.fileOf(voice, voice.speakerEncoder)
        when {
            !SpeechEngine.isSupported() -> VoiceAvailability.UNSUPPORTED
            encoder.length() != voice.speakerEncoder.size -> VoiceAvailability.MODEL_MISSING
            else -> VoiceAvailability.READY
        }
    }.flowOn(Dispatchers.IO)

    val state: StateFlow<VoiceState> =
        combine(container.ownVoice.profile, availability, recording, sample, ::VoiceState)
            .asStateOf(this, VoiceState(container.ownVoice.profile.value))

    /** Call only after the user has agreed. */
    fun record() {
        if (job?.isActive == true) return
        isFinished = false
        stopSample()
        job = viewModelScope.launch {
            var problem: Int? = null
            recording.value = RecordingState.Recording(VoiceRecorder.Progress(0, 0f))
            container.isRecordingVoice.value = true
            try {
                problem = recordProfile()
            } finally {
                container.isRecordingVoice.value = false
                recording.value = RecordingState.Idle(problem)
            }
        }
    }

    /** Returns what went wrong, or null. */
    private suspend fun recordProfile(): Int? {
        val levels = FloatArray(RecordingState.Recording.RING_SIZE)
        var reports = 0
        val samples = try {
            container.recorder.record({ isFinished }) { progress ->
                levels[reports++ % levels.size] = progress.level
                recording.value = RecordingState.Recording(progress, levels.take(minOf(reports, levels.size)))
            }
        } catch (_: IOException) {
            return R.string.voice_error_microphone
        }
        val embedding = try {
            if (samples.size < VoiceRecorder.MIN_SECONDS * Microphone.SAMPLE_RATE) return R.string.voice_error_short
            recording.value = RecordingState.Computing
            val voice = container.catalog.voice
            SpeechEngine.embedSpeaker(container.models.fileOf(voice, voice.speakerEncoder), samples)
        } catch (_: SpeechEngineException) {
            return R.string.voice_error_failed
        } finally {
            samples.fill(0f)
        }
        val profile = VoiceProfile.encode(container.catalog.voice.id, embedding) ?: return R.string.voice_error_failed
        return try {
            container.ownVoice.save(profile)
            null
        } catch (_: IOException) {
            R.string.voice_error_storage
        }
    }

    /** Ends the recording and uses it. */
    fun finish() {
        isFinished = true
    }

    /** Ends the recording and throws it away. */
    fun cancel() {
        if (recording.value is RecordingState.Recording) job?.cancel()
    }

    /**
     * Speaks [text] in the user's voice, or stops doing so. The first time takes several seconds if no node is
     * running, since the model has to be loaded.
     */
    fun toggleSample(text: String) {
        if (sampleJob?.isActive == true) return stopSample()
        val profile = container.ownVoice.profile.value ?: return
        sampleJob = viewModelScope.launch {
            var problem: Int? = null
            sample.value = SampleState.Preparing
            try {
                val wasHeard = container.host.speakSample(text, profile.embedding()) {
                    sample.value = SampleState.Speaking
                }
                if (!wasHeard) problem = R.string.voice_sample_blocked
            } catch (_: SpeechEngineException) {
                problem = R.string.voice_sample_failed
            } finally {
                sample.value = SampleState.Idle(problem)
            }
        }
    }

    fun stopSample() {
        sampleJob?.cancel()
    }

    fun delete() {
        stopSample()
        viewModelScope.launch {
            val problem = try {
                container.ownVoice.delete()
                null
            } catch (_: IOException) {
                R.string.voice_error_storage
            }
            recording.value = RecordingState.Idle(problem)
        }
    }
}
