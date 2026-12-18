package com.loravoice.app.node

import com.loravoice.app.AppContainer
import com.loravoice.app.models.VoiceModel
import com.loravoice.app.node.HostState.Failed.Reason
import com.loravoice.radio.MeshRadio
import com.loravoice.radio.MeshtasticRadio
import com.loravoice.tts.SpeechEngine
import com.loravoice.tts.SpeechEngineException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.mapNotNull
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** The node as the rest of the app sees it. */
sealed interface HostState {
    data object Stopped : HostState

    /** Models are being loaded, which takes several seconds. */
    data object Starting : HostState

    /** @property canSpeak false on a phone that cannot run the speech engine. */
    data class Running(val node: VoiceNode, val radio: MeshRadio, val canSpeak: Boolean) : HostState

    data class Failed(val reason: Reason) : HostState {
        enum class Reason {
            NO_RADIO_CHOSEN,
            MODELS_MISSING,

            /** Most likely there is not enough memory. */
            ENGINE_FAILED,
        }
    }
}

/** Puts a [VoiceNode] together from the parts of the phone and runs it. */
class NodeHost(private val container: AppContainer) {
    /** A node that was stopped needs a moment to let go of the radio and the model. The next one waits for that. */
    private val running = Mutex()
    private val mutableState = MutableStateFlow<HostState>(HostState.Stopped)
    val state: StateFlow<HostState> = mutableState.asStateFlow()

    /**
     * Runs until cancelled, or until it finds that it cannot run, which [state] tells then.
     *
     * @param withMicrophone false if the user did not allow the microphone. Messages can still be typed and heard.
     */
    suspend fun run(withMicrophone: Boolean) = running.withLock {
        mutableState.value = HostState.Starting
        var last: HostState = HostState.Stopped
        try {
            // The main thread confines the state of the node. Everything slow happens elsewhere.
            withContext(Dispatchers.Main.immediate) { last = runParts(withMicrophone) }
        } finally {
            mutableState.value = last
        }
    }

    /** Returns the state to end in. */
    private suspend fun runParts(withMicrophone: Boolean): HostState {
        val settings = container.settings.settings
        var current = settings.first()
        if (current.radio == null) return failed(Reason.NO_RADIO_CHOSEN)
        val voiceModel = container.catalog.voice
        val canSpeak = withContext(Dispatchers.IO) { SpeechEngine.isSupported() }
        if (canSpeak && !container.models.isInstalled(voiceModel)) return failed(Reason.MODELS_MISSING)
        val engine = try {
            if (canSpeak) openEngine(voiceModel) else null
        } catch (_: SpeechEngineException) {
            return failed(Reason.ENGINE_FAILED)
        }
        try {
            coroutineScope {
                val radio = MeshtasticRadio.overBluetooth(this)
                radio.channel = current.channel
                launch {
                    settings.collect {
                        current = it
                        radio.channel = it.channel
                    }
                }
                val node = VoiceNode(
                    radio = radio,
                    ear = if (withMicrophone) ear() else null,
                    mouth = engine?.let { PhoneMouth(it, container.loudspeaker) { current.language } },
                    neutralVoice = voiceModel.neutralVoice,
                    sharedVoice = combine(container.ownVoice.profile, settings) { profile, latest ->
                        SharedVoice(profile, latest.sharing)
                    },
                    clock = container.clock,
                )
                launch { container.isRecordingVoice.collect(node::setPaused) }
                launch { node.run() }
                mutableState.value = HostState.Running(node, radio, canSpeak)
                settings.mapNotNull { it.radio?.address }.distinctUntilChanged().collect(radio::connect)
            }
        } finally {
            // Waits for speech in progress to stop, which must not hold up the main thread.
            withContext(NonCancellable + Dispatchers.IO) { engine?.close() }
        }
        return HostState.Stopped
    }

    private suspend fun openEngine(model: VoiceModel): SpeechEngine = SpeechEngine.open(
        backbone = container.models.fileOf(model, model.backbone),
        decoder = container.models.fileOf(model, model.decoder),
    )

    private fun ear() = PhoneEar(
        models = container.models,
        model = container.settings.settings.map { container.catalog.hearing(it.language) }.distinctUntilChanged(),
        microphone = container.microphone,
        gate = container.gate,
    )

    private fun failed(reason: Reason) = HostState.Failed(reason)
}
