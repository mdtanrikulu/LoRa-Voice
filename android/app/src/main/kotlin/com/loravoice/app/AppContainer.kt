package com.loravoice.app

import android.content.Context
import android.media.AudioManager
import android.os.SystemClock
import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import com.loravoice.app.audio.Loudspeaker
import com.loravoice.app.audio.PhoneAudioFocus
import com.loravoice.app.audio.PhoneAudioOutput
import com.loravoice.app.models.ModelCatalog
import com.loravoice.app.models.ModelInstaller
import com.loravoice.app.models.ModelStore
import com.loravoice.app.node.NodeHost
import com.loravoice.app.settings.SettingsStore
import com.loravoice.app.voice.OwnVoice
import com.loravoice.app.voice.VoiceRecorder
import com.loravoice.protocol.HalfDuplexGate
import com.loravoice.radio.BleRadioScanner
import com.loravoice.radio.RadioScanner
import com.loravoice.stt.Microphone
import com.loravoice.stt.PhoneMicrophone
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow

/** The parts of the app that live as long as its process. */
class AppContainer(context: Context) {
    // Neither models nor the voice profile belong into a backup. See also res/xml/data_extraction_rules.xml.
    private val privateFiles = context.noBackupFilesDir

    /** Goes on while the phone sleeps, as section 4.1 of the specification asks. */
    val clock: () -> Long = SystemClock::elapsedRealtime

    val settings = SettingsStore(
        PreferenceDataStoreFactory.create { privateFiles.resolve("settings.preferences_pb") },
    )
    val catalog: ModelCatalog by lazy { ModelCatalog.read(context.assets) }
    val models = ModelStore(privateFiles.resolve("models"))
    val installer = ModelInstaller(models)
    val ownVoice = OwnVoice(privateFiles.resolve("own-voice.profile"))

    val scanner: RadioScanner = BleRadioScanner
    val microphone: Microphone = PhoneMicrophone
    val gate = HalfDuplexGate(clock = clock)
    val loudspeaker = Loudspeaker(
        output = PhoneAudioOutput,
        focus = PhoneAudioFocus(context.getSystemService(AudioManager::class.java)),
        gate = gate,
        dispatcher = Dispatchers.IO,
    )

    /** How loud the microphone of the node hears right now, from 0 to 1. Zero while it is off. */
    val microphoneLevel = MutableStateFlow(0f)

    /** While true, the microphone belongs to the voice recording and not to the node. */
    val isRecordingVoice = MutableStateFlow(false)
    val recorder = VoiceRecorder(microphone, isOpen = gate::isMicrophoneOpen)

    val host = NodeHost(this)
}
