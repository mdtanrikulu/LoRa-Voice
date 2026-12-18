package com.loravoice.app.node

import com.loravoice.app.audio.Loudspeaker
import com.loravoice.app.models.HearingModel
import com.loravoice.app.models.ModelStore
import com.loravoice.protocol.HalfDuplexGate
import com.loravoice.stt.HeardSpeech
import com.loravoice.stt.Listener
import com.loravoice.stt.Microphone
import com.loravoice.stt.MoonshineRecognizer
import com.loravoice.tts.IcuNumberSpeller
import com.loravoice.tts.SpeechEngine
import com.loravoice.tts.SpeechText
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emitAll
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import java.util.Locale
import kotlin.random.Random

/**
 * Recognises speech from the microphone in the language of the settings, and follows when it changes. The model stays
 * loaded while the flow is collected, so that the microphone can go on without a wait.
 *
 * @param onLevel how loud the microphone hears, from 0 to 1. Called from another thread.
 */
class PhoneEar(
    private val models: ModelStore,
    private val model: Flow<HearingModel>,
    private val microphone: Microphone,
    private val gate: HalfDuplexGate,
    private val onLevel: (Float) -> Unit = {},
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
) : Ear {
    @OptIn(ExperimentalCoroutinesApi::class)
    override fun listen(wanted: Flow<Boolean>, onMicrophone: (isOn: Boolean) -> Unit): Flow<HeardSpeech> =
        model.flatMapLatest { model ->
            flow {
                if (!models.isInstalled(model)) throw HearingModelMissingException()
                MoonshineRecognizer.load(models.directoryOf(model), model.sizeClass).use { recognizer ->
                    val listener = Listener(microphone, recognizer, dispatcher, onLevel, gate::isMicrophoneOpen)
                    emitAll(listener.listen(wanted, onMicrophone))
                }
            }.flowOn(dispatcher)
        }
}

/**
 * Speaks with the engine through the loudspeaker.
 *
 * @param onSound called whenever the first sound of something spoken is there, from another thread.
 * @param language ISO 639 code of the language in which numbers are read. The language of a message is not known, and
 *   people on one mesh usually share one, so this is the language of the settings.
 */
class PhoneMouth(
    private val engine: SpeechEngine,
    private val loudspeaker: Loudspeaker,
    private val onSound: () -> Unit = {},
    private val language: () -> String,
) : Mouth {
    private var texts = SpeechText(IcuNumberSpeller(Locale.forLanguageTag(language())))
    private var textsLanguage = language()

    override fun prepare(message: String): String? {
        val current = language()
        if (current != textsLanguage) {
            texts = SpeechText(IcuNumberSpeller(Locale.forLanguageTag(current)))
            textsLanguage = current
        }
        return texts.prepare(message)
    }

    override suspend fun speak(text: String, voice: FloatArray): Boolean = loudspeaker.play { sink ->
        var isFirst = true
        engine.speak(text, voice, seed = Random.nextInt()) { samples ->
            if (isFirst) onSound()
            isFirst = false
            sink.write(samples)
        }
    }
}
