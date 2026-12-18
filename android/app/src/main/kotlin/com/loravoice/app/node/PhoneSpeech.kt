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

/** Recognises speech from the microphone in the language of the settings, and follows when it changes. */
class PhoneEar(
    private val models: ModelStore,
    private val model: Flow<HearingModel>,
    private val microphone: Microphone,
    private val gate: HalfDuplexGate,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
) : Ear {
    @OptIn(ExperimentalCoroutinesApi::class)
    override fun listen(onStarted: () -> Unit): Flow<HeardSpeech> = model.flatMapLatest { model ->
        flow {
            if (!models.isInstalled(model)) throw HearingModelMissingException()
            MoonshineRecognizer.load(models.directoryOf(model), model.sizeClass).use { recognizer ->
                emitAll(Listener(microphone, recognizer, dispatcher, gate::isMicrophoneOpen).listen(onStarted))
            }
        }.flowOn(dispatcher)
    }
}

/**
 * Speaks with the engine through the loudspeaker.
 *
 * @param language ISO 639 code of the language in which numbers are read. The language of a message is not known, and
 *   people on one mesh usually share one, so this is the language of the settings.
 */
class PhoneMouth(
    private val engine: SpeechEngine,
    private val loudspeaker: Loudspeaker,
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
        engine.speak(text, voice, seed = Random.nextInt(), sink = sink)
    }
}
