package com.loravoice.stt

import ai.moonshine.voice.JNI
import ai.moonshine.voice.Transcriber
import ai.moonshine.voice.TranscriberOption
import ai.moonshine.voice.TranscriptEvent
import java.io.File
import java.io.IOException

/** The sizes of Moonshine's streaming models. [code] is the library's name for them. */
public enum class MoonshineSize(internal val code: Int) {
    TINY(JNI.MOONSHINE_MODEL_ARCH_TINY_STREAMING),
    SMALL(JNI.MOONSHINE_MODEL_ARCH_SMALL_STREAMING),
    MEDIUM(JNI.MOONSHINE_MODEL_ARCH_MEDIUM_STREAMING),
}

/** Speech recognition with a Moonshine streaming model. Works offline. */
public class MoonshineRecognizer private constructor(
    private val transcriber: Transcriber,
) : SpeechRecognizer {
    private val heard = mutableListOf<HeardSpeech>()
    private var isStreaming = false
    private var isClosed = false

    init {
        transcriber.addListener { event ->
            when (event) {
                is TranscriptEvent.LineCompleted -> {
                    report(event.line.text, HeardSpeech::Final)
                }

                is TranscriptEvent.LineTextChanged -> {
                    if (!event.line.isComplete) report(event.line.text, HeardSpeech::Partial)
                }
            }
        }
    }

    @Synchronized
    override fun add(samples: FloatArray): List<HeardSpeech> {
        check(!isClosed) { "the recogniser is closed" }
        if (!isStreaming) {
            transcriber.start()
            isStreaming = true
        }
        transcriber.addAudio(samples, Microphone.SAMPLE_RATE)
        return collect()
    }

    @Synchronized
    override fun finish(): List<HeardSpeech> {
        check(!isClosed) { "the recogniser is closed" }
        if (isStreaming) {
            transcriber.stop()
            isStreaming = false
        }
        return collect()
    }

    @Synchronized
    override fun close() {
        if (!isClosed) transcriber.close()
        isClosed = true
    }

    private fun report(text: String?, kind: (String) -> HeardSpeech) {
        text?.trim()?.takeIf { it.isNotEmpty() }?.let { heard += kind(it) }
    }

    private fun collect(): List<HeardSpeech> = heard.toList().also { heard.clear() }

    public companion object {
        /**
         * Loads the model files in [directory]. Takes a while.
         *
         * @throws IOException if the files are missing, damaged or of another size than [size].
         */
        public fun load(
            directory: File,
            size: MoonshineSize,
        ): SpeechRecognizer {
            // The library would otherwise return the audio of every utterance with its text, and keep both.
            val transcriber = Transcriber(listOf(TranscriberOption("return_audio_data", "false")))
            try {
                transcriber.loadFromFiles(directory.path, size.code)
            } catch (e: RuntimeException) {
                transcriber.close()
                throw IOException("the speech recognition model cannot be loaded", e)
            }
            // Starting Moonshine's stream again clears its transcript.
            return RenewingRecognizer(MoonshineRecognizer(transcriber))
        }
    }
}
