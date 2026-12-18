package com.loravoice.app.models

import android.content.res.AssetManager
import com.loravoice.protocol.ControlPacket
import com.loravoice.protocol.VoiceModels
import com.loravoice.protocol.VoiceProfile
import com.loravoice.stt.MoonshineSize
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** A file that has to be exactly this one. */
@Serializable
data class ModelFile(
    val name: String,
    val url: String,
    val size: Long,
    val sha256: String,
    val role: String? = null,
)

/** A set of files that work together. [name] is also the name of their directory. */
sealed interface Model {
    val name: String
    val files: List<ModelFile>
    val size: Long get() = files.sumOf { it.size }
}

/** An entry of `core/models.json`. */
@Serializable
data class VoiceModel(
    val id: Int,
    override val name: String,
    override val files: List<ModelFile>,
    @SerialName("neutral_voice") private val neutral: NeutralVoice,
) : Model {
    @Serializable
    data class NeutralVoice(
        @SerialName("packet_hex") val packetHex: String,
    )

    /** The voice for everyone whose own voice is not known. */
    val neutralVoice: VoiceProfile
        get() = checkNotNull(ControlPacket.parse(neutral.packetHex.hexToByteArray()) as? VoiceProfile)

    val backbone: ModelFile get() = file("backbone")
    val decoder: ModelFile get() = file("decoder")
    val speakerEncoder: ModelFile get() = file("speaker-encoder")

    private fun file(role: String): ModelFile = files.single { it.role == role }
}

/** A speech recognition model. [language] is an ISO 639 code. */
@Serializable
data class HearingModel(
    val language: String,
    override val name: String,
    @SerialName("size_class") val sizeClass: MoonshineSize,
    override val files: List<ModelFile>,
) : Model

/** The models that this version of the app works with. */
class ModelCatalog(val voice: VoiceModel, val hearing: List<HearingModel>) {
    /** The model for [language], or the first one if the language is not supported. */
    fun hearing(language: String): HearingModel = hearing.find { it.language == language } ?: hearing.first()

    companion object {
        private val json = Json { ignoreUnknownKeys = true }

        @Serializable
        private data class Registry(val models: List<VoiceModel>)

        fun read(assets: AssetManager): ModelCatalog = parse(
            // Generated from core/models.json at build time.
            voiceModels = assets.open("models.json").bufferedReader().use { it.readText() },
            hearingModels = assets.open("hearing-models.json").bufferedReader().use { it.readText() },
        )

        fun parse(voiceModels: String, hearingModels: String): ModelCatalog = ModelCatalog(
            voice = json.decodeFromString<Registry>(voiceModels).models.single { it.id == VoiceModels.ZONOS3_MINI },
            hearing = json.decodeFromString<List<HearingModel>>(hearingModels),
        )
    }
}
