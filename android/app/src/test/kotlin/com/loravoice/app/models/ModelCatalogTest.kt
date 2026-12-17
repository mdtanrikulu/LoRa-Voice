package com.loravoice.app.models

import com.loravoice.protocol.VoiceModels
import org.junit.Test
import java.io.File
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Reads the files that are built into the app. */
class ModelCatalogTest {
    private val catalog = ModelCatalog.parse(
        voiceModels = File(System.getProperty("loravoice.core"), "models.json").readText(),
        hearingModels = File("src/main/assets/hearing-models.json").readText(),
    )

    @Test
    fun `the voice model has all parts and a usable neutral voice`() {
        val voice = catalog.voice
        assertEquals(VoiceModels.ZONOS3_MINI, voice.neutralVoice.modelId)
        assertEquals(3, setOf(voice.backbone, voice.decoder, voice.speakerEncoder).size)
    }

    @Test
    fun `every language has one model, and English is the default`() {
        val languages = catalog.hearing.map { it.language }
        assertEquals(languages.distinct(), languages)
        assertEquals("en", catalog.hearing("xx").language)
        assertEquals("de", catalog.hearing("de").language)
        assertEquals(catalog.hearing.size + 1, (catalog.hearing + catalog.voice).distinctBy { it.name }.size)
    }

    @Test
    fun `every file can be verified and is fetched over HTTPS`() {
        for (file in (catalog.hearing + catalog.voice).flatMap { it.files }) {
            assertTrue(file.url.startsWith("https://"), file.url)
            assertTrue(file.sha256.matches(Regex("[0-9a-f]{64}")), file.name)
            assertTrue(file.size > 0 && '/' !in file.name && !file.name.startsWith("."), file.name)
        }
    }
}
