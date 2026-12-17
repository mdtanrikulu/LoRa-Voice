package com.loravoice.app.voice

import com.loravoice.app.node.testVoice
import kotlinx.coroutines.runBlocking
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull

class OwnVoiceTest {
    @get:Rule
    val folder = TemporaryFolder()

    private val file by lazy { folder.root.resolve("own-voice.profile") }

    @Test
    fun `stores the packet and nothing else`() = runBlocking {
        val voice = OwnVoice(file)
        voice.load()
        assertNull(voice.profile.value)
        voice.save(testVoice(1))
        voice.save(testVoice(2))
        assertEquals(listOf(file.name), folder.root.list()?.toList())
        assertEquals(112, file.length())
        assertContentEquals(testVoice(2).toByteArray(), file.readBytes())

        val later = OwnVoice(file)
        later.load()
        assertEquals(testVoice(2).id, later.profile.value?.id)
    }

    @Test
    fun `deletes the profile`() = runBlocking {
        val voice = OwnVoice(file)
        voice.save(testVoice(1))
        voice.delete()
        assertNull(voice.profile.value)
        assertFalse(file.exists())
        voice.delete()
    }

    @Test
    fun `a damaged file counts as no voice`() = runBlocking {
        file.writeBytes(testVoice(1).toByteArray().also { it[50]++ })
        val voice = OwnVoice(file)
        voice.load()
        assertNull(voice.profile.value)
    }
}
