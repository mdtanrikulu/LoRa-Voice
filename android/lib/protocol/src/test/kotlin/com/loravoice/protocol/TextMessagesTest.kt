package com.loravoice.protocol

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class TextMessagesTest {
    private val alphabet = listOf("a", "b", "Z", " ", " ", "\n", ".", "!", "…", "。", "ü", "今", "😀")

    @Test
    fun `random text keeps its content, fits the limit and stays valid`() {
        val random = Random(11)
        repeat(5_000) {
            val text = (0 until random.nextInt(0, 120)).joinToString("") { alphabet.random(random) }
            val limit = random.nextInt(4, 60)
            val messages = TextMessages.split(text, limit)
            assertEquals(text.filterNot { it.isWhitespace() }, messages.joinToString("").filterNot { it == ' ' })
            for (message in messages) {
                val bytes = message.toByteArray()
                assertTrue(bytes.size in 1..limit)
                assertEquals(message, TextMessages.decode(bytes))
                assertEquals(message, message.trim())
                assertEquals(listOf(message), TextMessages.split(message, limit))
            }
        }
    }

    @Test
    fun `unpaired surrogates are refused`() {
        for (text in listOf("\uD83D", "\uDE00", "a\uDE00\uD83Db")) {
            assertFailsWith<IllegalArgumentException> { TextMessages.split(text) }
        }
        assertFailsWith<IllegalArgumentException> { TextMessages.split("abc", limit = 3) }
    }

    @Test
    fun `payloads that are not text are refused`() {
        assertNull(TextMessages.decode(byteArrayOf()))
        assertNull(TextMessages.decode(byteArrayOf(0x68, 0xFF.toByte())))
        assertNull(TextMessages.decode("ü".toByteArray().copyOf(1)))
        assertEquals("grün", TextMessages.decode("grün".toByteArray()))
    }
}
