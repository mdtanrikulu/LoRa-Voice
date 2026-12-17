package com.loravoice.protocol

import java.nio.ByteBuffer
import java.nio.CharBuffer
import java.nio.charset.CharacterCodingException

/** The most UTF-8 bytes to send in one text message. Received ones may be longer. */
public const val MAX_TEXT_BYTES: Int = 200

/** Text as it goes over the radio, sections 2.1 and 6 of the specification. */
public object TextMessages {
    /**
     * Splits [text] into messages of at most [limit] UTF-8 bytes. Empty text gives no messages.
     *
     * @throws IllegalArgumentException if [text] has an unpaired surrogate.
     */
    public fun split(text: String, limit: Int = MAX_TEXT_BYTES): List<String> {
        require(limit >= 4) { "a limit below 4 bytes cannot hold every character" }
        require(!text.hasUnpairedSurrogate()) { "the text has an unpaired surrogate" }
        val messages = mutableListOf<String>()
        var rest = text.collapseWhitespace()
        while (rest.isNotEmpty()) {
            val prefix = rest.prefixLength(limit)
            if (prefix == rest.length) {
                messages += rest
                break
            }
            val cut = sentenceCut(rest, prefix, limit) ?: wordCut(rest, prefix) ?: prefix
            messages += rest.substring(0, cut)
            rest = rest.substring(cut).removePrefix(" ")
        }
        return messages
    }

    /** The text of a received payload, or null if it is empty or not valid UTF-8. */
    public fun decode(payload: ByteArray): String? {
        if (payload.isEmpty()) return null
        return try {
            Charsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(payload)).toString()
        } catch (_: CharacterCodingException) {
            null
        }
    }

    private fun sentenceCut(text: String, prefix: Int, limit: Int): Int? {
        val shortest = (limit + 1) / 2
        for (end in prefix downTo 1) {
            val last = text[end - 1]
            val ends = last in WIDE_TERMINATORS || (last in TERMINATORS && text[end] == ' ')
            // Shorter prefixes only have fewer bytes, so the first candidate decides.
            if (ends) return end.takeIf { text.utf8Length(0, end) >= shortest }
        }
        return null
    }

    private fun wordCut(text: String, prefix: Int): Int? {
        if (text[prefix] == ' ') return prefix
        return text.lastIndexOf(' ', prefix - 1).takeIf { it >= 0 }
    }

    private fun String.collapseWhitespace(): String = buildString(length) {
        for (char in this@collapseWhitespace) {
            if (char !in WHITESPACE) {
                append(char)
            } else if (isNotEmpty() && last() != ' ') {
                append(' ')
            }
        }
        if (isNotEmpty() && last() == ' ') setLength(length - 1)
    }

    /** Length in chars of the longest prefix that has at most [limit] UTF-8 bytes and ends between code points. */
    private fun String.prefixLength(limit: Int): Int {
        var bytes = 0
        var index = 0
        while (index < length) {
            val codePoint = codePointAt(index)
            bytes += utf8Size(codePoint)
            if (bytes > limit) break
            index += Character.charCount(codePoint)
        }
        return index
    }

    private fun String.utf8Length(start: Int, end: Int): Int =
        Charsets.UTF_8.newEncoder().encode(CharBuffer.wrap(this, start, end)).remaining()

    private fun utf8Size(codePoint: Int): Int = when {
        codePoint < 0x80 -> 1
        codePoint < 0x800 -> 2
        codePoint < 0x10000 -> 3
        else -> 4
    }

    private fun String.hasUnpairedSurrogate(): Boolean {
        var index = 0
        while (index < length) {
            val codePoint = codePointAt(index)
            if (codePoint in 0xD800..0xDFFF) return true
            index += Character.charCount(codePoint)
        }
        return false
    }

    private const val WIDE_TERMINATORS = "。！？"
    private const val TERMINATORS = ".!?…"
    private val WHITESPACE =
        ('\u0009'..'\u000D').toSet() + setOf(' ', '\u0085', ' ', ' ', ' ', '　')
}
