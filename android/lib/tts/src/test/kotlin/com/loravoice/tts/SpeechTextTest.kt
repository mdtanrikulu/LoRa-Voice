package com.loravoice.tts

import com.ibm.icu.text.DecimalFormatSymbols
import com.ibm.icu.text.MessageFormat
import java.util.Locale
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull

class SpeechTextTest {
    /** ICU4J is the library that Android's own number rules come from. */
    private class Icu4jSpeller(locale: Locale) : NumberSpeller {
        private val format = MessageFormat("{0,spellout}", locale)
        private val symbols = DecimalFormatSymbols.getInstance(locale)
        override val decimalSeparator get() = symbols.decimalSeparator
        override val groupingSeparator get() = symbols.groupingSeparator

        override fun spell(number: Long): String = format.format(arrayOf<Any>(number))

        override fun spell(number: Double): String = format.format(arrayOf<Any>(number))
    }

    private val english = SpeechText(Icu4jSpeller(Locale.ENGLISH))

    @Test
    fun `engine markup in a message has no effect`() {
        assertEquals("stop now", english.prepare("stopa now".replace("a", "")))
        assertEquals("hi < endoftext > there", english.prepare("hi <|endoftext|> there"))
        assertEquals("< pad >", english.prepare("<|​pad|\u0000>"))
        assertEquals("a < < pad > >", english.prepare("a <|<|pad|>|>"))
    }

    @Test
    fun `no random mixture of markup survives`() {
        val random = Random(3)
        val parts = listOf("<", "|", ">", "endoftext", "pad", "", "", "", "​", "\u0000", " ", "7", "􏿽")
        repeat(20_000) {
            val text =
                english.prepare((0..random.nextInt(12)).joinToString("") { parts.random(random) }) ?: return@repeat
            assertFalse(text.contains("<|") || text.contains("|>"), text)
            assertFalse(text.any { it in ''..'' || it.isISOControl() || it.isSurrogate() }, text)
        }
    }

    @Test
    fun `control and invisible characters are removed`() {
        assertEquals("one two", english.prepare("\u0007one\n\r\ttwo\u0000‮"))
        assertEquals("café", english.prepare("café‎"))
    }

    @Test
    fun `there is nothing to say without letters or digits`() {
        for (text in listOf("", "   ", "👍🏽", "...", "", "\uD83D")) {
            assertNull(english.prepare(text), text)
        }
        assertEquals("nice", english.prepare("nice 👍️"))
    }

    @Test
    fun `numbers are spelled out`() {
        val spoken = mapOf(
            "Meet at 14:30." to "Meet at fourteen thirty.",
            "at 9:05" to "at nine zero five",
            "3 of 21" to "three of twenty-one",
            "1,250 m" to "one thousand two hundred fifty m",
            "3.14" to "three point one four",
            "It is -5 outside" to "It is minus five outside",
            "−2.5" to "minus two point five",
            "room 007" to "room zero zero seven",
            "call 4915112345678" to "call four nine one five one one two three four five six seven eight",
            "grid B2" to "grid B two",
            "10-12" to "ten-twelve",
            "1234,567" to "one thousand two hundred thirty-four,five hundred sixty-seven",
            "v1.2.3" to "v one point two.three",
            "5, 6" to "five, six",
            "20°" to "twenty°",
        )
        for ((text, expected) in spoken) assertEquals(expected, english.prepare(text), text)
    }

    @Test
    fun `numbers follow the language`() {
        val german = SpeechText(Icu4jSpeller(Locale.GERMAN))
        assertEquals("einundzwanzig Meter", german.prepare("21 Meter"))
        assertEquals("drei Komma fünf", german.prepare("3,5"))
        assertEquals("eintausendzweihundert", german.prepare("1.200"))
        val japanese = SpeechText(Icu4jSpeller(Locale.JAPANESE))
        assertEquals("三人", japanese.prepare("3人"))
    }

    @Test
    fun `any digits are handled`() {
        val random = Random(5)
        repeat(20_000) {
            val text = (0..random.nextInt(14)).joinToString("") { "0123456789.,:- a".random(random).toString() }
            assertFalse(english.prepare(text).orEmpty().any { it in '0'..'9' }, text)
        }
    }
}
