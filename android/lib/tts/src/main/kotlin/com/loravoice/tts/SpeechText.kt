package com.loravoice.tts

import java.lang.Character.UnicodeScript

/**
 * Prepares text for the speech model.
 *
 * Messages come from the radio and are untrusted. The engine's tokeniser gives a meaning to the private-use characters
 * U+E000 to U+E00A (pronunciation, start and pause markers) and to the tokens `<|endoftext|>` and `<|pad|>`, so
 * neither may reach it from a message.
 */
public class SpeechText(private val numbers: NumberSpeller) {
    private val number: Regex
    private val grouped: Regex

    init {
        val decimal = Regex.escape(numbers.decimalSeparator.toString())
        val grouping = Regex.escape(numbers.groupingSeparator.toString())
        grouped = Regex("""[0-9]{1,3}(?:$grouping[0-9]{3})+(?![0-9])(?:$decimal[0-9]+)?""")
        number = Regex("""(?:(?<![\p{L}\p{N}])[-\u2212])?(?:$grouped|[0-9]+(?:$decimal[0-9]+)?)""")
    }

    /** What to speak for [message], or null if there is nothing to say, as in a message of emoji only. */
    public fun prepare(message: String): String? {
        val text = spellNumbers(readable(message))
        // Spelled numbers go through the filter too: some languages spell them with soft hyphens.
        val clean = readable(text).replace(SPACES, " ").trim()
        return clean.takeIf { it.any(Char::isLetterOrDigit) }
    }

    private fun readable(text: String): String = buildString(text.length) {
        var index = 0
        while (index < text.length) {
            val codePoint = text.codePointAt(index)
            index += Character.charCount(codePoint)
            when {
                // Half of every special token. Nobody misses the sign in speech.
                codePoint == '|'.code -> append(' ')

                codePoint == DEGREE_SIGN -> appendCodePoint(codePoint)

                else -> when (Character.getType(codePoint).toByte()) {
                    Character.PRIVATE_USE, Character.UNASSIGNED, Character.SURROGATE, Character.FORMAT -> Unit

                    Character.CONTROL, Character.LINE_SEPARATOR, Character.PARAGRAPH_SEPARATOR -> append(' ')

                    // Emoji and other pictures, with the characters that select and colour them.
                    Character.OTHER_SYMBOL, Character.MODIFIER_SYMBOL -> append(' ')

                    else -> if (codePoint !in VARIATION_SELECTORS) appendCodePoint(codePoint)
                }
            }
        }
    }

    private fun spellNumbers(text: String): String {
        val withTimes = TIME.replace(text) { match ->
            val (hour, minute) = match.destructured
            "${numbers.spell(
                hour.toLong(),
            )} ${if (minute[0] == '0') digits(minute) else numbers.spell(minute.toLong())}"
        }
        return number.replace(withTimes) { match ->
            val before = withTimes.getOrNull(match.range.first - 1)
            val after = withTimes.getOrNull(match.range.last + 1)
            val words = spellNumber(match.value.trimStart(*MINUS_SIGNS), isNegative = match.value[0] in MINUS_SIGNS)
            (if (before.needsSpace()) " " else "") + words + (if (after.needsSpace()) " " else "")
        }
    }

    private fun spellNumber(value: String, isNegative: Boolean): String {
        val sign = if (isNegative) -1 else 1
        val plain = if (grouped.matches(value)) value.filter { it != numbers.groupingSeparator } else value
        val whole = plain.substringBefore(numbers.decimalSeparator)
        return when {
            // Codes and telephone numbers are read digit by digit.
            (whole.length > 1 && whole[0] == '0') || plain.length > LONGEST_NUMBER -> {
                plain.split(numbers.decimalSeparator).joinToString(", ") { digits(it) }
            }

            numbers.decimalSeparator in plain -> {
                numbers.spell(sign * plain.replace(numbers.decimalSeparator, '.').toDouble())
            }

            else -> {
                numbers.spell(sign * plain.toLong())
            }
        }
    }

    private fun digits(value: String): String = value.map { numbers.spell(it.digitToInt().toLong()) }.joinToString(" ")

    /** Letters next to a number would run into its words, except in scripts written without spaces. */
    private fun Char?.needsSpace(): Boolean =
        this != null && isLetter() && UnicodeScript.of(code) !in SCRIPTS_WITHOUT_SPACES

    private companion object {
        const val DEGREE_SIGN = 0x00B0
        const val LONGEST_NUMBER = 9
        val MINUS_SIGNS = charArrayOf('-', '\u2212')
        val VARIATION_SELECTORS = 0xFE00..0xFE0F
        val SPACES = Regex("""\s+""")
        val TIME = Regex("""(?<![0-9:.,])([01]?[0-9]|2[0-3]):([0-5][0-9])(?![0-9:])""")
        val SCRIPTS_WITHOUT_SPACES = setOf(UnicodeScript.HAN, UnicodeScript.HIRAGANA, UnicodeScript.KATAKANA)
    }
}
