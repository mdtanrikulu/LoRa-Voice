package com.loravoice.tts

import android.icu.text.DecimalFormatSymbols
import android.icu.text.MessageFormat
import java.util.Locale

/** Writes numbers as words of one language. The speech model reads words far more reliably than digits. */
public interface NumberSpeller {
    /** The sign between the whole and the fractional part, such as `.` in English and `,` in German. */
    public val decimalSeparator: Char

    /** The sign between groups of three digits. */
    public val groupingSeparator: Char

    public fun spell(number: Long): String

    public fun spell(number: Double): String
}

/** Uses the number rules that are part of Android. */
public class IcuNumberSpeller(locale: Locale) : NumberSpeller {
    // The rules themselves are not public on Android, but a message may ask for them.
    private val format = MessageFormat("{0,spellout}", locale)
    private val symbols = DecimalFormatSymbols.getInstance(locale)

    override val decimalSeparator: Char get() = symbols.decimalSeparator

    override val groupingSeparator: Char get() = symbols.groupingSeparator

    override fun spell(number: Long): String = format.format(arrayOf<Any>(number))

    override fun spell(number: Double): String = format.format(arrayOf<Any>(number))
}
