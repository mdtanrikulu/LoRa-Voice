package com.loravoice.protocol

/** Makes text from the radio safe to show, section 7 of the specification. */
public object DisplayText {
    /**
     * Removes control characters and the invisible ones that reorder a line, which could make a message read
     * differently from what it says. Line breaks and tabs become spaces.
     */
    public fun clean(text: String): String = buildString(text.length) {
        for (char in text) {
            when {
                char == '\n' || char == '\r' || char == '\t' || char == ' ' || char == ' ' -> append(' ')
                char.isISOControl() || char in BIDI_CONTROLS || char == '﻿' -> Unit
                else -> append(char)
            }
        }
    }.trim()

    private val BIDI_CONTROLS: Set<Char> =
        setOf('؜', '‎', '‏') + ('‪'..'‮') + ('⁦'..'⁩')
}
