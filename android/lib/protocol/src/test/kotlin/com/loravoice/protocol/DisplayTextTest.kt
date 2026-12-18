package com.loravoice.protocol

import kotlin.test.Test
import kotlin.test.assertEquals

class DisplayTextTest {
    @Test
    fun `control and reordering characters are removed`() {
        assertEquals("ab", DisplayText.clean("a\u0000\u0007\u001B\u009Bb"))
        assertEquals("user txt.exe", DisplayText.clean("user ‮txt.exe‬⁦⁩"))
        assertEquals("one two three", DisplayText.clean("﻿one\ntwo\tthree\u0000\n"))
    }

    @Test
    fun `ordinary text of any language is kept`() {
        val family = "👨‍👩‍👧"
        for (text in listOf("Grüße, 3 < 4!", "今日は晴れ。", "می‌خواهم", family)) {
            assertEquals(text, DisplayText.clean(text))
        }
    }
}
