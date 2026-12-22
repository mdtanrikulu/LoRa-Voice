package com.loravoice.app.ui.setup

import org.junit.Test
import kotlin.test.assertEquals

class RadioListTest {
    @Test
    fun `signal strength is shown in four steps`() {
        assertEquals(0, signalStrength(null))
        assertEquals(4, signalStrength(-40))
        assertEquals(4, signalStrength(-65))
        assertEquals(3, signalStrength(-66))
        assertEquals(3, signalStrength(-75))
        assertEquals(2, signalStrength(-85))
        assertEquals(1, signalStrength(-86))
        assertEquals(1, signalStrength(-120))
    }

    @Test
    fun `a radio is told apart by the end of its address`() {
        // Meshtastic names a radio after the same four digits, which are also on its label.
        assertEquals("1f5a", shortAddress("C4:4F:33:6A:1F:5A"))
        assertEquals("1f5a", shortAddress("c44f336a1f5a"))
        assertEquals("5a", shortAddress("5A"))
        assertEquals("", shortAddress(""))
    }
}
