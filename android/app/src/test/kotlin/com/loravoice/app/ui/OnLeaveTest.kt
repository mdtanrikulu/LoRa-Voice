package com.loravoice.app.ui

import android.app.Application
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import kotlin.test.assertEquals

@RunWith(RobolectricTestRunner::class)
// The newest level that Robolectric can run on JDK 17, and no need for the parts of the real app.
@Config(sdk = [35], application = Application::class)
class OnLeaveTest {
    class Screen : ComponentActivity() {
        override fun onStart() {
            super.onStart()
            setContent { OnLeave { left++ } }
        }
    }

    @Test
    fun `rotating the phone is not leaving`() {
        left = 0
        val screen = Robolectric.buildActivity(Screen::class.java).setup()
        screen.recreate()
        assertEquals(0, left)
        screen.pause().stop()
        assertEquals(1, left)
    }

    private companion object {
        var left = 0
    }
}
