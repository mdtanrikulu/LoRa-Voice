package com.loravoice.app.audio

import android.media.AudioManager
import com.loravoice.app.audio.PhoneAudioFocus.Companion.endsSpeech
import org.junit.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class PhoneAudioTest {
    @Test
    fun `calls and other speakers stop speech, the sound of a notification does not`() {
        assertTrue(endsSpeech(AudioManager.AUDIOFOCUS_LOSS))
        assertTrue(endsSpeech(AudioManager.AUDIOFOCUS_LOSS_TRANSIENT))
        assertFalse(endsSpeech(AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK))
        assertFalse(endsSpeech(AudioManager.AUDIOFOCUS_GAIN))
    }
}
