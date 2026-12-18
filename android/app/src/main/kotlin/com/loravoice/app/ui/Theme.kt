package com.loravoice.app.ui

import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext

private val Light = lightColorScheme(
    primary = Color(0xFF0F4C5C),
    onPrimary = Color.White,
    primaryContainer = Color(0xFFC4E9F3),
    onPrimaryContainer = Color(0xFF00202A),
    secondary = Color(0xFF4A626A),
    tertiary = Color(0xFF5A5C7E),
)

private val Dark = darkColorScheme(
    primary = Color(0xFF8AD1E6),
    onPrimary = Color(0xFF003642),
    primaryContainer = Color(0xFF0F4C5C),
    onPrimaryContainer = Color(0xFFC4E9F3),
    secondary = Color(0xFFB1CBD4),
    tertiary = Color(0xFFC3C3EB),
)

@Composable
fun LoRaVoiceTheme(content: @Composable () -> Unit) {
    val isDark = isSystemInDarkTheme()
    val context = LocalContext.current
    val colors = when {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> {
            if (isDark) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
        }

        isDark -> {
            Dark
        }

        else -> {
            Light
        }
    }
    MaterialTheme(colorScheme = colors, content = content)
}
