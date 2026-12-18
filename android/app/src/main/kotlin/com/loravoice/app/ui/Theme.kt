package com.loravoice.app.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.ExperimentalTextApi
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import com.loravoice.app.R
import com.loravoice.protocol.NodeId

/** The colours of LoRa-Voice that do not depend on day and night. They are the ones of the website. */
object Brand {
    val Sun = Color(0xFFFFCF33)
    val Ink = Color(0xFF0B2B33)
    val Teal = Color(0xFF2F8F83)
    val Green = Color(0xFF16806F)
    val Lamp = Color(0xFF2CC48A)
    val Signal = Color(0xFFFF6A55)
    val Grey = Color(0xFFA9B9BC)

    /** For surfaces that are dark by day as well, such as the recording of a voice. */
    val OnDark = Color(0xFFF2F8F7)
    val QuietOnDark = Color(0xFFB4CACC)
    val SoftOnDark = Color(0xFFD5E3E4)
    val LineOnDark = Color(0xFF35606A)
    val Hollow = Color(0xFF06222A)
    val ChosenOnDark = Color(0xFF24504A)
    val Mint = Color(0xFF8FD4CB)

    private val voices = listOf(
        Color(0xFFA478FF),
        Color(0xFFFF6A55),
        Color(0xFF37A9F5),
        Color(0xFF2CC48A),
        Color(0xFFFF9D2E),
        Color(0xFFFF74C3),
    )

    /** The colour that stands for a node. It says nothing about who that is: several nodes share each colour. */
    fun colorOf(node: NodeId): Color = voices[(node.raw.toLong() and 0xFFFFFFFFL).mod(voices.size.toLong()).toInt()]
}

/** The colours that follow day and night. */
@Immutable
data class Palette(
    val isDark: Boolean,
    /** The sky of the scenes, and what is written on it. */
    val sky: Color,
    val onSky: Color,
    val disc: Color,
    val far: Color,
    val farLight: Color,
    val mid: Color,
    val near: Color,
    /** The dark surface, with [Brand.OnDark] on it. */
    val deep: Color,
    val ground: Color,
    val soft: Color,
    val ink: Color,
    val quiet: Color,
    val line: Color,
    /** Bubbles and pills on the sky. */
    val card: Color,
    /** The most important button, and what is written on it. */
    val main: Color,
    val onMain: Color,
    val activeStep: Color,
    val track: Color,
    val good: Color,
    val bad: Color,
    val shadow: Color,
)

private val Day = Palette(
    isDark = false,
    sky = Brand.Sun,
    onSky = Brand.Ink,
    disc = Color(0xFFFFDF78),
    far = Color(0xFFF3AD2E),
    farLight = Color(0xFFF9C04A),
    mid = Brand.Teal,
    near = Color(0xFF14595C),
    deep = Color(0xFF0B3A42),
    ground = Color.White,
    soft = Color(0xFFFFF6D9),
    ink = Brand.Ink,
    quiet = Color(0xFF48636A),
    line = Color(0xFFCFDADB),
    card = Color.White,
    main = Brand.Ink,
    onMain = Color.White,
    activeStep = Color(0xFFF0A800),
    track = Color(0xFFE3ECEC),
    good = Color(0xFF0F6456),
    bad = Color(0xFFA3180C),
    shadow = Color(0x440B2B33),
)

private val Night = Palette(
    isDark = true,
    sky = Color(0xFF0E3540),
    onSky = Color(0xFFFFF4CF),
    disc = Color(0xFF174A55),
    far = Color(0xFF15505A),
    farLight = Color(0xFF1B5F69),
    mid = Color(0xFF124650),
    near = Color(0xFF0C3740),
    deep = Color(0xFF08303A),
    ground = Color(0xFF051D23),
    soft = Color(0xFF0A2B33),
    ink = Color(0xFFEAF4F2),
    quiet = Color(0xFFA5BDC0),
    line = Color(0xFF23474F),
    card = Color(0xFF0A2B33),
    main = Brand.Sun,
    onMain = Brand.Ink,
    activeStep = Brand.Sun,
    track = Color(0xFF23474F),
    good = Color(0xFF7FD8C6),
    bad = Color(0xFFFFB3A8),
    shadow = Color(0x66000000),
)

private val LocalPalette = staticCompositionLocalOf { Day }

/** The colours of the theme. */
val palette: Palette
    @Composable
    @ReadOnlyComposable
    get() = LocalPalette.current

@OptIn(ExperimentalTextApi::class)
private fun weights(font: Int, vararg weights: Int) = FontFamily(
    weights.map { Font(font, FontWeight(it), variationSettings = FontVariation.Settings(FontVariation.weight(it))) },
)

/** One file holds every weight. */
val Overpass = weights(R.font.overpass, 400, 500, 600, 700, 800, 850)

/** For bytes and seconds. */
val OverpassMono = weights(R.font.overpass_mono, 500, 700)

/** The few kinds of text. Sizes are in sp, so they follow the font size the user chose for the phone. */
object Type {
    private val base = TextStyle(
        fontFamily = Overpass,
        fontWeight = FontWeight(400),
        fontSize = 16.sp,
        lineHeight = 22.sp,
    )

    val body = base
    val small = base.copy(fontSize = 14.sp, lineHeight = 19.sp)
    val label = base.copy(fontWeight = FontWeight(800), lineHeight = 20.sp)
    val button = base.copy(fontWeight = FontWeight(700), fontSize = 17.sp, lineHeight = 22.sp)
    val hero = base.copy(
        fontWeight = FontWeight(850),
        fontSize = 36.sp,
        lineHeight = 38.sp,
        letterSpacing = (-0.022).em,
    )
    val title = base.copy(
        fontWeight = FontWeight(850),
        fontSize = 30.sp,
        lineHeight = 33.sp,
        letterSpacing = (-0.02).em,
    )
    val heading = base.copy(fontWeight = FontWeight(850), fontSize = 20.sp, lineHeight = 24.sp)
    val mono = TextStyle(fontFamily = OverpassMono, fontWeight = FontWeight(700), fontSize = 13.sp, lineHeight = 18.sp)
}

private val Material = Typography().let {
    Typography(
        displayLarge = it.displayLarge.copy(fontFamily = Overpass),
        displayMedium = it.displayMedium.copy(fontFamily = Overpass),
        displaySmall = it.displaySmall.copy(fontFamily = Overpass),
        headlineLarge = it.headlineLarge.copy(fontFamily = Overpass),
        headlineMedium = it.headlineMedium.copy(fontFamily = Overpass),
        headlineSmall = it.headlineSmall.copy(fontFamily = Overpass),
        titleLarge = Type.heading,
        titleMedium = Type.label.copy(fontSize = 17.sp),
        titleSmall = Type.label.copy(fontSize = 14.sp),
        bodyLarge = Type.body,
        bodyMedium = Type.body,
        bodySmall = Type.small,
        labelLarge = Type.button.copy(fontSize = 15.sp),
        labelMedium = Type.small.copy(fontWeight = FontWeight(700)),
        labelSmall = Type.small.copy(fontWeight = FontWeight(700), fontSize = 12.sp),
    )
}

/**
 * The look of the website. The colours of the phone's wallpaper are not used: the brand is part of how the app
 * explains itself, with a sun for the air and dark water for what stays on the phone.
 */
@Composable
fun LoRaVoiceTheme(isDark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    val colors = if (isDark) Night else Day
    val scheme = if (isDark) {
        darkColorScheme(
            primary = Brand.Sun,
            onPrimary = Brand.Ink,
            primaryContainer = colors.disc,
            onPrimaryContainer = colors.onSky,
            secondary = Brand.Mint,
            onSecondary = Brand.Ink,
            secondaryContainer = colors.line,
            onSecondaryContainer = colors.ink,
            tertiary = Brand.Mint,
            onTertiary = Brand.Ink,
            background = colors.ground,
            onBackground = colors.ink,
            surface = colors.ground,
            onSurface = colors.ink,
            surfaceVariant = colors.soft,
            onSurfaceVariant = colors.quiet,
            surfaceContainerLowest = colors.ground,
            surfaceContainerLow = colors.soft,
            surfaceContainer = colors.soft,
            surfaceContainerHigh = colors.soft,
            surfaceContainerHighest = colors.line,
            outline = Color(0xFF6C8A90),
            outlineVariant = colors.line,
            error = colors.bad,
            onError = Color(0xFF5A0D05),
        )
    } else {
        lightColorScheme(
            primary = Brand.Ink,
            onPrimary = Color.White,
            primaryContainer = colors.soft,
            onPrimaryContainer = Brand.Ink,
            secondary = Brand.Green,
            onSecondary = Color.White,
            secondaryContainer = colors.soft,
            onSecondaryContainer = Brand.Ink,
            tertiary = colors.near,
            onTertiary = Color.White,
            background = colors.ground,
            onBackground = colors.ink,
            surface = colors.ground,
            onSurface = colors.ink,
            surfaceVariant = colors.track,
            onSurfaceVariant = colors.quiet,
            surfaceContainerLowest = Color.White,
            surfaceContainerLow = Color.White,
            surfaceContainer = Color.White,
            surfaceContainerHigh = Color.White,
            surfaceContainerHighest = colors.track,
            outline = Color(0xFF6F8B91),
            outlineVariant = colors.line,
            error = colors.bad,
            onError = Color.White,
        )
    }
    CompositionLocalProvider(LocalPalette provides colors) {
        MaterialTheme(colorScheme = scheme, typography = Material, content = content)
    }
}
