package com.loravoice.app.ui

import android.provider.Settings
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.Composable
import androidx.compose.runtime.State
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.graphics.vector.PathParser
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

// The pictures of the website, drawn here from the same numbers. They say nothing to a screen reader: what they show
// is always written next to them.

private fun path(data: String): Path = PathParser().parsePathString(data).toPath()

/** Whether the user asked Android to do without animations. Then nothing here moves. */
@Composable
fun animationsAreOn(): Boolean {
    val resolver = LocalContext.current.contentResolver
    return remember(resolver) { Settings.Global.getFloat(resolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) != 0f }
}

/** Goes from 0 to 1 again and again, or stays at [still] without animations. */
@Composable
fun loop(millis: Int, still: Float = 0f): State<Float> {
    if (!animationsAreOn()) return remember(still) { mutableFloatStateOf(still) }
    val turns = infiniteRepeatable<Float>(tween(millis, easing = LinearEasing), RepeatMode.Restart)
    return rememberInfiniteTransition(label = "loop").animateFloat(0f, 1f, turns, label = "loop")
}

/** The mark: five bars on a square with round corners. */
@Composable
fun Mark(size: Dp, modifier: Modifier = Modifier, back: Color = Brand.Ink, bars: Color = Brand.Sun) {
    Canvas(modifier.size(size)) {
        val unit = this.size.width / 32f
        drawRoundRect(back, cornerRadius = CornerRadius(7 * unit))
        // Where each bar stands, and from where to where it goes.
        val strokes = listOf(6 to 13..19, 11 to 8..24, 16 to 11..21, 21 to 6..26, 26 to 13..19)
        for ((x, reach) in strokes) {
            drawLine(
                bars,
                Offset(x * unit, reach.first * unit),
                Offset(x * unit, reach.last * unit),
                3 * unit,
                StrokeCap.Round,
            )
        }
    }
}

private class HillPaths(far: String, light: String?, mid: String, near: String?) {
    val far = path(far)
    val light = light?.let(::path)
    val mid = path(mid)
    val near = near?.let(::path)
}

private fun DrawScope.hills(paths: HillPaths, colors: Palette) {
    drawPath(paths.far, colors.far)
    paths.light?.let { drawPath(it, colors.farLight) }
    drawPath(paths.mid, colors.mid)
    paths.near?.let { drawPath(it, colors.near) }
}

/** The hills behind the talk button, stretched over the size it is given. Drawn for 390 by 330. */
@Composable
fun Hills(modifier: Modifier = Modifier) {
    val colors = palette
    val paths = remember {
        HillPaths(
            far = "M0 96 60 52 104 80 170 20 232 84 292 46 340 86 390 60V330H0Z",
            light = "M170 20 232 84 196 70 182 50Z",
            mid = "M0 138C60 100 120 104 190 142S320 176 390 128V330H0Z",
            near = "M0 176C70 146 140 158 205 198S330 214 390 176V330H0Z",
        )
    }
    Canvas(modifier) {
        withTransform({ scale(size.width / 390f, size.height / 330f, Offset.Zero) }) { hills(paths, colors) }
    }
}

/** The picture of the welcome takes at most this share of the height it is given. */
const val WELCOME_SCENE_SHARE = 0.55f

/**
 * Two radios on the hills with a dotted line between them, under the sun. Drawn for 390 by 400, at the bottom of the
 * size it is given and as wide as it. On a wide screen the hills are stretched, and the things on them are not.
 */
@Composable
fun WelcomeScene(modifier: Modifier = Modifier) {
    val colors = palette
    val paths = remember {
        HillPaths(
            far = "M0 206 62 160 104 190 170 128 232 194 292 154 340 196 390 170V400H0Z",
            light = "M170 128 232 194 196 180 182 160Z",
            mid = "M0 248C60 210 120 214 190 252S320 286 390 238V400H0Z",
            near = "M0 286C70 256 140 268 205 308S330 324 390 286V400H0Z",
        )
    }
    val arc = remember { path("M62 176C140 70 250 70 332 150") }
    Canvas(modifier) {
        val wide = size.width / 390f
        val unit = minOf(wide, size.height * WELCOME_SCENE_SHARE / 400f)
        val top = size.height - 400f * unit
        val place = { x: Float, y: Float -> Offset(x * wide, top + y * unit) }
        drawCircle(colors.disc, 66f * unit, place(286f, 120f))
        withTransform({
            translate(top = top)
            scale(wide, unit, Offset.Zero)
        }) {
            val dots = PathEffect.dashPathEffect(floatArrayOf(2f, 10f))
            drawPath(arc, Color.White, style = Stroke(3f, cap = StrokeCap.Round, pathEffect = dots))
            drawPath(paths.far, colors.far)
            paths.light?.let { drawPath(it, colors.farLight) }
        }
        for (foot in listOf(place(62f, 168f), place(332f, 146f))) {
            drawLine(Brand.Ink, foot, foot - Offset(0f, 34f * unit), 5f * unit, StrokeCap.Round)
            val corner = foot - Offset(9f * unit, 6f * unit)
            drawRoundRect(Brand.Ink, corner, Size(18f * unit, 30f * unit), CornerRadius(4f * unit))
        }
        withTransform({
            translate(top = top)
            scale(wide, unit, Offset.Zero)
        }) {
            drawPath(paths.mid, colors.mid)
            paths.near?.let { drawPath(it, colors.near) }
        }
    }
}

/**
 * A radio in front of the hills. One unit of the drawing is one dp, and its ground is the bottom of the size it is
 * given. While [isSearching], rings go out from its antenna.
 */
@Composable
fun RadioScene(lamp: Color, isSearching: Boolean, modifier: Modifier = Modifier) {
    val colors = palette
    val paths = remember {
        HillPaths(
            far = "M0 232 70 196 120 220 190 170 250 224 310 190 390 226V290H0Z",
            light = null,
            mid = "M0 262C80 232 150 240 215 268S330 280 390 252V290H0Z",
            near = null,
        )
    }
    val pulse = if (isSearching) loop(1_600, still = 0.4f).value else null
    Canvas(modifier) {
        val unit = 1.dp.toPx()
        val top = size.height - 290f * unit
        withTransform({
            translate(top = top)
            scale(size.width / 390f, unit, Offset.Zero)
        }) { hills(paths, colors) }
        withTransform({
            translate(left = size.width / 2 - 195f * unit, top = top)
            scale(unit, unit, Offset.Zero)
        }) {
            if (pulse != null) {
                for (phase in listOf(pulse, (pulse + 0.3f) % 1f)) {
                    val radius = 78f * (0.5f + 0.75f * phase)
                    drawCircle(
                        Color.White.copy(alpha = 0.9f * (1f - phase)),
                        radius,
                        Offset(195f, 118f),
                        style = Stroke(3f),
                    )
                }
            }
            drawLine(Brand.Ink, Offset(195f, 150f), Offset(195f, 96f), 7f, StrokeCap.Round)
            drawRoundRect(Brand.Ink, Offset(170f, 146f), Size(50f, 84f), CornerRadius(9f))
            drawRoundRect(Color(0xFFCFE9E4), Offset(178f, 156f), Size(34f, 24f), CornerRadius(3f))
            drawCircle(lamp, 6f, Offset(195f, 196f))
        }
    }
}

/**
 * A voice as a picture: one stroke around a circle for each value, longer for larger values, as on the website. It is
 * drawn for a square of 200 units.
 *
 * @param levels values from 0 to 15, as [com.loravoice.protocol.VoiceProfile.levels] gives them. They are personal.
 * @param strokes how many strokes to draw. Fewer than there are values shows their means, for small pictures.
 * @param base where the strokes start, and [reach] how far the largest value goes beyond the middle one.
 * @param share the part of the circle that is drawn in [color]. The rest is drawn in [rest].
 */
@Composable
fun VoicePrint(
    levels: List<Float>,
    color: Color,
    modifier: Modifier = Modifier,
    strokes: Int = levels.size,
    base: Float = 58f,
    reach: Float = 38f,
    width: Float = 1.9f,
    hollow: Color? = Brand.Hollow,
    share: Float = 1f,
    rest: Color = Brand.LineOnDark,
) {
    Canvas(modifier) {
        val unit = size.minDimension / 200f
        val centre = Offset(size.width / 2, size.height / 2)
        if (hollow != null) drawCircle(hollow, 30f * unit, centre)
        if (levels.isEmpty() || strokes <= 0) return@Canvas
        val group = (levels.size / strokes).coerceAtLeast(1)
        for (index in 0 until strokes) {
            val from = (index * group).coerceAtMost(levels.size - 1)
            val values = levels.subList(from, (from + group).coerceAtMost(levels.size))
            val value = values.sum() / values.size
            val angle = index.toDouble() / strokes * 2 * PI - PI / 2
            val tip = base + (value / 7.5f - 1f) * reach
            val direction = Offset(cos(angle).toFloat(), sin(angle).toFloat())
            drawLine(
                color = if (index < share * strokes) color else rest,
                start = centre + direction * (base * unit),
                end = centre + direction * (tip * unit),
                strokeWidth = width * unit,
                cap = StrokeCap.Round,
            )
        }
    }
}

/** A small round picture of a voice, to tell speakers apart at a glance. */
@Composable
fun VoiceAvatar(levels: List<Float>, color: Color, size: Dp, modifier: Modifier = Modifier, back: Color = Brand.Ink) {
    Box(modifier.size(size), Alignment.Center) {
        Canvas(Modifier.fillMaxSize()) { drawCircle(back) }
        VoicePrint(
            levels,
            color,
            Modifier.size(size - 4.dp),
            strokes = 28,
            base = 46f,
            reach = 80f,
            width = 10f,
            hollow = null,
        )
    }
}

/** Bars like a sound wave. The first [played] are full, the others faint. They show no real sound. */
@Composable
fun WaveBars(color: Color, played: Int, modifier: Modifier = Modifier) {
    Canvas(modifier) {
        val gap = 2.dp.toPx()
        val width = (size.width - gap * (WAVE.size - 1)) / WAVE.size
        WAVE.forEachIndexed { index, percent ->
            val height = size.height * percent / 100f
            drawRoundRect(
                color = color.copy(alpha = if (index < played) 1f else 0.3f),
                topLeft = Offset(index * (width + gap), (size.height - height) / 2),
                size = Size(width, height),
                cornerRadius = CornerRadius(2.dp.toPx()),
            )
        }
    }
}

val WAVE = listOf(
    30,
    55,
    80,
    60,
    90,
    45,
    70,
    95,
    50,
    35,
    75,
    85,
    40,
    65,
    90,
    55,
    30,
    70,
    45,
    80,
    60,
    35,
    85,
    50,
    70,
    40,
    60,
    30,
)

/** Five bars that rise with what the microphone hears. [level] is from 0 to 1. */
@Composable
fun LevelBars(level: Float, color: Color, modifier: Modifier = Modifier) {
    Canvas(modifier) {
        val shares = listOf(0.6f, 0.9f, 1f, 0.8f, 0.55f)
        val width = 4.dp.toPx()
        val gap = (size.width - width * shares.size) / (shares.size - 1)
        // Speech is seldom louder than a third of what the microphone can take.
        val loudness = (level * 3f).coerceIn(0f, 1f)
        shares.forEachIndexed { index, share ->
            val height = size.height * (0.2f + 0.8f * loudness * share)
            drawRoundRect(
                color,
                Offset(index * (width + gap), (size.height - height) / 2),
                Size(width, height),
                CornerRadius(width / 2),
            )
        }
    }
}

/** How strong a radio is received, as four bars of which [strength] are full. */
@Composable
fun SignalBars(strength: Int, modifier: Modifier = Modifier) {
    val full = palette.ink
    val empty = palette.line
    Canvas(modifier.size(28.dp)) {
        val unit = size.width / 24f
        for (index in 0 until 4) {
            drawRoundRect(
                color = if (index < strength) full else empty,
                topLeft = Offset((3 + index * 5) * unit, (17 - index * 4) * unit),
                size = Size(3 * unit, (4 + index * 4) * unit),
                cornerRadius = CornerRadius(unit),
            )
        }
    }
}

/** A row of dots, for a list of things to check. */
@Composable
fun Dot(color: Color, modifier: Modifier = Modifier) {
    Row(modifier, Arrangement.Center, Alignment.CenterVertically) { Canvas(Modifier.size(10.dp)) { drawCircle(color) } }
}
