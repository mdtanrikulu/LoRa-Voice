package com.loravoice.app.ui.main

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.input.TextFieldLineLimits
import androidx.compose.foundation.text.input.TextFieldState
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.disabled
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import com.loravoice.app.R
import com.loravoice.app.ui.Brand
import com.loravoice.app.ui.Type
import com.loravoice.app.ui.hardShadow
import com.loravoice.app.ui.loop
import com.loravoice.app.ui.palette

/**
 * The button of a walkie-talkie: the microphone is on while it is held down. Sliding the finger off it towards the
 * lock keeps the microphone on. Who cannot hold a button, or uses a screen reader, gets the lock by pressing once.
 *
 * @param title what the button does now, which is its name for a screen reader.
 */
@Composable
fun TalkButton(mode: TalkMode, size: Dp, title: String, actions: TalkActions) {
    val colors = palette
    val isLive = mode == TalkMode.HELD || mode == TalkMode.HANDS_FREE
    val canHold = mode == TalkMode.IDLE || mode == TalkMode.ANSWER || mode == TalkMode.HELD
    val back = when {
        isLive -> Color.White
        mode == TalkMode.WAITING -> Brand.Grey
        else -> colors.main
    }
    val edge = if (isLive) colors.main else Color.White
    val glyph = when {
        isLive || mode == TalkMode.WAITING || colors.isDark -> Brand.Ink
        else -> Brand.Sun
    }
    val icon = when (mode) {
        TalkMode.STOPPED -> R.drawable.ic_power
        TalkMode.WAITING, TalkMode.NO_MICROPHONE -> R.drawable.ic_mic_off
        else -> R.drawable.ic_mic
    }
    // What one press does, which for the two modes that are held is the way of a screen reader.
    val press: (() -> Unit)? = when (mode) {
        TalkMode.STOPPED -> actions.onStart
        TalkMode.NO_MICROPHONE -> actions.onAllowMicrophone
        TalkMode.HANDS_FREE -> ({ actions.onHandsFree(false) })
        TalkMode.IDLE, TalkMode.ANSWER -> ({ actions.onHandsFree(true) })
        TalkMode.HELD, TalkMode.WAITING -> null
    }
    val pressLabel = when (mode) {
        TalkMode.HANDS_FREE -> stringResource(R.string.talk_unlock)
        TalkMode.IDLE, TalkMode.ANSWER -> stringResource(R.string.talk_lock)
        else -> null
    }
    val onHold by rememberUpdatedState(actions.onHold)
    val onHandsFree by rememberUpdatedState(actions.onHandsFree)
    val haptics = LocalHapticFeedback.current
    // The lock is where the text ends: on the right for most languages.
    val towardsLock = if (LocalLayoutDirection.current == LayoutDirection.Rtl) -1 else 1

    val holding = Modifier.pointerInput(towardsLock) {
        awaitEachGesture {
            val down = awaitFirstDown()
            haptics.performHapticFeedback(HapticFeedbackType.LongPress)
            onHold(true)
            var isLocked = false
            try {
                while (true) {
                    val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id }
                    if (change == null || !change.pressed) break
                    val offCentre = (change.position.x - this.size.width / 2f) * towardsLock
                    if (!isLocked && offCentre > this.size.width * LOCK_DISTANCE) {
                        isLocked = true
                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                        onHandsFree(true)
                    }
                }
            } finally {
                // Also when the gesture is taken away, for example because the radio got lost while talking.
                onHold(false)
            }
        }
    }
    Box(Modifier.size(size), Alignment.Center) {
        if (isLive) Rings()
        Box(
            modifier = Modifier
                .fillMaxSize()
                .hardShadow(Color(0x660B2B33), CircleShape, 8.dp)
                .clip(CircleShape)
                .background(back)
                .border(7.dp, edge, CircleShape)
                .then(
                    when {
                        canHold -> holding
                        press != null -> Modifier.clickable(onClickLabel = pressLabel, onClick = press)
                        else -> Modifier
                    },
                )
                .semantics(mergeDescendants = true) {
                    role = Role.Button
                    contentDescription = title
                    if (mode == TalkMode.WAITING) disabled()
                    if (canHold && press != null) {
                        onClick(pressLabel) {
                            press()
                            true
                        }
                    }
                },
            contentAlignment = Alignment.Center,
        ) {
            Icon(painterResource(icon), null, Modifier.size(size * 0.41f), glyph)
        }
    }
}

/** How far from the middle of the button, in its widths, the finger has to go to lock the microphone on. */
private const val LOCK_DISTANCE = 0.75f

/** Two rings that go out from the button while the microphone is on. */
@Composable
private fun Rings() {
    val turn by loop(1_400, still = 0.3f)
    Canvas(Modifier.fillMaxSize()) {
        for ((reach, strength, delay) in listOf(Triple(12.dp, 0.9f, 0f), Triple(26.dp, 0.5f, 0.68f))) {
            val phase = (turn + delay) % 1f
            drawCircle(
                color = Color.White.copy(alpha = strength * (1f - phase)),
                radius = (size.minDimension / 2 + reach.toPx()) * (0.86f + 0.2f * phase),
                style = Stroke(4.dp.toPx()),
            )
        }
    }
}

private val FieldShape = RoundedCornerShape(18.dp)

/** Where a message is typed. It takes the keyboard as soon as it shows. */
@Composable
fun MessageField(draft: TextFieldState, hint: String, modifier: Modifier = Modifier) {
    val colors = palette
    val focus = remember { FocusRequester() }
    LaunchedEffect(Unit) { focus.requestFocus() }
    BasicTextField(
        state = draft,
        modifier = modifier
            .hardShadow(colors.shadow, FieldShape)
            .clip(FieldShape)
            .background(colors.card)
            .heightIn(min = 56.dp)
            .padding(horizontal = 18.dp, vertical = 16.dp)
            .focusRequester(focus)
            .semantics { contentDescription = hint },
        textStyle = Type.body.copy(color = colors.ink),
        keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Sentences),
        lineLimits = TextFieldLineLimits.MultiLine(maxHeightInLines = 4),
        cursorBrush = SolidColor(colors.ink),
        decorator = { field ->
            Box(contentAlignment = Alignment.CenterStart) {
                if (draft.text.isEmpty()) Text(hint, style = Type.body, color = colors.quiet, maxLines = 1)
                field()
            }
        },
    )
}
