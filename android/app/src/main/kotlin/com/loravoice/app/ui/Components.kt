package com.loravoice.app.ui

import androidx.activity.compose.LocalActivity
import androidx.annotation.DrawableRes
import androidx.annotation.StringRes
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.drawOutline
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.core.view.WindowCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import com.loravoice.app.R

/** The smallest height of anything to press. */
val TouchTarget = 48.dp

/** Nothing is wider than this, so that lines stay readable on a tablet. */
val PageWidth = 560.dp

/** Below this height a screen has no room for parts that stay in place while others scroll. */
val LowScreen = 560.dp

val ButtonShape = RoundedCornerShape(12.dp)
val CardShape = RoundedCornerShape(18.dp)
val NoteShape = RoundedCornerShape(14.dp)

/**
 * Calls [action] when the app is no longer visible. Rotating the phone stops the activity too, but it is back at once
 * and does not count.
 */
@Composable
fun OnLeave(action: () -> Unit) {
    val activity = LocalActivity.current
    LifecycleEventEffect(Lifecycle.Event.ON_STOP) { if (activity?.isChangingConfigurations != true) action() }
}

/**
 * Tells Android what is behind the clock at the top and the buttons at the bottom, so that it draws them in a colour
 * that shows. Every screen says it, since each has its own background.
 */
@Composable
fun SystemBars(isTopDark: Boolean, isBottomDark: Boolean = isTopDark) {
    val view = LocalView.current
    val window = LocalActivity.current?.window ?: return
    DisposableEffect(window, isTopDark, isBottomDark) {
        val bars = WindowCompat.getInsetsController(window, view)
        bars.isAppearanceLightStatusBars = !isTopDark
        bars.isAppearanceLightNavigationBars = !isBottomDark
        onDispose {}
    }
}

/** The shadow of the website: the same shape once more, a little lower, without any blur. */
fun Modifier.hardShadow(color: Color, shape: Shape, offset: Dp = 4.dp): Modifier = drawBehind {
    translate(top = offset.toPx()) { drawOutline(shape.createOutline(size, layoutDirection, this), color) }
}

enum class ButtonKind {
    /** The one thing to do next. */
    MAIN,

    /** The same, on a dark surface or on the hills. */
    SUN,

    /** Something else that can be done. */
    PLAIN,
}

/** A button with the corners and the weight of the website. [onDark] is for the dark surface. */
@Composable
fun BrandButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    kind: ButtonKind = ButtonKind.MAIN,
    isEnabled: Boolean = true,
    onDark: Boolean = false,
) {
    val colors = palette
    val plain = if (onDark) Brand.OnDark else colors.ink
    val (back, front, edge) = when (kind) {
        ButtonKind.MAIN -> Triple(colors.main, colors.onMain, colors.main)
        ButtonKind.SUN -> Triple(Brand.Sun, Brand.Ink, Brand.Sun)
        ButtonKind.PLAIN -> Triple(Color.Transparent, plain, plain)
    }
    Box(
        modifier = modifier
            .heightIn(min = 52.dp)
            .alpha(if (isEnabled) 1f else 0.45f)
            .clip(ButtonShape)
            .background(back)
            .border(2.dp, edge, ButtonShape)
            .clickable(enabled = isEnabled, role = Role.Button, onClick = onClick)
            .padding(horizontal = 18.dp, vertical = 8.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(text, style = Type.button, color = front, textAlign = TextAlign.Center)
    }
}

/** Something to press that looks like a link, for the way around the main button. */
@Composable
fun TextLink(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, color: Color = palette.ink) {
    Box(
        modifier = modifier
            .heightIn(min = TouchTarget)
            .clip(ButtonShape)
            .clickable(role = Role.Button, onClick = onClick)
            .padding(horizontal = 12.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(text, style = Type.button.copy(fontSize = Type.body.fontSize), color = color, textAlign = TextAlign.Center)
    }
}

/** A number of bytes, as text. */
@Composable
fun bytesText(count: Int): String = pluralStringResource(R.plurals.bytes, count, count)

/** A round button with a picture. [label] is what a screen reader says. */
@Composable
fun RoundButton(
    @DrawableRes icon: Int,
    label: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    size: Dp = 56.dp,
    back: Color = palette.card,
    tint: Color = palette.ink,
    isEnabled: Boolean = true,
) {
    Box(
        modifier = modifier
            .size(size)
            .alpha(if (isEnabled) 1f else 0.6f)
            .hardShadow(palette.shadow, CircleShape)
            .clip(CircleShape)
            .background(back)
            .clickable(enabled = isEnabled, role = Role.Button, onClickLabel = label, onClick = onClick)
            .semantics { contentDescription = label },
        contentAlignment = Alignment.Center,
    ) {
        Icon(painterResource(icon), null, Modifier.size(26.dp), tint)
    }
}

/** A picture in a circle, as a sign and not to press. */
@Composable
fun Badge(
    @DrawableRes icon: Int,
    back: Color,
    tint: Color,
    modifier: Modifier = Modifier,
    size: Dp = 40.dp,
) {
    Box(modifier.size(size).clip(CircleShape).background(back), Alignment.Center) {
        Icon(painterResource(icon), null, Modifier.size(size * 0.55f), tint)
    }
}

/** The three steps of the setup. Shown as bars, and read out as one sentence. */
@Composable
fun StepBars(active: Int, modifier: Modifier = Modifier, onDark: Boolean = false) {
    val colors = palette
    val names = listOf(R.string.step_radio, R.string.step_models, R.string.step_voice)
    val summary = stringResource(R.string.step_of, active + 1, names.size, stringResource(names[active]))
    Row(
        modifier = modifier.fillMaxWidth().clearAndSetSemantics { contentDescription = summary },
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        names.forEachIndexed { index, name ->
            val bar = when {
                index < active -> Brand.Teal
                index == active -> if (onDark) Brand.Sun else colors.activeStep
                else -> if (onDark) Brand.LineOnDark else colors.line
            }
            val text = when {
                index > active -> if (onDark) Brand.QuietOnDark else colors.quiet
                else -> if (onDark) Color.White else colors.ink
            }
            Column(Modifier.weight(1f)) {
                Box(Modifier.fillMaxWidth().height(6.dp).background(bar))
                Text(
                    text = "${index + 1} ${stringResource(name)}",
                    modifier = Modifier.padding(top = 8.dp),
                    style = Type.small.copy(fontWeight = FontWeight(800)),
                    color = text,
                )
            }
        }
    }
}

/** A large title and what it means, at the head of a screen. */
@Composable
fun TitleBlock(title: String, text: String?, modifier: Modifier = Modifier, onDark: Boolean = false) {
    Column(modifier, verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
            text = title,
            modifier = Modifier.semantics { heading() },
            style = Type.title,
            color = if (onDark) Brand.OnDark else palette.ink,
        )
        if (text != null) Text(text, style = Type.body, color = if (onDark) Brand.QuietOnDark else palette.quiet)
    }
}

/** Something to know before going on, set apart by its background. */
@Composable
fun Note(
    @DrawableRes icon: Int,
    text: String,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier.fillMaxWidth().clip(NoteShape).background(palette.soft).padding(14.dp, 12.dp),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Icon(painterResource(icon), null, Modifier.size(24.dp), palette.ink)
        Text(
            text,
            style = Type.body.copy(fontSize = Type.small.fontSize, lineHeight = Type.body.lineHeight),
            color = palette.ink,
        )
    }
}

/**
 * A step of the setup or a screen like one: a picture at the top, text that scrolls if it has to, and buttons that
 * stay at the bottom. On a screen that is too low for that, such as a phone on its side, everything scrolls together.
 *
 * @param onDark the whole screen is on the dark surface.
 * @param scene the picture. It reaches up behind the clock. Without one the text starts below the clock.
 */
@Composable
fun StepPage(
    buttons: @Composable ColumnScope.() -> Unit,
    modifier: Modifier = Modifier,
    onDark: Boolean = false,
    isSceneDark: Boolean = onDark,
    scene: (@Composable () -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    val back = if (onDark) palette.deep else palette.ground
    val isBottomDark = onDark || palette.isDark
    SystemBars(isTopDark = if (scene != null) isSceneDark else isBottomDark, isBottomDark = isBottomDark)
    BoxWithConstraints(modifier.fillMaxSize().background(back)) {
        val isLow = maxHeight < LowScreen
        val whole = if (isLow) Modifier.verticalScroll(rememberScrollState()) else Modifier
        Column(Modifier.fillMaxSize().then(whole), horizontalAlignment = Alignment.CenterHorizontally) {
            scene?.invoke()
            Column(
                modifier = Modifier
                    .then(if (isLow) Modifier else Modifier.weight(1f))
                    .widthIn(max = PageWidth)
                    .fillMaxWidth()
                    .then(if (scene == null) Modifier.windowInsetsPadding(WindowInsets.statusBars) else Modifier)
                    .then(if (isLow) Modifier else Modifier.verticalScroll(rememberScrollState()))
                    .padding(start = 20.dp, end = 20.dp, top = 20.dp, bottom = 12.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp),
                content = content,
            )
            Column(
                modifier = Modifier
                    .widthIn(max = PageWidth)
                    .fillMaxWidth()
                    .windowInsetsPadding(WindowInsets.navigationBars)
                    .padding(start = 20.dp, end = 20.dp, bottom = 16.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
                content = buttons,
            )
        }
    }
}

/** A scrolling page with a title, and a way back if there is somewhere to go back to. For the settings. */
@Composable
fun Page(title: String, onBack: (() -> Unit)?, content: @Composable ColumnScope.() -> Unit) {
    SystemBars(isTopDark = palette.isDark)
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(palette.ground)
            .windowInsetsPadding(WindowInsets.statusBars),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Row(
            modifier = Modifier.widthIn(max = PageWidth).fillMaxWidth().padding(start = 8.dp, end = 20.dp, top = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            if (onBack != null) {
                Box(
                    modifier = Modifier
                        .size(TouchTarget)
                        .clip(CircleShape)
                        .clickable(
                            role = Role.Button,
                            onClickLabel = stringResource(R.string.action_back),
                            onClick = onBack,
                        ),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(painterResource(R.drawable.ic_back), stringResource(R.string.action_back), tint = palette.ink)
                }
            }
            Text(
                title,
                Modifier.semantics { heading() },
                style = Type.title.copy(fontSize = Type.heading.fontSize * 1.2f),
                color = palette.ink,
            )
        }
        Column(
            modifier = Modifier
                .weight(1f)
                .widthIn(max = PageWidth)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .windowInsetsPadding(WindowInsets.navigationBars)
                .padding(horizontal = 20.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            content = content,
        )
    }
}

@Composable
fun SectionTitle(
    @StringRes text: Int,
    modifier: Modifier = Modifier,
    onDark: Boolean = false,
) {
    Text(
        text = stringResource(text),
        modifier = modifier.padding(top = 12.dp).semantics { heading() },
        style = Type.heading.copy(fontSize = Type.button.fontSize, fontWeight = FontWeight(800)),
        color = if (onDark) Brand.OnDark else palette.ink,
    )
}

/** Text that a screen reader reads out when it changes. */
@Composable
fun StatusText(
    text: String,
    modifier: Modifier = Modifier,
    isError: Boolean = false,
    style: TextStyle = Type.body,
    color: Color = palette.ink,
) {
    Text(
        text = text,
        modifier = modifier.semantics { liveRegion = LiveRegionMode.Polite },
        style = style,
        color = if (isError) palette.bad else color,
    )
}

/** A round mark that is filled with a tick when something is chosen. */
@Composable
private fun ChoiceMark(isChosen: Boolean, isRound: Boolean, onDark: Boolean) {
    val shape = if (isRound) CircleShape else RoundedCornerShape(6.dp)
    val full = if (onDark) Brand.Sun else palette.main
    val tick = if (onDark) Brand.Ink else palette.onMain
    val empty = if (onDark) Brand.QuietOnDark else palette.quiet
    Box(
        modifier = Modifier
            .size(26.dp)
            .clip(shape)
            .then(if (isChosen) Modifier.background(full) else Modifier.border(2.dp, empty, shape)),
        contentAlignment = Alignment.Center,
    ) {
        if (isChosen) Icon(painterResource(R.drawable.ic_check), null, Modifier.size(16.dp), tick)
    }
}

/** The frame of something to choose: it stands out when chosen. */
@Composable
private fun ChoiceFrame(
    isChosen: Boolean,
    onDark: Boolean,
    modifier: Modifier,
    content: @Composable RowScope.() -> Unit,
) {
    val colors = palette
    val edge = when {
        onDark -> if (isChosen) Brand.Sun else Brand.LineOnDark
        else -> if (isChosen) colors.main else colors.line
    }
    val back = when {
        !isChosen -> Color.Transparent
        onDark -> Brand.ChosenOnDark
        else -> colors.soft
    }
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 52.dp)
            .clip(ButtonShape)
            .background(back)
            .border(2.dp, edge, ButtonShape)
            .then(modifier)
            .padding(horizontal = 14.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        content = content,
    )
}

/** One of several options. The whole row can be pressed. */
@Composable
fun ChoiceRow(
    text: String,
    isSelected: Boolean,
    onSelect: () -> Unit,
    isEnabled: Boolean = true,
    onDark: Boolean = false,
    detail: String? = null,
    leading: (@Composable () -> Unit)? = null,
) {
    ChoiceFrame(
        isChosen = isSelected,
        onDark = onDark,
        modifier = Modifier.selectable(isSelected, enabled = isEnabled, role = Role.RadioButton, onClick = onSelect),
    ) {
        leading?.invoke()
        Column(Modifier.weight(1f)) {
            Text(text, style = Type.label, color = if (onDark) Brand.OnDark else palette.ink)
            val quiet = if (onDark) Brand.QuietOnDark else palette.quiet
            if (detail != null) Text(detail, style = Type.small, color = quiet)
        }
        ChoiceMark(isSelected, isRound = true, onDark = onDark)
    }
}

/** Something that can be on or off. The whole row can be pressed. */
@Composable
fun CheckRow(text: String, isChecked: Boolean, onChange: (Boolean) -> Unit, onDark: Boolean = false) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = TouchTarget)
            .clip(ButtonShape)
            .toggleable(isChecked, role = Role.Checkbox, onValueChange = onChange)
            .padding(vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        ChoiceMark(isChecked, isRound = false, onDark = onDark)
        Text(
            text = text,
            modifier = Modifier.weight(1f),
            style = Type.body.copy(
                fontSize = Type.small.fontSize,
                lineHeight = Type.body.lineHeight,
                fontWeight = FontWeight(600),
            ),
            color = if (onDark) Brand.OnDark else palette.ink,
        )
    }
}
