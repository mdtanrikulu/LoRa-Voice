package com.loravoice.app.ui.setup

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBars
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.loravoice.app.R
import com.loravoice.app.ui.Brand
import com.loravoice.app.ui.BrandButton
import com.loravoice.app.ui.ButtonKind
import com.loravoice.app.ui.CardShape
import com.loravoice.app.ui.LowScreen
import com.loravoice.app.ui.Mark
import com.loravoice.app.ui.PageWidth
import com.loravoice.app.ui.SystemBars
import com.loravoice.app.ui.Type
import com.loravoice.app.ui.WELCOME_SCENE_SHARE
import com.loravoice.app.ui.WelcomeScene
import com.loravoice.app.ui.bytesText
import com.loravoice.app.ui.hardShadow
import com.loravoice.app.ui.palette
import com.loravoice.app.voice.VoiceRecorder

/**
 * The first screen: what the app does and the three things it needs.
 *
 * @param modelsSize how much there is to download, as text.
 * @param profileBytes the size of a voice on the air.
 */
@Composable
fun WelcomeScreen(modelsSize: String, profileBytes: Int, onStart: () -> Unit) {
    val colors = palette
    BoxWithConstraints(Modifier.fillMaxSize().background(colors.sky)) {
        // A phone on its side has no room for the picture. Everything is on the sky then, and scrolls together.
        val isLow = maxHeight < LowScreen
        SystemBars(isTopDark = colors.isDark, isBottomDark = !isLow || colors.isDark)
        if (!isLow) {
            WelcomeScene(Modifier.fillMaxSize())
            // The label sits on the dotted line between the two radios, wherever the picture puts it.
            val unit = minOf(maxWidth / 390f, maxHeight * WELCOME_SCENE_SHARE / 400f)
            Text(
                text = bytesText(profileBytes),
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .offset(x = maxWidth * (131f / 390f), y = -unit * 304f)
                    .hardShadow(colors.shadow, CircleShape)
                    .clip(CircleShape)
                    .background(colors.card)
                    .padding(horizontal = 12.dp, vertical = 5.dp)
                    .clearAndSetSemantics {},
                style = Type.mono,
                color = colors.ink,
            )
        }
        val whole = if (isLow) Modifier.verticalScroll(rememberScrollState()) else Modifier
        Column(
            modifier = Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.systemBars).then(whole),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Column(
                modifier = Modifier
                    .then(if (isLow) Modifier else Modifier.weight(1f))
                    .widthIn(max = PageWidth)
                    .fillMaxWidth()
                    .then(if (isLow) Modifier else Modifier.verticalScroll(rememberScrollState()))
                    .padding(start = 24.dp, end = 24.dp, top = 24.dp, bottom = 12.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Mark(40.dp)
                    Text(
                        stringResource(R.string.app_name),
                        style = Type.heading.copy(fontSize = 22.sp),
                        color = colors.onSky,
                    )
                }
                Text(
                    text = stringResource(R.string.welcome_title),
                    modifier = Modifier.padding(top = 8.dp).semantics { heading() },
                    style = Type.hero,
                    color = colors.onSky,
                )
                Text(
                    stringResource(R.string.welcome_text),
                    style = Type.body.copy(fontSize = 17.sp, lineHeight = 23.sp),
                    color = colors.onSky,
                )
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .hardShadow(colors.shadow, CardShape, 5.dp)
                        .clip(CardShape)
                        .background(colors.card)
                        .padding(horizontal = 16.dp, vertical = 2.dp),
                ) {
                    Todo(1, stringResource(R.string.welcome_radio), stringResource(R.string.welcome_radio_text))
                    Line()
                    Todo(
                        2,
                        stringResource(R.string.setup_models_title),
                        stringResource(R.string.welcome_models_text, modelsSize),
                    )
                    Line()
                    Todo(
                        3,
                        stringResource(R.string.welcome_voice),
                        pluralStringResource(
                            R.plurals.welcome_voice_text,
                            VoiceRecorder.MIN_SECONDS,
                            VoiceRecorder.MIN_SECONDS,
                        ),
                    )
                }
            }
            Column(
                modifier = Modifier.widthIn(max = PageWidth).fillMaxWidth().padding(
                    start = 24.dp,
                    end = 24.dp,
                    bottom = 16.dp,
                ),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                // On the hills the button is the sun. On the sky by day it would not show.
                val kind = if (isLow) ButtonKind.MAIN else ButtonKind.SUN
                BrandButton(stringResource(R.string.welcome_start), onStart, Modifier.fillMaxWidth(), kind)
                Text(
                    text = stringResource(R.string.welcome_offline),
                    modifier = Modifier.fillMaxWidth(),
                    style = Type.small,
                    color = if (isLow) colors.onSky else Brand.SoftOnDark,
                    textAlign = TextAlign.Center,
                )
            }
        }
    }
}

@Composable
private fun Todo(number: Int, head: String, text: String) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 56.dp)
            .padding(vertical = 6.dp)
            .semantics(mergeDescendants = true) {},
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Box(Modifier.size(34.dp).clip(CircleShape).background(Brand.Sun), Alignment.Center) {
            Text(number.toString(), style = Type.label.copy(fontWeight = FontWeight(850)), color = Brand.Ink)
        }
        Column {
            Text(head, style = Type.label, color = palette.ink)
            Text(text, style = Type.small, color = palette.quiet)
        }
    }
}

@Composable
private fun Line() {
    Box(Modifier.fillMaxWidth().height(1.dp).background(palette.line))
}
