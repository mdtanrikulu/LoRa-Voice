package com.loravoice.app.ui.settings

import android.text.format.Formatter
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.loravoice.app.BuildConfig
import com.loravoice.app.R
import com.loravoice.app.models.DownloadState
import com.loravoice.app.service.VoiceService
import com.loravoice.app.ui.Brand
import com.loravoice.app.ui.BrandButton
import com.loravoice.app.ui.ButtonKind
import com.loravoice.app.ui.CardShape
import com.loravoice.app.ui.ChoiceRow
import com.loravoice.app.ui.Page
import com.loravoice.app.ui.SectionTitle
import com.loravoice.app.ui.Type
import com.loravoice.app.ui.VoicePrint
import com.loravoice.app.ui.appViewModel
import com.loravoice.app.ui.bytesText
import com.loravoice.app.ui.palette
import com.loravoice.app.ui.setup.LanguageRow
import com.loravoice.app.ui.setup.ModelsActions
import com.loravoice.app.ui.setup.ModelsBlock
import com.loravoice.app.ui.setup.ModelsState
import com.loravoice.app.ui.setup.ModelsViewModel
import com.loravoice.app.ui.setup.modelsActions
import com.loravoice.app.ui.voice.SharingChoice
import com.loravoice.app.ui.voice.VoiceState
import com.loravoice.app.ui.voice.VoiceViewModel
import com.loravoice.app.ui.voice.levelsOf
import com.loravoice.radio.RadioChannel

class SettingsActions(
    val onBack: () -> Unit = {},
    /** Shows the voice, or the way to one. */
    val onVoice: () -> Unit = {},
    val onRadio: () -> Unit = {},
    val onChannel: (Int) -> Unit = {},
    val onStop: () -> Unit = {},
)

@Composable
fun SettingsRoute(onBack: () -> Unit, onVoice: () -> Unit, onRadio: () -> Unit) {
    val settings = appViewModel(::SettingsViewModel)
    val state by settings.state.collectAsStateWithLifecycle()
    val voice = appViewModel(::VoiceViewModel)
    val voiceState by voice.state.collectAsStateWithLifecycle()
    val models = appViewModel(::ModelsViewModel)
    val modelsState by models.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    SettingsScreen(
        state = state,
        voice = voiceState,
        models = modelsState,
        actions = SettingsActions(
            onBack = onBack,
            onVoice = onVoice,
            onRadio = onRadio,
            onChannel = settings::setChannel,
            onStop = { VoiceService.stop(context) },
        ),
        sharing = { SharingChoice(state, settings::setSharingMode, settings::setChosen) },
        modelsActions = modelsActions(models),
    )
}

/** @param sharing the choice of who may have the voice, which the screens of the voice show as well. */
@Composable
fun SettingsScreen(
    state: SettingsState,
    voice: VoiceState,
    models: ModelsState,
    actions: SettingsActions,
    modelsActions: ModelsActions,
    sharing: @Composable () -> Unit,
) {
    Page(stringResource(R.string.settings_title), actions.onBack) {
        SectionTitle(R.string.setup_voice_title)
        VoiceCard(voice, actions.onVoice)

        SectionTitle(R.string.settings_sharing)
        sharing()

        SectionTitle(R.string.settings_radio)
        val radio = state.settings.radio
        val name = when {
            radio == null -> stringResource(R.string.radio_none)
            else -> radio.name?.ifBlank { null } ?: stringResource(R.string.radio_unnamed)
        }
        Text(name, style = Type.label, color = palette.ink)
        val choose = if (radio == null) R.string.radio_choose else R.string.radio_choose_other
        BrandButton(stringResource(choose), actions.onRadio, Modifier.fillMaxWidth(), ButtonKind.PLAIN)

        ChannelChoice(state.settings.channel, state.channels, actions.onChannel)

        SectionTitle(R.string.settings_models)
        LanguageRow(models, modelsActions.onLanguage)
        ModelsBlock(models, modelsActions, canDelete = true)
        ModelsButtons(models, modelsActions)

        SectionTitle(R.string.settings_node)
        val running = if (state.isRunning) R.string.settings_node_running else R.string.settings_node_stopped
        Text(stringResource(running), style = Type.body, color = palette.quiet)
        if (state.isRunning) {
            BrandButton(stringResource(R.string.action_stop), actions.onStop, Modifier.fillMaxWidth(), ButtonKind.PLAIN)
        }

        SectionTitle(R.string.settings_about)
        Text(
            stringResource(R.string.settings_version, BuildConfig.VERSION_NAME),
            style = Type.body,
            color = palette.ink,
        )
        Text(stringResource(R.string.settings_license), style = Type.small, color = palette.quiet)
        Text(stringResource(R.string.settings_fonts), style = Type.small, color = palette.quiet)
    }
}

/** The voice of the user as a picture, or what it means to have none. */
@Composable
private fun VoiceCard(voice: VoiceState, onVoice: () -> Unit) {
    val profile = voice.profile
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(CardShape)
            .background(if (palette.isDark) palette.soft else Brand.Ink)
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Row(
            modifier = Modifier.semantics(mergeDescendants = true) {},
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            if (profile != null) {
                val levels = remember(profile) { levelsOf(profile) }
                VoicePrint(levels, Brand.Sun, Modifier.size(72.dp).clearAndSetSemantics {}, strokes = 64, width = 3.4f)
            }
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                if (profile != null) {
                    Text(
                        text = bytesText(profile.toByteArray().size),
                        style = Type.mono.copy(fontSize = 20.sp, lineHeight = 24.sp),
                        color = Brand.Sun,
                    )
                }
                Text(
                    text = stringResource(if (profile != null) R.string.voice_exists else R.string.voice_none),
                    style = Type.body.copy(fontSize = 15.sp),
                    color = Brand.SoftOnDark,
                )
            }
        }
        val open = if (profile != null) R.string.settings_voice_show else R.string.voice_record
        BrandButton(stringResource(open), onVoice, Modifier.fillMaxWidth(), ButtonKind.SUN)
    }
}

/** Gets what is missing for the language that is chosen. */
@Composable
private fun ModelsButtons(models: ModelsState, actions: ModelsActions) {
    val context = LocalContext.current
    val missing = models.missing
    val isBusy = models.download is DownloadState.Active || models.import.isActive
    when {
        models.download is DownloadState.Active -> {
            BrandButton(
                stringResource(R.string.models_cancel),
                actions.onCancel,
                Modifier.fillMaxWidth(),
                ButtonKind.PLAIN,
            )
        }

        missing.isNotEmpty() -> {
            val size = Formatter.formatShortFileSize(context, missing.sumOf { it.size })
            BrandButton(
                text = stringResource(R.string.models_download, size),
                onClick = { actions.onDownload(missing) },
                modifier = Modifier.fillMaxWidth(),
                isEnabled = !isBusy,
            )
            Text(stringResource(R.string.models_data_warning), style = Type.small, color = palette.quiet)
        }
    }
    BrandButton(
        text = stringResource(R.string.models_import),
        onClick = actions.onChooseFiles,
        modifier = Modifier.fillMaxWidth(),
        kind = ButtonKind.PLAIN,
        isEnabled = !isBusy,
    )
}

@Composable
private fun ChannelChoice(current: Int, channels: List<RadioChannel>, onChoose: (Int) -> Unit) {
    SectionTitle(R.string.settings_channel)
    Text(stringResource(R.string.settings_channel_why), style = Type.small, color = palette.quiet)
    Column(Modifier.selectableGroup(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        if (channels.none { it.index == current }) {
            ChoiceRow(stringResource(R.string.channel_number, current), isSelected = true, onSelect = {})
        }
        for (channel in channels) {
            val name = channel.name ?: if (channel.isPrimary) {
                stringResource(R.string.channel_primary)
            } else {
                stringResource(R.string.channel_number, channel.index)
            }
            ChoiceRow(name, channel.index == current, { onChoose(channel.index) })
        }
    }
}
