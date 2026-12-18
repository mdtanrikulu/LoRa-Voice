package com.loravoice.app.ui.settings

import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.res.stringResource
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.loravoice.app.BuildConfig
import com.loravoice.app.R
import com.loravoice.app.settings.SharingMode
import com.loravoice.app.ui.CheckRow
import com.loravoice.app.ui.ChoiceRow
import com.loravoice.app.ui.Page
import com.loravoice.app.ui.SectionTitle
import com.loravoice.app.ui.appViewModel
import com.loravoice.app.ui.setup.LanguageChoice
import com.loravoice.app.ui.setup.ModelsSection
import com.loravoice.app.ui.setup.ModelsViewModel
import com.loravoice.app.ui.voice.VoiceSection
import com.loravoice.app.ui.voice.VoiceViewModel
import com.loravoice.protocol.NodeId
import com.loravoice.radio.RadioChannel

@Composable
fun SettingsScreen(onBack: () -> Unit) {
    val settings = appViewModel(::SettingsViewModel)
    val state by settings.state.collectAsStateWithLifecycle()
    val voice = appViewModel(::VoiceViewModel)
    val voiceState by voice.state.collectAsStateWithLifecycle()
    val models = appViewModel(::ModelsViewModel)
    val modelsState by models.state.collectAsStateWithLifecycle()
    Page(stringResource(R.string.settings_title), onBack) {
        SectionTitle(R.string.setup_voice_title)
        VoiceSection(voiceState, voice)
        SharingChoice(state, settings::setSharingMode, settings::setChosen)
        ChannelChoice(state.settings.channel, state.channels, settings::setChannel)
        LanguageChoice(modelsState, models)
        SectionTitle(R.string.settings_models)
        ModelsSection(modelsState, models)
        SectionTitle(R.string.settings_about)
        Text(stringResource(R.string.settings_version, BuildConfig.VERSION_NAME))
        Text(stringResource(R.string.settings_license))
    }
}

@Composable
fun SharingChoice(state: SettingsState, onMode: (SharingMode) -> Unit, onChosen: (NodeId, Boolean) -> Unit) {
    SectionTitle(R.string.settings_sharing)
    for (mode in SharingMode.entries) {
        val text = when (mode) {
            SharingMode.NOBODY -> R.string.settings_sharing_nobody
            SharingMode.EVERYONE -> R.string.settings_sharing_everyone
            SharingMode.CHOSEN -> R.string.settings_sharing_chosen
        }
        ChoiceRow(stringResource(text), state.settings.sharingMode == mode, { onMode(mode) })
    }
    if (state.settings.sharingMode != SharingMode.CHOSEN) return
    if (state.nodes.isEmpty()) Text(stringResource(R.string.settings_sharing_no_nodes))
    for ((node, name) in state.nodes) {
        val label = if (name == null) node.toString() else "$name ($node)"
        CheckRow(label, node in state.settings.chosenNodes) { onChosen(node, it) }
    }
}

@Composable
private fun ChannelChoice(current: Int, channels: List<RadioChannel>, onChoose: (Int) -> Unit) {
    SectionTitle(R.string.settings_channel)
    Text(stringResource(R.string.settings_channel_why))
    if (channels.none { it.index == current }) {
        ChoiceRow(stringResource(R.string.settings_channel_number, current), isSelected = true, onSelect = {})
    }
    for (channel in channels) {
        val name = channel.name ?: if (channel.isPrimary) {
            stringResource(R.string.settings_channel_primary)
        } else {
            stringResource(R.string.settings_channel_number, channel.index)
        }
        ChoiceRow(name, channel.index == current, { onChoose(channel.index) })
    }
}
