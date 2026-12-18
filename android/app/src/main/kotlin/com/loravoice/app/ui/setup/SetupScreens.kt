package com.loravoice.app.ui.setup

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Button
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.loravoice.app.R
import com.loravoice.app.models.HearingModel
import com.loravoice.app.ui.ChoiceRow
import com.loravoice.app.ui.Page
import com.loravoice.app.ui.PermissionCard
import com.loravoice.app.ui.PermissionGroup
import com.loravoice.app.ui.SectionTitle
import com.loravoice.app.ui.appViewModel
import com.loravoice.app.ui.isGranted
import com.loravoice.app.ui.voice.VoiceSection
import com.loravoice.app.ui.voice.VoiceViewModel

/** First step: says what the app does and asks for permissions. */
@Composable
fun SetupPermissionsScreen(onContinue: () -> Unit) {
    Page(stringResource(R.string.setup_permissions_title), onBack = null) {
        Text(stringResource(R.string.setup_permissions_text))
        PermissionGroup.entries.forEach { PermissionCard(it) }
        Button(onContinue, enabled = isGranted(PermissionGroup.BLUETOOTH)) {
            Text(stringResource(R.string.action_continue))
        }
    }
}

/** Second step: gets the models. */
@Composable
fun SetupModelsScreen(onBack: () -> Unit, onContinue: () -> Unit) {
    val model = appViewModel(::ModelsViewModel)
    val state by model.state.collectAsStateWithLifecycle()
    Page(stringResource(R.string.setup_models_title), onBack) {
        Text(stringResource(R.string.setup_models_text))
        LanguageChoice(state, model)
        SectionTitle(R.string.settings_models)
        ModelsSection(state, model)
        Next(isDone = state.isReady, onContinue)
    }
}

/** Third step: offers to record the user's voice. */
@Composable
fun SetupVoiceScreen(onBack: () -> Unit, onContinue: () -> Unit) {
    val model = appViewModel(::VoiceViewModel)
    val state by model.state.collectAsStateWithLifecycle()
    Page(stringResource(R.string.setup_voice_title), onBack) {
        VoiceSection(state, model)
        Next(isDone = state.hasVoice, onContinue)
    }
}

@Composable
fun LanguageChoice(state: ModelsState, model: ModelsViewModel) {
    SectionTitle(R.string.settings_language)
    Text(stringResource(R.string.settings_language_why))
    state.hearing.map { (it.model as HearingModel).language }.forEach { language ->
        ChoiceRow(languageName(language), language == state.language, { model.setLanguage(language) })
    }
}

/** Every step but the first can be done later, in the settings. */
@Composable
private fun Next(isDone: Boolean, onContinue: () -> Unit) {
    Row(Modifier.fillMaxWidth(), Arrangement.End) {
        if (isDone) {
            Button(onContinue) { Text(stringResource(R.string.action_continue)) }
        } else {
            TextButton(onContinue) { Text(stringResource(R.string.action_skip)) }
        }
    }
}
