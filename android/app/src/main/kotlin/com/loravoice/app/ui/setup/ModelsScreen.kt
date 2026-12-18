package com.loravoice.app.ui.setup

import android.text.format.Formatter
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.loravoice.app.R
import com.loravoice.app.models.DownloadState
import com.loravoice.app.models.HearingModel
import com.loravoice.app.models.Model
import com.loravoice.app.models.ModelInstallException
import com.loravoice.app.models.VoiceModel
import com.loravoice.app.service.DownloadService
import com.loravoice.app.ui.Badge
import com.loravoice.app.ui.Brand
import com.loravoice.app.ui.BrandButton
import com.loravoice.app.ui.ButtonKind
import com.loravoice.app.ui.CardShape
import com.loravoice.app.ui.ChoiceRow
import com.loravoice.app.ui.NoteShape
import com.loravoice.app.ui.StatusText
import com.loravoice.app.ui.StepBars
import com.loravoice.app.ui.StepPage
import com.loravoice.app.ui.TextLink
import com.loravoice.app.ui.TitleBlock
import com.loravoice.app.ui.Type
import com.loravoice.app.ui.appViewModel
import com.loravoice.app.ui.palette
import java.util.Locale

/** The name of a language in the language of the phone. */
fun languageName(code: String): String = Locale.forLanguageTag(code).getDisplayLanguage(Locale.getDefault())
    .replaceFirstChar { it.titlecase(Locale.getDefault()) }

class ModelsActions(
    val onLanguage: (String) -> Unit = {},
    val onDownload: (List<Model>) -> Unit = {},
    val onCancel: () -> Unit = {},
    val onChooseFiles: () -> Unit = {},
    val onDelete: (Model) -> Unit = {},
)

/** Connects the buttons of the models to the download service and to the file chooser of Android. */
@Composable
fun modelsActions(model: ModelsViewModel): ModelsActions {
    val context = LocalContext.current
    val chooseFiles = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) {
        model.import(context.contentResolver, it)
    }
    return ModelsActions(
        onLanguage = model::setLanguage,
        onDownload = { DownloadService.start(context, it) },
        onCancel = { DownloadService.stop(context) },
        onChooseFiles = { chooseFiles.launch(arrayOf("*/*")) },
        onDelete = model::delete,
    )
}

/**
 * Gets the models, as a step of the setup or later.
 *
 * @param radioName the radio that was connected a step before, to show that it is done.
 */
@Composable
fun ModelsRoute(isSetup: Boolean, radioName: String?, onContinue: () -> Unit) {
    val model = appViewModel(::ModelsViewModel)
    val state by model.state.collectAsStateWithLifecycle()
    ModelsScreen(state, isSetup, radioName, modelsActions(model), onContinue)
}

@Composable
fun ModelsScreen(
    state: ModelsState,
    isSetup: Boolean,
    radioName: String?,
    actions: ModelsActions,
    onContinue: () -> Unit,
) {
    val context = LocalContext.current
    val isBusy = state.download is DownloadState.Active || state.import.isActive
    StepPage(
        buttons = {
            val missing = state.missing
            when {
                state.download is DownloadState.Active -> {
                    BrandButton(
                        stringResource(R.string.models_cancel),
                        actions.onCancel,
                        Modifier.fillMaxWidth(),
                        ButtonKind.PLAIN,
                    )
                }

                state.isReady -> {
                    val text = if (isSetup) R.string.action_continue else R.string.action_done
                    BrandButton(stringResource(text), onContinue, Modifier.fillMaxWidth())
                }

                else -> {
                    val size = Formatter.formatShortFileSize(context, missing.sumOf { it.size })
                    BrandButton(
                        text = stringResource(R.string.models_download, size),
                        onClick = { actions.onDownload(missing) },
                        modifier = Modifier.fillMaxWidth(),
                        isEnabled = missing.isNotEmpty() && !isBusy,
                    )
                    BrandButton(
                        text = stringResource(R.string.models_import),
                        onClick = actions.onChooseFiles,
                        modifier = Modifier.fillMaxWidth(),
                        kind = ButtonKind.PLAIN,
                        isEnabled = !isBusy,
                    )
                }
            }
            if (!state.isReady) {
                val text = if (isSetup) R.string.action_skip else R.string.action_back
                TextLink(stringResource(text), onContinue, Modifier.fillMaxWidth())
            }
        },
    ) {
        if (isSetup && radioName != null) RadioCard(radioName)
        if (isSetup) StepBars(1)
        TitleBlock(stringResource(R.string.setup_models_title), stringResource(R.string.setup_models_text))
        LanguageRow(state, actions.onLanguage)
        ModelsBlock(state, actions, canDelete = false)
        if (!state.isReady) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Icon(painterResource(R.drawable.ic_wifi), null, Modifier.size(22.dp), palette.quiet)
                Text(
                    stringResource(R.string.models_data_warning),
                    style = Type.body.copy(fontSize = 15.sp),
                    color = palette.quiet,
                )
            }
        }
    }
}

/** The radio of the step before, as something that is done. */
@Composable
private fun RadioCard(name: String) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(CardShape)
            .background(if (palette.isDark) palette.soft else Brand.Ink)
            .padding(horizontal = 14.dp, vertical = 12.dp)
            .semantics(mergeDescendants = true) {},
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Badge(R.drawable.ic_radio, Brand.Hollow, Brand.Sun, size = 48.dp)
        Column(Modifier.weight(1f)) {
            Text(name, style = Type.label.copy(fontSize = 17.sp), color = Color.White)
            Text(stringResource(R.string.models_radio_tested), style = Type.small, color = Brand.SoftOnDark)
        }
        Badge(R.drawable.ic_check, Brand.Lamp, Brand.Ink, size = 30.dp)
    }
}

/** Says which language the user speaks, and lets them change it. Each language has its own recognition model. */
@Composable
fun LanguageRow(state: ModelsState, onLanguage: (String) -> Unit) {
    var isChoosing by rememberSaveable { mutableStateOf(false) }
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Column(Modifier.weight(1f)) {
                Text(stringResource(R.string.settings_language), style = Type.small, color = palette.quiet)
                Text(languageName(state.language.ifEmpty { "en" }), style = Type.label, color = palette.ink)
            }
            TextLink(
                stringResource(if (isChoosing) R.string.action_close else R.string.action_change),
                { isChoosing = !isChoosing },
            )
        }
        if (isChoosing) {
            Text(stringResource(R.string.settings_language_why), style = Type.small, color = palette.quiet)
            Column(Modifier.selectableGroup(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                state.hearing.map { (it.model as HearingModel).language }.forEach { language ->
                    ChoiceRow(
                        text = languageName(language),
                        isSelected = language == state.language,
                        onSelect = {
                            onLanguage(language)
                            isChoosing = false
                        },
                    )
                }
            }
        }
    }
}

/** The models that are needed and, with [canDelete], the others that are installed, and how getting them goes. */
@Composable
fun ModelsBlock(state: ModelsState, actions: ModelsActions, canDelete: Boolean) {
    val isBusy = state.download is DownloadState.Active || state.import.isActive
    val others = if (canDelete) state.hearing.filter { it.isInstalled && it != state.currentHearing } else emptyList()
    val shown = listOfNotNull(state.currentHearing, state.voice) + others
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Column(Modifier.fillMaxWidth().border(2.dp, palette.line, NoteShape).padding(horizontal = 14.dp)) {
            shown.forEachIndexed { index, status ->
                if (index > 0) Box(Modifier.fillMaxWidth().height(1.dp).background(palette.line))
                ModelRow(status, canDelete = canDelete && !isBusy, onDelete = { actions.onDelete(status.model) })
            }
            val download = state.download
            if (download is DownloadState.Active) {
                Box(Modifier.fillMaxWidth().height(1.dp).background(palette.line))
                Progress(download.percent, state.missing.sumOf { it.size })
            }
        }
        (state.download as? DownloadState.Failed)?.let { Problem(it.reason) }
        ImportStatus(state.import)
    }
}

@Composable
private fun ModelRow(status: ModelStatus, canDelete: Boolean, onDelete: () -> Unit) {
    val size = Formatter.formatShortFileSize(LocalContext.current, status.model.size)
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Column(Modifier.weight(1f).semantics(mergeDescendants = true) {}) {
            Text(nameOf(status.model), style = Type.label, color = palette.ink)
            Text(size, style = Type.mono.copy(fontWeight = FontWeight(500), fontSize = 14.sp), color = palette.quiet)
            if (!status.isUsable) {
                Text(stringResource(R.string.models_not_usable), style = Type.small, color = palette.bad)
            }
        }
        when {
            status.isInstalled && canDelete -> {
                TextLink(stringResource(R.string.action_delete), onDelete)
            }

            status.isInstalled -> {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Icon(painterResource(R.drawable.ic_check), null, Modifier.size(18.dp), palette.good)
                    Text(
                        stringResource(R.string.models_installed),
                        style = Type.small.copy(fontWeight = FontWeight(700)),
                        color = palette.good,
                    )
                }
            }
        }
    }
}

/** How far the download is, in large numbers: it takes minutes, and people look at it from across the table. */
@Composable
private fun Progress(percent: Int, bytes: Long) {
    val context = LocalContext.current
    val done = Formatter.formatShortFileSize(context, bytes * percent / 100)
    val all = Formatter.formatShortFileSize(context, bytes)
    val spoken = stringResource(R.string.models_downloading, percent)
    Column(
        modifier = Modifier.fillMaxWidth().padding(vertical = 14.dp).clearAndSetSemantics {
            contentDescription = spoken
            progressBarRangeInfo = ProgressBarRangeInfo(percent / 100f, 0f..1f)
        },
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(verticalAlignment = Alignment.Bottom) {
            Text(
                text = stringResource(R.string.models_progress, done, all),
                modifier = Modifier.weight(1f),
                style = Type.mono.copy(fontWeight = FontWeight(500), fontSize = 14.sp),
                color = palette.quiet,
            )
            Text(
                stringResource(R.string.models_percent, percent),
                style = Type.title.copy(fontSize = 26.sp),
                color = palette.ink,
            )
        }
        Box(Modifier.fillMaxWidth().height(12.dp).clip(CircleShape).background(palette.track)) {
            Box(Modifier.fillMaxWidth(percent / 100f).height(12.dp).clip(CircleShape).background(Brand.Teal))
        }
    }
}

@Composable
private fun nameOf(model: Model): String = when (model) {
    is VoiceModel -> stringResource(R.string.models_voice)
    is HearingModel -> stringResource(R.string.models_hearing, languageName(model.language))
}

@Composable
private fun ImportStatus(state: ImportState) {
    if (state.isActive) StatusText(stringResource(R.string.models_importing))
    if (state.installed > 0) {
        StatusText(pluralStringResource(R.plurals.models_imported, state.installed, state.installed))
    }
    if (state.notRecognised > 0) {
        val text = pluralStringResource(R.plurals.models_not_recognised, state.notRecognised, state.notRecognised)
        StatusText(text, isError = true)
    }
    state.problem?.let { Problem(it) }
}

@Composable
private fun Problem(reason: ModelInstallException.Reason) {
    val text = when (reason) {
        ModelInstallException.Reason.NO_SPACE -> R.string.models_error_space
        ModelInstallException.Reason.NETWORK -> R.string.models_error_network
        ModelInstallException.Reason.WRONG_CONTENT -> R.string.models_error_content
        ModelInstallException.Reason.STORAGE -> R.string.models_error_storage
    }
    StatusText(stringResource(text), isError = true)
}
