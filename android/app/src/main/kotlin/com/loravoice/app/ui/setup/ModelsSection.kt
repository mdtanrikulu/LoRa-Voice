package com.loravoice.app.ui.setup

import android.text.format.Formatter
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.loravoice.app.R
import com.loravoice.app.models.DownloadState
import com.loravoice.app.models.HearingModel
import com.loravoice.app.models.Model
import com.loravoice.app.models.ModelInstallException
import com.loravoice.app.models.VoiceModel
import com.loravoice.app.service.DownloadService
import com.loravoice.app.ui.StatusText
import java.util.Locale

/** The name of a language in the language of the phone. */
fun languageName(code: String): String = Locale.forLanguageTag(code).getDisplayLanguage(Locale.getDefault())
    .replaceFirstChar { it.titlecase(Locale.getDefault()) }

/** Shows the models that are needed and those installed, and gets missing ones. */
@Composable
fun ModelsSection(state: ModelsState, model: ModelsViewModel) {
    val context = LocalContext.current
    val chooseFiles = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) {
        model.import(context.contentResolver, it)
    }
    val isBusy = state.download is DownloadState.Active || state.import.isActive
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        val others = state.hearing.filter { it.isInstalled && it != state.currentHearing }
        for (status in listOfNotNull(state.voice, state.currentHearing) + others) {
            ModelRow(status, canDelete = !isBusy, onDelete = { model.delete(status.model) })
        }
        when (val download = state.download) {
            is DownloadState.Active -> {
                Text(stringResource(R.string.models_downloading, download.percent))
                LinearProgressIndicator({ download.percent / 100f }, Modifier.fillMaxWidth())
                OutlinedButton({ DownloadService.stop(context) }) { Text(stringResource(R.string.action_cancel)) }
            }

            is DownloadState.Failed -> {
                Problem(download.reason)
            }

            DownloadState.Idle -> {}
        }
        ImportStatus(state.import)
        if (!isBusy) {
            val missing = state.missing
            if (missing.isNotEmpty()) {
                val size = Formatter.formatShortFileSize(context, missing.sumOf { it.size })
                Button({ DownloadService.start(context, missing) }) {
                    Text(stringResource(R.string.models_download, size))
                }
                Text(stringResource(R.string.models_data_warning), style = MaterialTheme.typography.bodySmall)
            }
            OutlinedButton({ chooseFiles.launch(arrayOf("*/*")) }) {
                Text(stringResource(R.string.models_import))
            }
        }
    }
}

@Composable
private fun ModelRow(status: ModelStatus, canDelete: Boolean, onDelete: () -> Unit) {
    val size = Formatter.formatShortFileSize(LocalContext.current, status.model.size)
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(nameOf(status.model), style = MaterialTheme.typography.bodyLarge)
            Text(
                text = when {
                    status.isInstalled -> stringResource(R.string.models_installed, size)
                    status.isUsable -> stringResource(R.string.models_missing, size)
                    else -> stringResource(R.string.models_not_usable)
                },
                style = MaterialTheme.typography.bodySmall,
            )
        }
        if (status.isInstalled && canDelete) {
            TextButton(onDelete) { Text(stringResource(R.string.action_delete)) }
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
    if (state.isActive) {
        StatusText(stringResource(R.string.models_importing))
        LinearProgressIndicator(Modifier.fillMaxWidth())
    }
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
