package com.loravoice.app.ui.voice

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.unit.dp
import com.loravoice.app.R
import com.loravoice.app.ui.CheckRow
import com.loravoice.app.ui.OnLeave
import com.loravoice.app.ui.PermissionCard
import com.loravoice.app.ui.PermissionGroup
import com.loravoice.app.ui.StatusText
import com.loravoice.app.ui.isGranted
import com.loravoice.app.voice.VoiceRecorder

/** Records, replaces and deletes the user's voice. */
@Composable
fun VoiceSection(state: VoiceState, model: VoiceViewModel) {
    // Android silences the microphone of an app that is not visible.
    OnLeave(model::cancel)
    VoiceContent(
        state = state,
        isMicrophoneAllowed = isGranted(PermissionGroup.MICROPHONE),
        onRecord = model::record,
        onFinish = model::finish,
        onCancel = model::cancel,
        onDelete = model::delete,
    )
}

@Composable
fun VoiceContent(
    state: VoiceState,
    isMicrophoneAllowed: Boolean,
    onRecord: () -> Unit,
    onFinish: () -> Unit,
    onCancel: () -> Unit,
    onDelete: () -> Unit,
) {
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text(stringResource(R.string.voice_intro, VoiceRecorder.MIN_SECONDS, VoiceRecorder.MAX_SECONDS))
        Text(stringResource(R.string.voice_risk))
        StatusText(stringResource(if (state.hasVoice) R.string.voice_exists else R.string.voice_none))
        when (val recording = state.recording) {
            is RecordingState.Idle -> {
                recording.problem?.let { StatusText(stringResource(it), isError = true) }
                when {
                    state.availability == VoiceAvailability.UNSUPPORTED -> {
                        Text(stringResource(R.string.voice_not_supported))
                    }

                    state.availability == VoiceAvailability.MODEL_MISSING -> {
                        Text(stringResource(R.string.voice_needs_model))
                    }

                    !isMicrophoneAllowed -> {
                        PermissionCard(PermissionGroup.MICROPHONE)
                    }

                    else -> {
                        StartRecording(state.hasVoice, onRecord)
                    }
                }
                if (state.hasVoice) DeleteVoice(onDelete)
            }

            is RecordingState.Recording -> {
                Recording(recording.progress, onFinish, onCancel)
            }

            RecordingState.Computing -> {
                StatusText(stringResource(R.string.voice_computing))
                LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        }
    }
}

/** Asks for consent before every recording, since the next one may be of somebody else. */
@Composable
private fun StartRecording(hasVoice: Boolean, onRecord: () -> Unit) {
    var hasConsent by remember { mutableStateOf(false) }
    Text(stringResource(R.string.voice_read_aloud))
    CheckRow(stringResource(R.string.voice_consent), hasConsent) { hasConsent = it }
    Button(onRecord, enabled = hasConsent) {
        Text(stringResource(if (hasVoice) R.string.voice_record_again else R.string.voice_record))
    }
}

@Composable
private fun Recording(progress: VoiceRecorder.Progress, onFinish: () -> Unit, onCancel: () -> Unit) {
    StatusText(stringResource(R.string.voice_recording))
    Text(stringResource(R.string.voice_seconds, progress.seconds, VoiceRecorder.MIN_SECONDS))
    // Shows that the microphone works. It says nothing to somebody who cannot see it.
    LinearProgressIndicator({ progress.level }, Modifier.fillMaxWidth().clearAndSetSemantics {})
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(onFinish, enabled = progress.seconds >= VoiceRecorder.MIN_SECONDS) {
            Text(stringResource(R.string.voice_finish))
        }
        OutlinedButton(onCancel) { Text(stringResource(R.string.action_cancel)) }
    }
}

@Composable
private fun DeleteVoice(onDelete: () -> Unit) {
    var isAsking by rememberSaveable { mutableStateOf(false) }
    OutlinedButton({ isAsking = true }) { Text(stringResource(R.string.voice_delete)) }
    if (isAsking) {
        AlertDialog(
            onDismissRequest = { isAsking = false },
            text = { Text(stringResource(R.string.voice_delete_question)) },
            confirmButton = {
                TextButton({
                    isAsking = false
                    onDelete()
                }) { Text(stringResource(R.string.action_delete)) }
            },
            dismissButton = { TextButton({ isAsking = false }) { Text(stringResource(R.string.action_cancel)) } },
        )
    }
}
