package com.loravoice.app.ui.main

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import com.loravoice.app.R
import com.loravoice.app.ui.PermissionCard
import com.loravoice.app.ui.PermissionGroup
import com.loravoice.app.ui.StatusText
import com.loravoice.app.ui.TouchTarget
import com.loravoice.app.ui.isGranted
import com.loravoice.radio.NearbyRadio

/** Lets the user pick one of the radios nearby. */
@Composable
fun RadioDialog(
    nearby: NearbyRadios,
    onRetry: () -> Unit,
    onChoose: (NearbyRadio) -> Unit,
    onDismiss: () -> Unit,
) {
    val isAllowed = isGranted(PermissionGroup.BLUETOOTH)
    LaunchedEffect(isAllowed) { if (isAllowed && nearby.hasFailed) onRetry() }
    AlertDialog(
        onDismissRequest = onDismiss,
        confirmButton = { TextButton(onDismiss) { Text(stringResource(R.string.action_close)) } },
        dismissButton = {
            if (nearby.hasFailed) TextButton(onRetry) { Text(stringResource(R.string.action_retry)) }
        },
        title = { Text(stringResource(R.string.radio_dialog_title)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                if (!isAllowed) {
                    PermissionCard(PermissionGroup.BLUETOOTH)
                } else if (nearby.hasFailed) {
                    StatusText(stringResource(R.string.radio_scan_failed), isError = true)
                } else {
                    StatusText(stringResource(R.string.radio_scanning))
                    LinearProgressIndicator(Modifier.fillMaxWidth())
                }
                nearby.radios.forEach { RadioRow(it, onChoose) }
            }
        },
    )
}

@Composable
private fun RadioRow(radio: NearbyRadio, onChoose: (NearbyRadio) -> Unit) {
    Column(
        Modifier
            .fillMaxWidth()
            .clickable(role = Role.Button) { onChoose(radio) }
            .heightIn(min = TouchTarget)
            .padding(vertical = 8.dp),
    ) {
        Text(radio.name ?: stringResource(R.string.radio_unnamed), style = MaterialTheme.typography.titleMedium)
        val signal = radio.signalDbm?.let { stringResource(R.string.radio_signal, it) }
        Text(listOfNotNull(radio.address, signal).joinToString(), style = MaterialTheme.typography.bodySmall)
    }
}
