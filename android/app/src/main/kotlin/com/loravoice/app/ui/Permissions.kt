package com.loravoice.app.ui

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.StringRes
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import com.loravoice.app.R
import com.loravoice.app.service.Permissions

/** A permission as the user sees it. Android may call it by several names. */
enum class PermissionGroup(
    @StringRes val title: Int,
    @StringRes val reason: Int,
    val names: List<String>,
) {
    BLUETOOTH(
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            R.string.permission_bluetooth
        } else {
            R.string.permission_location
        },
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            R.string.permission_bluetooth_why
        } else {
            R.string.permission_location_why
        },
        Permissions.BLUETOOTH,
    ),
    MICROPHONE(R.string.permission_microphone, R.string.permission_microphone_why, Permissions.MICROPHONE),
    NOTIFICATIONS(
        R.string.permission_notifications,
        R.string.permission_notifications_why,
        Permissions.NOTIFICATIONS,
    ),
}

/** Whether a permission is granted, as it changes: the user can also do that in the Android settings. */
@Composable
fun isGranted(group: PermissionGroup): Boolean {
    val context = LocalContext.current
    var resumed by remember { mutableIntStateOf(0) }
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) { resumed++ }
    return remember(resumed) { Permissions.areGranted(context, group.names) }
}

/** Explains a permission and asks for it. */
@Composable
fun PermissionCard(group: PermissionGroup) {
    if (group.names.isEmpty()) return
    val context = LocalContext.current
    var wasRefused by rememberSaveable { mutableStateOf(false) }
    val request = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { results ->
        wasRefused = results.isNotEmpty() && !results.values.all { it }
    }
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(group.title), style = MaterialTheme.typography.titleMedium)
            Text(stringResource(group.reason))
            if (isGranted(group)) {
                StatusText(stringResource(R.string.permission_granted))
            } else {
                Button({ request.launch(group.names.toTypedArray()) }) { Text(stringResource(R.string.action_allow)) }
                if (wasRefused) {
                    Text(stringResource(R.string.permission_in_settings))
                    TextButton({
                        val details = Settings.ACTION_APPLICATION_DETAILS_SETTINGS
                        context.startActivity(Intent(details, Uri.fromParts("package", context.packageName, null)))
                    }) { Text(stringResource(R.string.permission_open_settings)) }
                }
            }
        }
    }
}
