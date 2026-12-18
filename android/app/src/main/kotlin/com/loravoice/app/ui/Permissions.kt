package com.loravoice.app.ui

import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.annotation.StringRes
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import com.loravoice.app.R
import com.loravoice.app.service.Permissions

/**
 * A permission as the user sees it. Android may call it by several names. The app asks for each where it is needed:
 * for Bluetooth when it looks for a radio, for the microphone when the user wants to record or to talk.
 */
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
}

/** Whether a permission is granted, as it changes: the user can also do that in the Android settings. */
@Composable
fun isGranted(group: PermissionGroup): Boolean {
    val context = LocalContext.current
    var resumed by remember { mutableIntStateOf(0) }
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) { resumed++ }
    return remember(resumed) { Permissions.areGranted(context, group.names) }
}

/** Opens the page of this app in the Android settings, where a permission that was refused can be granted. */
fun openAppSettings(context: Context) {
    val details = Settings.ACTION_APPLICATION_DETAILS_SETTINGS
    context.startActivity(Intent(details, Uri.fromParts("package", context.packageName, null)))
}

/** Whether Bluetooth is switched on, as it changes. A phone that does not tell is taken to have it on. */
@Composable
fun isBluetoothOn(): Boolean {
    val context = LocalContext.current
    val adapter = remember(context) { context.getSystemService(BluetoothManager::class.java)?.adapter }
    val read = {
        try {
            adapter?.isEnabled != false
        } catch (_: SecurityException) {
            true
        }
    }
    var isOn by remember { mutableStateOf(read()) }
    DisposableEffect(context) {
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(context: Context, intent: Intent) {
                isOn = read()
            }
        }
        val changes = IntentFilter(BluetoothAdapter.ACTION_STATE_CHANGED)
        ContextCompat.registerReceiver(context, receiver, changes, ContextCompat.RECEIVER_NOT_EXPORTED)
        onDispose { context.unregisterReceiver(receiver) }
    }
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) { isOn = read() }
    return isOn
}
