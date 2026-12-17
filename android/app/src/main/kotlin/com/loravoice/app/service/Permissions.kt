package com.loravoice.app.service

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import androidx.core.content.ContextCompat

/** What the app asks the user for. Permissions for foreground services are granted at installation, not asked for. */
object Permissions {
    /** Without these the app cannot talk to a radio. */
    val BLUETOOTH: List<String> = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        listOf(Manifest.permission.BLUETOOTH_SCAN, Manifest.permission.BLUETOOTH_CONNECT)
    } else {
        // Android 11 and older treat a Bluetooth scan as a way to find out where the phone is.
        listOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION)
    }

    /** Without this messages have to be typed. */
    val MICROPHONE: List<String> = listOf(Manifest.permission.RECORD_AUDIO)

    /** Without this the notification of the running node does not show. */
    val NOTIFICATIONS: List<String> = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        listOf(Manifest.permission.POST_NOTIFICATIONS)
    } else {
        emptyList()
    }

    fun areGranted(context: Context, permissions: List<String>): Boolean = permissions.all {
        ContextCompat.checkSelfPermission(context, it) == PackageManager.PERMISSION_GRANTED
    }
}
