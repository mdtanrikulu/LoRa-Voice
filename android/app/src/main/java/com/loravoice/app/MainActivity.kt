package com.loravoice.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat

/**
 * Main activity — handles permissions and controls the VoiceService.
 *
 * The actual voice pipeline runs in VoiceService (foreground service).
 * This activity only provides a start/stop toggle and status display.
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "MainActivity"

        private val REQUIRED_PERMISSIONS = buildList {
            add(Manifest.permission.RECORD_AUDIO)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                add(Manifest.permission.BLUETOOTH_CONNECT)
                add(Manifest.permission.BLUETOOTH_SCAN)
            }
            add(Manifest.permission.ACCESS_FINE_LOCATION)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                add(Manifest.permission.POST_NOTIFICATIONS)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                add(Manifest.permission.FOREGROUND_SERVICE_MICROPHONE)
            }
        }.toTypedArray()
    }

    private var serviceRunning = false
    private lateinit var toggleButton: Button
    private lateinit var statusText: TextView

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { results ->
        val allGranted = results.values.all { it }
        if (allGranted) {
            Log.i(TAG, "All permissions granted")
            startVoiceService()
        } else {
            val denied = results.filter { !it.value }.keys
            Log.w(TAG, "Permissions denied: $denied")
            statusText.text = "Permissions required: ${denied.joinToString()}"
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // simple layout — no XML inflation needed for two views
        val layout = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setPadding(48, 48, 48, 48)
        }

        statusText = TextView(this).apply {
            text = "LoRa Voice — Stopped"
            textSize = 18f
        }
        layout.addView(statusText, android.widget.LinearLayout.LayoutParams(
            android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
            android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { bottomMargin = 32 })

        toggleButton = Button(this).apply {
            text = "Start"
            setOnClickListener { onToggle() }
        }
        layout.addView(toggleButton)

        setContentView(layout)
    }

    private fun onToggle() {
        if (serviceRunning) {
            stopVoiceService()
        } else {
            if (hasPermissions()) {
                startVoiceService()
            } else {
                permissionLauncher.launch(REQUIRED_PERMISSIONS)
            }
        }
    }

    private fun hasPermissions(): Boolean =
        REQUIRED_PERMISSIONS.all {
            ContextCompat.checkSelfPermission(this, it) == PackageManager.PERMISSION_GRANTED
        }

    private fun startVoiceService() {
        val intent = Intent(this, VoiceService::class.java).apply {
            putExtra(VoiceService.EXTRA_MODEL_DIR,
                "${filesDir.absolutePath}/moonshine")
            putExtra(VoiceService.EXTRA_CHECKPOINT_DIR,
                "${filesDir.absolutePath}/fish-speech")
            putExtra(VoiceService.EXTRA_REFERENCE_AUDIO,
                "${filesDir.absolutePath}/voice.wav")
            putExtra(VoiceService.EXTRA_SEND_LATENTS, true)
        }

        ContextCompat.startForegroundService(this, intent)
        serviceRunning = true
        toggleButton.text = "Stop"
        statusText.text = "LoRa Voice — Running"
        Log.i(TAG, "Service started")
    }

    private fun stopVoiceService() {
        stopService(Intent(this, VoiceService::class.java))
        serviceRunning = false
        toggleButton.text = "Start"
        statusText.text = "LoRa Voice — Stopped"
        Log.i(TAG, "Service stopped")
    }
}
