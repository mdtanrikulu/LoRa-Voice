package com.loravoice.app.service

import android.annotation.SuppressLint
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationManagerCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import com.loravoice.app.container
import com.loravoice.app.node.HostState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.launch

/**
 * Keeps the node running while the app is not on the screen.
 *
 * Android lets a service use the microphone in the background only if it was started while the app was visible. A
 * service that the system restarts later does not have that right, and from Android 14 on it would crash. Therefore
 * the service is not sticky, and starts only from [start].
 */
class VoiceService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var node: Job? = null
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
        } else if (node == null) {
            startNode()
        }
        return START_NOT_STICKY
    }

    private fun startNode() {
        val withMicrophone = Permissions.areGranted(this, Permissions.MICROPHONE)
        try {
            enterForeground(withMicrophone)
        } catch (e: RuntimeException) {
            // SecurityException or ForegroundServiceStartNotAllowedException: the app lost a permission or went to
            // the background in the moment of starting.
            Log.w(TAG, "Android does not allow the service now", e)
            stopSelf()
            return
        }
        keepAwake()
        node = scope.launch {
            launch { updateNotification() }
            container.host.run(withMicrophone)
            stopSelf()
        }
    }

    private fun enterForeground(withMicrophone: Boolean) {
        val types =
            when {
                Build.VERSION.SDK_INT < Build.VERSION_CODES.Q -> {
                    0
                }

                // The microphone type came with Android 11, and may not even be named without the permission.
                Build.VERSION.SDK_INT < Build.VERSION_CODES.R || !withMicrophone -> {
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE
                }

                else -> {
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE or
                        ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                }
            }
        val notification = Notifications.node(this, HostState.Starting, radio = null, isHandsFree = false)
        ServiceCompat.startForeground(this, Notifications.NODE_ID, notification, types)
    }

    /**
     * Radio packets wake the phone only for a moment, while answers, retries and speech need it for seconds. Recording
     * keeps the processor busy all the time anyway.
     */
    @SuppressLint("WakelockTimeout") // ends with the service, which the user sees and can stop
    private fun keepAwake() {
        wakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "LoRaVoice:node")
            .apply { acquire() }
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    @SuppressLint("MissingPermission") // without it Android hides the notification, and nothing else happens
    private suspend fun updateNotification() {
        container.host.state.flatMapLatest { host ->
            if (host is HostState.Running) {
                combine(host.radio.state, host.node.talk) { radio, talk -> Triple(host, radio, talk.isHandsFree) }
            } else {
                flowOf(Triple(host, null, false))
            }
        }.distinctUntilChanged().collect { (host, radio, isHandsFree) ->
            val notification = Notifications.node(this, host, radio, isHandsFree)
            NotificationManagerCompat.from(this).notify(Notifications.NODE_ID, notification)
        }
    }

    override fun onDestroy() {
        scope.cancel()
        wakeLock?.release()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "LoRaVoice"
        private const val ACTION_STOP = "com.loravoice.app.STOP_NODE"

        /** Starts the node. Call only while the app is visible and Bluetooth is allowed. */
        fun start(context: Context) {
            ContextCompat.startForegroundService(context, Intent(context, VoiceService::class.java))
        }

        fun stop(context: Context) {
            context.stopService(Intent(context, VoiceService::class.java))
        }

        fun stopIntent(context: Context): Intent = Intent(context, VoiceService::class.java).setAction(ACTION_STOP)
    }
}
