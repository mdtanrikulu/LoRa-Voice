package com.loravoice.app.service

import android.annotation.SuppressLint
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationManagerCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import com.loravoice.app.container
import com.loravoice.app.models.DownloadState
import com.loravoice.app.models.Model
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/** Downloads models, which takes minutes, also while the app is not on the screen. */
class DownloadService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var download: Job? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val names = intent?.getStringArrayExtra(EXTRA_MODELS)
        if (names == null) {
            stopSelf()
        } else if (download == null) {
            start(names)
        }
        return START_NOT_STICKY
    }

    private fun start(names: Array<String>) {
        val type = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        } else {
            0
        }
        try {
            val notification = Notifications.download(this, DownloadState.Idle)
            ServiceCompat.startForeground(this, Notifications.DOWNLOAD_ID, notification, type)
        } catch (e: RuntimeException) {
            Log.w(TAG, "Android does not allow the service now", e)
            stopSelf()
            return
        }
        val catalog = container.catalog
        val models = (catalog.hearing + catalog.voice).filter { it.name in names }
        download = scope.launch {
            launch { updateNotification() }
            container.installer.install(models)
            stopSelf()
        }
    }

    @SuppressLint("MissingPermission") // without it Android hides the notification, and nothing else happens
    private suspend fun updateNotification() {
        container.installer.state.collect {
            if (it !is DownloadState.Active) return@collect
            NotificationManagerCompat.from(this)
                .notify(Notifications.DOWNLOAD_ID, Notifications.download(this, it))
        }
    }

    /** Android 15 stops this kind of service after six hours in a day. The next start continues the download. */
    override fun onTimeout(startId: Int, fgsType: Int) = stopSelf()

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "LoRaVoice"
        private const val EXTRA_MODELS = "models"

        /** Call only while the app is visible. */
        fun start(context: Context, models: List<Model>) {
            val intent = Intent(context, DownloadService::class.java)
                .putExtra(EXTRA_MODELS, models.map { it.name }.toTypedArray())
            ContextCompat.startForegroundService(context, intent)
        }

        fun stop(context: Context) {
            context.stopService(Intent(context, DownloadService::class.java))
        }

        fun stopIntent(context: Context): Intent = Intent(context, DownloadService::class.java)
    }
}
