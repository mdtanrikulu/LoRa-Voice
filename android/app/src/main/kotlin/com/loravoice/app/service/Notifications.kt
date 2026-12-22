package com.loravoice.app.service

import android.app.Notification
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import androidx.annotation.StringRes
import androidx.core.app.NotificationChannelCompat
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import com.loravoice.app.R
import com.loravoice.app.models.DownloadState
import com.loravoice.app.node.HostState
import com.loravoice.app.ui.MainActivity
import com.loravoice.app.ui.connectionText
import com.loravoice.radio.RadioState

/** The notifications that Android requires for work in the background. They contain no text of messages. */
object Notifications {
    const val NODE_ID = 1
    const val DOWNLOAD_ID = 2

    private const val NODE_CHANNEL = "node"
    private const val DOWNLOAD_CHANNEL = "download"

    fun createChannels(context: Context) {
        val channels = listOf(
            NODE_CHANNEL to R.string.notification_channel_node,
            DOWNLOAD_CHANNEL to R.string.notification_channel_download,
        ).map { (id, name) ->
            NotificationChannelCompat.Builder(id, NotificationManagerCompat.IMPORTANCE_LOW)
                .setName(context.getString(name))
                .build()
        }
        NotificationManagerCompat.from(context).createNotificationChannelsCompat(channels)
    }

    /** What the notification of the node says. */
    @StringRes
    internal fun nodeText(host: HostState, radio: RadioState?, isHandsFree: Boolean): Int = when {
        host !is HostState.Running || radio !is RadioState.Connected -> connectionText(host, radio)

        // The microphone may be on while nobody looks at the app, and then this is the place that says so.
        isHandsFree -> R.string.notification_hands_free

        else -> R.string.notification_running
    }

    fun node(context: Context, host: HostState, radio: RadioState?, isHandsFree: Boolean): Notification {
        val text = context.getString(nodeText(host, radio, isHandsFree))
        return base(context, NODE_CHANNEL)
            .setContentTitle(context.getString(R.string.notification_node_title))
            .setContentText(text)
            // The whole of a longer explanation shows when the notification is opened.
            .setStyle(NotificationCompat.BigTextStyle().bigText(text))
            .addAction(0, context.getString(R.string.action_stop), command(context, VoiceService.stopIntent(context)))
            .build()
    }

    fun download(context: Context, state: DownloadState): Notification {
        val percent = (state as? DownloadState.Active)?.percent
        return base(context, DOWNLOAD_CHANNEL)
            .setContentTitle(context.getString(R.string.notification_download_title))
            .setProgress(100, percent ?: 0, percent == null)
            .addAction(
                0,
                context.getString(R.string.action_cancel),
                command(context, DownloadService.stopIntent(context)),
            )
            .build()
    }

    private fun base(context: Context, channel: String) = NotificationCompat.Builder(context, channel)
        .setSmallIcon(R.drawable.ic_notification)
        .setOngoing(true)
        .setOnlyAlertOnce(true)
        .setShowWhen(false)
        .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
        .setContentIntent(
            PendingIntent.getActivity(
                context,
                0,
                Intent(context, MainActivity::class.java),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
            ),
        )

    private fun command(context: Context, intent: Intent): PendingIntent =
        PendingIntent.getService(context, 0, intent, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
}
