package com.loravoice.app

import android.app.Application
import android.content.Context
import com.loravoice.app.service.Notifications
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

class LoRaVoiceApp : Application() {
    lateinit var container: AppContainer
        private set

    override fun onCreate() {
        super.onCreate()
        container = AppContainer(this)
        Notifications.createChannels(this)
        CoroutineScope(SupervisorJob() + Dispatchers.Main).launch { container.ownVoice.load() }
    }
}

val Context.container: AppContainer get() = (applicationContext as LoRaVoiceApp).container
