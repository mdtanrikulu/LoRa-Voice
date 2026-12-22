package com.loravoice.app.ui

import android.os.Bundle
import android.text.format.Formatter
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import com.loravoice.app.container
import com.loravoice.app.ui.main.PeopleRoute
import com.loravoice.app.ui.main.TalkRoute
import com.loravoice.app.ui.settings.SettingsRoute
import com.loravoice.app.ui.setup.ModelsRoute
import com.loravoice.app.ui.setup.RadioRoute
import com.loravoice.app.ui.setup.WelcomeScreen
import com.loravoice.app.ui.voice.PROFILE_BYTES
import com.loravoice.app.ui.voice.VoiceRoute
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent { LoRaVoiceTheme { Navigation() } }
    }
}

private object Route {
    const val WELCOME = "welcome"
    const val SETUP_RADIO = "setup/radio"
    const val SETUP_MODELS = "setup/models"
    const val SETUP_VOICE = "setup/voice"
    const val TALK = "talk"
    const val PEOPLE = "people"
    const val SETTINGS = "settings"
    const val RADIO = "radio"
    const val MODELS = "models"
    const val VOICE = "voice"
}

@Composable
private fun Navigation() {
    val context = LocalContext.current
    val store = context.container.settings
    // Nothing is drawn until the settings are read, which takes a few milliseconds.
    val settings by store.settings.collectAsStateWithLifecycle(null)
    val isOnboarded = settings?.isOnboarded ?: return
    val radioName = settings?.radio?.let { it.name?.ifBlank { null } ?: it.address }
    val navigation = rememberNavController()
    val scope = rememberCoroutineScope()
    // The second of two quick taps must not close the last screen, which would leave nothing but a blank one.
    val goBack: () -> Unit = { if (navigation.previousBackStackEntry != null) navigation.popBackStack() }
    // A step that is opened twice by two quick taps would have to be left twice.
    val go: (String) -> Unit = { navigation.navigate(it) { launchSingleTop = true } }
    // Finishing the setup changes the start of the graph, which brings the user to where they talk.
    NavHost(navigation, startDestination = if (isOnboarded) Route.TALK else Route.WELCOME) {
        composable(Route.WELCOME) {
            val catalog = context.container.catalog
            val bytes = catalog.voice.size + catalog.hearing(settings?.language.orEmpty()).size
            val size = Formatter.formatShortFileSize(context, bytes)
            WelcomeScreen(size, PROFILE_BYTES, onStart = { go(Route.SETUP_RADIO) })
        }
        composable(Route.SETUP_RADIO) {
            RadioRoute(isSetup = true, onDone = { go(Route.SETUP_MODELS) }, onLeave = { go(Route.SETUP_MODELS) })
        }
        composable(Route.SETUP_MODELS) {
            ModelsRoute(isSetup = true, radioName = radioName, onContinue = { go(Route.SETUP_VOICE) })
        }
        composable(Route.SETUP_VOICE) {
            VoiceRoute(isSetup = true, onDone = { scope.launch { store.setOnboarded() } })
        }
        composable(Route.TALK) {
            TalkRoute(
                onRadio = { go(Route.RADIO) },
                onModels = { go(Route.MODELS) },
                onPeople = { go(Route.PEOPLE) },
                onSettings = { go(Route.SETTINGS) },
            )
        }
        composable(Route.PEOPLE) { PeopleRoute(onBack = goBack) }
        composable(Route.SETTINGS) {
            SettingsRoute(onBack = goBack, onVoice = { go(Route.VOICE) }, onRadio = { go(Route.RADIO) })
        }
        composable(Route.RADIO) { RadioRoute(isSetup = false, onDone = goBack, onLeave = goBack) }
        composable(Route.MODELS) { ModelsRoute(isSetup = false, radioName = null, onContinue = goBack) }
        composable(Route.VOICE) { VoiceRoute(isSetup = false, onDone = goBack) }
    }
}
