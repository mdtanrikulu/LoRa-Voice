package com.loravoice.app.ui

import android.os.Bundle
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
import com.loravoice.app.ui.main.MainRoute
import com.loravoice.app.ui.settings.SettingsScreen
import com.loravoice.app.ui.setup.SetupModelsScreen
import com.loravoice.app.ui.setup.SetupPermissionsScreen
import com.loravoice.app.ui.setup.SetupVoiceScreen
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent { LoRaVoiceTheme { Navigation() } }
    }
}

private object Route {
    const val PERMISSIONS = "setup/permissions"
    const val MODELS = "setup/models"
    const val VOICE = "setup/voice"
    const val MAIN = "main"
    const val SETTINGS = "settings"
}

@Composable
private fun Navigation() {
    val store = LocalContext.current.container.settings
    // Nothing is drawn until the settings are read, which takes a few milliseconds.
    val settings by store.settings.collectAsStateWithLifecycle(null)
    val isOnboarded = settings?.isOnboarded ?: return
    val navigation = rememberNavController()
    val scope = rememberCoroutineScope()
    // The second of two quick taps must not close the last screen, which would leave nothing but a blank one.
    val goBack: () -> Unit = { if (navigation.previousBackStackEntry != null) navigation.popBackStack() }
    // Finishing the setup changes the start of the graph, which brings the user to the main screen.
    NavHost(navigation, startDestination = if (isOnboarded) Route.MAIN else Route.PERMISSIONS) {
        composable(Route.PERMISSIONS) {
            SetupPermissionsScreen(onContinue = { navigation.navigate(Route.MODELS) })
        }
        composable(Route.MODELS) {
            SetupModelsScreen(
                onBack = goBack,
                onContinue = { navigation.navigate(Route.VOICE) },
            )
        }
        composable(Route.VOICE) {
            SetupVoiceScreen(
                onBack = goBack,
                onContinue = { scope.launch { store.setOnboarded() } },
            )
        }
        composable(Route.MAIN) { MainRoute(onSettings = { navigation.navigate(Route.SETTINGS) }) }
        composable(Route.SETTINGS) { SettingsScreen(onBack = goBack) }
    }
}
