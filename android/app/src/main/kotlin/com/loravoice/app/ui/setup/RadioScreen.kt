package com.loravoice.app.ui.setup

import android.bluetooth.BluetoothAdapter
import android.content.ActivityNotFoundException
import android.content.Intent
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.net.toUri
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.loravoice.app.R
import com.loravoice.app.service.Permissions
import com.loravoice.app.ui.Badge
import com.loravoice.app.ui.Brand
import com.loravoice.app.ui.BrandButton
import com.loravoice.app.ui.ButtonKind
import com.loravoice.app.ui.ChoiceRow
import com.loravoice.app.ui.Note
import com.loravoice.app.ui.PermissionGroup
import com.loravoice.app.ui.RadioScene
import com.loravoice.app.ui.SignalBars
import com.loravoice.app.ui.StatusText
import com.loravoice.app.ui.StepBars
import com.loravoice.app.ui.StepPage
import com.loravoice.app.ui.TextLink
import com.loravoice.app.ui.TitleBlock
import com.loravoice.app.ui.Type
import com.loravoice.app.ui.appViewModel
import com.loravoice.app.ui.isBluetoothOn
import com.loravoice.app.ui.isGranted
import com.loravoice.app.ui.openAppSettings
import com.loravoice.app.ui.palette
import com.loravoice.radio.NearbyRadio
import com.loravoice.radio.RadioProblem
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.emptyFlow

/** What the radio screen shows. */
data class RadioScreenState(
    /** As a step of the setup, and not to choose another radio later. */
    val isSetup: Boolean,
    /** The app may look for radios. */
    val isAllowed: Boolean = true,
    /** The user said no when asked, so that asking again may show nothing. */
    val wasRefused: Boolean = false,
    val isBluetoothOn: Boolean = true,
    val nearby: NearbyRadios = NearbyRadios(),
    /** It has looked for a while without finding anything, or has tried for a while to connect. */
    val isSlow: Boolean = false,
    /** The address of the radio that is marked in the list. */
    val chosen: String? = null,
    val trial: TrialState = TrialState.Idle,
)

class RadioActions(
    val onAllow: () -> Unit = {},
    val onAndroidSettings: () -> Unit = {},
    val onBluetooth: () -> Unit = {},
    val onLookAgain: () -> Unit = {},
    val onHelp: () -> Unit = {},
    val onChoose: (NearbyRadio) -> Unit = {},
    val onConnect: (NearbyRadio) -> Unit = {},
    val onCancel: () -> Unit = {},
    val onDone: () -> Unit = {},
    /** Goes on without a radio, or back without another one. Null if there is no such way. */
    val onLeave: (() -> Unit)? = null,
)

/** How long to look or to try before the screen says that something may be wrong. */
private const val PATIENCE_MILLIS = 8_000L

/**
 * Finds the radio, tells what to do if none shows up, and connects to the one that is chosen.
 *
 * @param onDone called when a radio is connected and the user goes on.
 * @param onLeave called when the user goes on or back without choosing one.
 */
@Composable
fun RadioRoute(isSetup: Boolean, onDone: () -> Unit, onLeave: () -> Unit) {
    val model = appViewModel(::RadioViewModel)
    val context = LocalContext.current
    val isAllowed = isGranted(PermissionGroup.BLUETOOTH)
    val isOn = isBluetoothOn()
    val trial by model.trial.collectAsStateWithLifecycle()
    var isLeaving by remember { mutableStateOf(false) }
    // Looking without the permission fails, and Android allows only a few searches in half a minute. Looking while
    // connecting slows the connection down. The radios that were found stay on the screen meanwhile.
    val isLooking = isAllowed && trial == TrialState.Idle && !isLeaving
    val radios = remember(isLooking) { if (isLooking) model.nearby else emptyFlow() }
    val nearby by radios.collectAsStateWithLifecycle(NearbyRadios())
    // A search that failed because Bluetooth was off does not start again by itself.
    var wasOn by remember { mutableStateOf(isOn) }
    LaunchedEffect(isOn) {
        if (isOn && !wasOn) model.scanAgain()
        wasOn = isOn
    }
    var wasRefused by rememberSaveable { mutableStateOf(false) }
    var chosen by rememberSaveable { mutableStateOf<String?>(null) }
    var attempt by rememberSaveable { mutableIntStateOf(0) }
    var isSlow by remember { mutableStateOf(false) }
    LaunchedEffect(attempt, trial is TrialState.Connecting, isAllowed, isOn) {
        isSlow = false
        delay(PATIENCE_MILLIS)
        isSlow = true
    }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { results ->
        wasRefused = results.isNotEmpty() && !results.values.all { it }
    }
    val switchOn = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) {}
    RadioScreen(
        state = RadioScreenState(
            isSetup = isSetup,
            isAllowed = isAllowed,
            wasRefused = wasRefused,
            isBluetoothOn = isOn,
            nearby = nearby,
            isSlow = isSlow,
            // With one radio in reach there is nothing to choose.
            chosen = chosen ?: nearby.radios.singleOrNull()?.address,
            trial = trial,
        ),
        actions = RadioActions(
            onAllow = { ask.launch(Permissions.BLUETOOTH.toTypedArray()) },
            onAndroidSettings = { openAppSettings(context) },
            onBluetooth = {
                try {
                    // Android asks the user itself. Without the permission it refuses, and its settings are next best.
                    switchOn.launch(Intent(BluetoothAdapter.ACTION_REQUEST_ENABLE))
                } catch (_: SecurityException) {
                    context.startActivity(Intent(Settings.ACTION_BLUETOOTH_SETTINGS))
                } catch (_: ActivityNotFoundException) {
                    context.startActivity(Intent(Settings.ACTION_BLUETOOTH_SETTINGS))
                }
            },
            onLookAgain = {
                attempt++
                model.scanAgain()
            },
            onHelp = {
                try {
                    context.startActivity(Intent(Intent.ACTION_VIEW, GETTING_STARTED.toUri()))
                } catch (_: ActivityNotFoundException) {
                    // A phone without a browser. The radio's own instructions have to do.
                }
            },
            onChoose = { chosen = it.address },
            onConnect = model::connect,
            onCancel = model::cancel,
            onDone = {
                isLeaving = true
                onDone()
            },
            onLeave = {
                isLeaving = true
                model.cancel()
                onLeave()
            },
        ),
    )
}

private const val GETTING_STARTED = "https://meshtastic.org/docs/getting-started/"

@Composable
fun RadioScreen(state: RadioScreenState, actions: RadioActions) {
    val trial = state.trial
    val found = state.nearby.radios
    val isSearching = state.isAllowed && state.isBluetoothOn && trial == TrialState.Idle && found.isEmpty()
    val lamp = when {
        trial is TrialState.Works -> Brand.Lamp
        trial is TrialState.Fails -> Brand.Signal
        trial is TrialState.Connecting || found.isNotEmpty() -> Brand.Sun
        else -> Color(0xFF31474C)
    }
    // The list needs the room that the rings take while nothing is found.
    val height = if (isSearching || trial is TrialState.Connecting) 250.dp else 190.dp
    StepPage(
        scene = { Scene(height, lamp, isSearching || trial is TrialState.Connecting) },
        buttons = {
            when {
                trial is TrialState.Connecting -> Connecting(actions)
                trial is TrialState.Works -> Works(state, actions)
                trial is TrialState.Fails -> Fails(trial, actions)
                !state.isAllowed -> NotAllowed(state, actions)
                found.isEmpty() -> NothingFound(state, actions)
                else -> Found(state, actions)
            }
        },
    ) {
        if (state.isSetup) StepBars(0)
        when {
            trial is TrialState.Connecting -> {
                TitleBlock(stringResource(R.string.radio_connecting_title, nameOf(trial.radio)), null)
                val progress = if (state.isSlow) R.string.radio_connecting_slow else R.string.radio_connecting_text
                StatusText(stringResource(progress), color = palette.quiet)
                Note(R.drawable.ic_key, stringResource(R.string.radio_pin))
            }

            trial is TrialState.Works -> {
                TitleBlock(stringResource(R.string.radio_works_title, nameOf(trial.radio)), null)
                StatusText(stringResource(R.string.radio_works_text), color = palette.quiet)
            }

            trial is TrialState.Fails -> {
                TitleBlock(stringResource(R.string.radio_fails_title, nameOf(trial.radio)), null)
                val problem = when (trial.problem) {
                    RadioProblem.FIRMWARE_TOO_OLD -> R.string.status_radio_firmware
                    RadioProblem.UNREACHABLE -> R.string.radio_fails_text
                }
                StatusText(stringResource(problem), color = palette.quiet)
            }

            !state.isAllowed -> {
                val group = PermissionGroup.BLUETOOTH
                TitleBlock(
                    stringResource(R.string.radio_allow_title, stringResource(group.title)),
                    stringResource(group.reason),
                )
                if (state.wasRefused) Note(R.drawable.ic_warning, stringResource(R.string.permission_in_settings))
            }

            found.isEmpty() -> {
                val isPatient = state.isSlow || !state.isBluetoothOn || state.nearby.hasFailed
                if (isPatient) {
                    StatusBlock(stringResource(R.string.radio_none_title), stringResource(R.string.radio_none_text))
                } else {
                    val advice = stringResource(R.string.radio_searching_text)
                    StatusBlock(stringResource(R.string.radio_searching_title), advice)
                }
                Checklist(state, actions)
            }

            else -> {
                TitleBlock(stringResource(R.string.radio_found_title), stringResource(R.string.radio_found_text))
                Column(Modifier.selectableGroup(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    for (radio in found) {
                        ChoiceRow(
                            text = nameOf(radio),
                            isSelected = radio.address == state.chosen,
                            onSelect = { actions.onChoose(radio) },
                            detail = detailOf(radio),
                            leading = { SignalBars(signalStrength(radio.signalDbm)) },
                        )
                    }
                }
                Note(R.drawable.ic_key, stringResource(R.string.radio_pin))
            }
        }
    }
}

/** The picture reaches up behind the clock, and the radio stands below it. */
@Composable
private fun Scene(height: Dp, lamp: Color, isSearching: Boolean) {
    val clock = WindowInsets.statusBars.asPaddingValues().calculateTopPadding()
    Box(Modifier.fillMaxWidth().height(height + clock).background(palette.sky)) {
        RadioScene(lamp, isSearching, Modifier.fillMaxWidth().height(height + clock))
    }
}

/** A title that a screen reader reads out when it changes, since finding nothing is news too. */
@Composable
private fun StatusBlock(title: String, text: String) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        StatusText(title, style = Type.title)
        Text(text, style = Type.body, color = palette.quiet)
    }
}

@Composable
private fun Checklist(state: RadioScreenState, actions: RadioActions) {
    Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
        Check(number = 1, R.string.radio_check_on, R.string.radio_check_on_text)
        Check(number = 2, R.string.radio_check_free, R.string.radio_check_free_text)
        when {
            !state.isBluetoothOn -> {
                Check(number = 3, R.string.radio_bluetooth_off, R.string.radio_bluetooth_off_text) {
                    BrandButton(stringResource(R.string.radio_bluetooth_switch), actions.onBluetooth)
                }
            }

            state.nearby.hasFailed -> {
                Check(number = 3, R.string.radio_scan_refused, R.string.radio_scan_refused_text)
            }

            else -> {
                Check(number = null, R.string.radio_bluetooth_on, R.string.radio_bluetooth_on_text)
            }
        }
    }
}

/** A thing to check, with its number, or with a tick if it is fine. */
@Composable
private fun Check(number: Int?, head: Int, text: Int, action: (@Composable () -> Unit)? = null) {
    Row(Modifier.semantics(mergeDescendants = true) {}, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        if (number == null) {
            Badge(R.drawable.ic_check, Brand.Green, Color.White)
        } else {
            Box(Modifier.size(40.dp).clip(CircleShape).background(palette.soft), Alignment.Center) {
                Text(
                    number.toString(),
                    style = Type.label.copy(fontSize = 18.sp, fontWeight = FontWeight(850)),
                    color = palette.ink,
                )
            }
        }
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(stringResource(head), style = Type.label, color = palette.ink)
            Text(stringResource(text), style = Type.body.copy(fontSize = 15.sp), color = palette.quiet)
            if (action != null) {
                Box(Modifier.height(6.dp))
                action()
            }
        }
    }
}

@Composable
private fun nameOf(radio: NearbyRadio): String = radio.name?.ifBlank { null } ?: stringResource(R.string.radio_unnamed)

@Composable
private fun detailOf(radio: NearbyRadio): String {
    val text = when (signalStrength(radio.signalDbm)) {
        0 -> return shortAddress(radio.address)
        4 -> R.string.radio_signal_strong
        3 -> R.string.radio_signal_good
        else -> R.string.radio_signal_weak
    }
    return stringResource(text, shortAddress(radio.address))
}

@Composable
private fun ColumnScope.NotAllowed(state: RadioScreenState, actions: RadioActions) {
    BrandButton(stringResource(R.string.action_allow), actions.onAllow, Modifier.fillMaxWidth())
    if (state.wasRefused) {
        TextLink(stringResource(R.string.permission_open_settings), actions.onAndroidSettings, Modifier.fillMaxWidth())
    }
    LeaveLink(state, actions)
}

@Composable
private fun ColumnScope.NothingFound(state: RadioScreenState, actions: RadioActions) {
    BrandButton(stringResource(R.string.radio_look_again), actions.onLookAgain, Modifier.fillMaxWidth())
    TextLink(stringResource(R.string.radio_new), actions.onHelp, Modifier.fillMaxWidth())
    LeaveLink(state, actions)
}

@Composable
private fun ColumnScope.Found(state: RadioScreenState, actions: RadioActions) {
    val chosen = state.nearby.radios.find { it.address == state.chosen }
    BrandButton(
        text = stringResource(R.string.radio_connect),
        onClick = { chosen?.let(actions.onConnect) },
        modifier = Modifier.fillMaxWidth(),
        isEnabled = chosen != null,
    )
    TextLink(stringResource(R.string.radio_look_again), actions.onLookAgain, Modifier.fillMaxWidth())
    LeaveLink(state, actions)
}

@Composable
private fun ColumnScope.Connecting(actions: RadioActions) {
    BrandButton(stringResource(R.string.action_cancel), actions.onCancel, Modifier.fillMaxWidth(), ButtonKind.PLAIN)
}

@Composable
private fun ColumnScope.Works(state: RadioScreenState, actions: RadioActions) {
    val text = if (state.isSetup) R.string.action_continue else R.string.action_done
    BrandButton(stringResource(text), actions.onDone, Modifier.fillMaxWidth())
}

@Composable
private fun ColumnScope.Fails(trial: TrialState.Fails, actions: RadioActions) {
    BrandButton(stringResource(R.string.action_retry), { actions.onConnect(trial.radio) }, Modifier.fillMaxWidth())
    TextLink(stringResource(R.string.radio_choose_other), actions.onCancel, Modifier.fillMaxWidth())
}

/** The setup can go on without a radio: the app then says what is missing, and the radio can be chosen later. */
@Composable
private fun ColumnScope.LeaveLink(state: RadioScreenState, actions: RadioActions) {
    val text = if (state.isSetup) R.string.action_skip else R.string.action_back
    actions.onLeave?.let { TextLink(stringResource(text), it, Modifier.fillMaxWidth()) }
}
