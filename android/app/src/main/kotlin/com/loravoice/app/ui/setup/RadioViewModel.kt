package com.loravoice.app.ui.setup

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.loravoice.app.AppContainer
import com.loravoice.app.node.HostState
import com.loravoice.app.node.RadioTrial
import com.loravoice.app.settings.SavedRadio
import com.loravoice.app.ui.asStateOf
import com.loravoice.radio.MeshRadio
import com.loravoice.radio.NearbyRadio
import com.loravoice.radio.RadioException
import com.loravoice.radio.RadioProblem
import com.loravoice.radio.RadioState
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.dropWhile
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.runningFold
import kotlinx.coroutines.launch

/** [hasFailed] means that Bluetooth is off or may not be used. */
data class NearbyRadios(val radios: List<NearbyRadio> = emptyList(), val hasFailed: Boolean = false)

/** What came of trying a radio out. */
sealed interface TrialState {
    data object Idle : TrialState

    data class Connecting(val radio: NearbyRadio) : TrialState

    /** The radio answered and is the radio of the app from now on. */
    data class Works(val radio: NearbyRadio) : TrialState

    data class Fails(val radio: NearbyRadio, val problem: RadioProblem) : TrialState
}

/** Finds radios nearby and makes one of them the radio of the app, after trying it out. */
@OptIn(ExperimentalCoroutinesApi::class)
class RadioViewModel(private val container: AppContainer) : ViewModel() {
    val saved: StateFlow<SavedRadio?> = container.settings.settings.map { it.radio }.asStateOf(this, null)

    private val scanAttempt = MutableStateFlow(0)

    /** Radios nearby, in the order they were found. Scans while somebody looks at it. */
    val nearby: Flow<NearbyRadios> = scanAttempt.flatMapLatest {
        container.scanner.scan()
            .runningFold(emptyMap<String, NearbyRadio>()) { found, radio -> found + (radio.address to radio) }
            .map { NearbyRadios(it.values.toList()) }
            .catch { cause ->
                if (cause !is RadioException && cause !is SecurityException) throw cause
                emit(NearbyRadios(hasFailed = true))
            }
    }

    private val mutableTrial = MutableStateFlow<TrialState>(TrialState.Idle)
    val trial: StateFlow<TrialState> = mutableTrial.asStateFlow()
    private var job: Job? = null

    fun scanAgain() {
        scanAttempt.value++
    }

    /** Tries [radio] out and keeps it if it answers. */
    fun connect(radio: NearbyRadio) {
        val previous = job
        job = viewModelScope.launch {
            mutableTrial.value = TrialState.Connecting(radio)
            // The trial before has to let go of its radio first, which may be this one.
            previous?.cancelAndJoin()
            val current = container.settings.settings.first().radio
            val inUse = (container.host.state.value as? HostState.Running)?.radio
                ?.takeIf { current?.address == radio.address }
            // The running node holds, or is reaching for, the radio it has. A second connection would fight it.
            val outcome = if (inUse != null) retry(inUse, radio.address) else RadioTrial().run(radio.address)
            val problem = (outcome as? RadioState.Failed)?.problem
            if (problem == null) container.settings.setRadio(SavedRadio(radio.address, radio.name))
            mutableTrial.value = if (problem == null) TrialState.Works(radio) else TrialState.Fails(radio, problem)
        }
    }

    /** Lets the running node try its radio again, unless it is connected, and returns what came of it. */
    private suspend fun retry(node: MeshRadio, address: String): RadioState {
        val now = node.state.value
        if (now is RadioState.Connected) return now
        node.connect(address)
        // A failure that is known already is of the attempt before.
        return node.state.dropWhile { it is RadioState.Failed }
            .first { it is RadioState.Connected || it is RadioState.Failed }
    }

    /** Gives up on a trial, or puts its outcome away. */
    fun cancel() {
        job?.cancel()
        mutableTrial.value = TrialState.Idle
    }
}

/** How well a radio is received, from 0 for unknown to 4. */
fun signalStrength(dbm: Int?): Int = when {
    dbm == null -> 0
    dbm >= -65 -> 4
    dbm >= -75 -> 3
    dbm >= -85 -> 2
    else -> 1
}

/** The end of a Bluetooth address, which Meshtastic also puts at the end of the name of a radio. */
fun shortAddress(address: String): String = address.filter { it.isLetterOrDigit() }.takeLast(4).lowercase()
