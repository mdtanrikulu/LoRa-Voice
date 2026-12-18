package com.loravoice.app.ui

import androidx.annotation.StringRes
import com.loravoice.app.R
import com.loravoice.app.node.HostState
import com.loravoice.radio.RadioProblem
import com.loravoice.radio.RadioState

/** Says how the node and its connection are doing, on the screen as well as in the notification. */
@StringRes
fun connectionText(host: HostState, radio: RadioState?): Int = when (host) {
    HostState.Stopped -> R.string.status_stopped

    HostState.Starting -> R.string.status_starting

    is HostState.Failed -> when (host.reason) {
        HostState.Failed.Reason.NO_RADIO_CHOSEN -> R.string.problem_no_radio
        HostState.Failed.Reason.MODELS_MISSING -> R.string.problem_models_missing
        HostState.Failed.Reason.ENGINE_FAILED -> R.string.problem_engine
    }

    is HostState.Running -> when (radio) {
        is RadioState.Connected -> R.string.status_connected

        RadioState.Reconnecting -> R.string.status_radio_reconnecting

        is RadioState.Failed -> when (radio.problem) {
            RadioProblem.FIRMWARE_TOO_OLD -> R.string.status_radio_firmware
            RadioProblem.UNREACHABLE -> R.string.status_radio_unreachable
        }

        RadioState.Connecting, RadioState.Disconnected, null -> R.string.status_radio_connecting
    }
}
