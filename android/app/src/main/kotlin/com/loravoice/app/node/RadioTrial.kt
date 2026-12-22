package com.loravoice.app.node

import com.loravoice.radio.MeshRadio
import com.loravoice.radio.MeshtasticRadio
import com.loravoice.radio.RadioState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withContext

/**
 * Connects to a radio once, to find out whether the app can work with it, and lets go of it again. This is also the
 * moment at which Android asks for the PIN of a radio it has not met.
 *
 * @param open makes a radio whose connection lives in the given scope.
 */
class RadioTrial(private val open: (CoroutineScope) -> MeshRadio = { MeshtasticRadio.overBluetooth(it) }) {
    /**
     * Returns [RadioState.Connected] or [RadioState.Failed]. Takes as long as the radio and the user need. Cancelling
     * it lets go of the radio as well.
     */
    suspend fun run(address: String): RadioState = coroutineScope {
        val radio = open(this)
        try {
            radio.connect(address)
            radio.state.first { it is RadioState.Connected || it is RadioState.Failed }
        } finally {
            // A radio talks to one app at a time, and to one connection of it.
            withContext(NonCancellable) { radio.disconnect() }
        }
    }
}
