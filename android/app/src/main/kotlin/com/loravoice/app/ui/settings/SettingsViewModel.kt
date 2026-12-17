package com.loravoice.app.ui.settings

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.loravoice.app.AppContainer
import com.loravoice.app.node.HostState
import com.loravoice.app.settings.Settings
import com.loravoice.app.settings.SharingMode
import com.loravoice.app.ui.asStateOf
import com.loravoice.protocol.DisplayText
import com.loravoice.protocol.NodeId
import com.loravoice.radio.RadioChannel
import com.loravoice.radio.RadioState
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.launch

data class SettingsState(
    val settings: Settings = Settings(),
    /** The channels of the connected radio. Empty if there is none. */
    val channels: List<RadioChannel> = emptyList(),
    /** Nodes to choose from with their names, the chosen ones included even if the radio does not know them. */
    val nodes: List<Pair<NodeId, String?>> = emptyList(),
)

@OptIn(ExperimentalCoroutinesApi::class)
class SettingsViewModel(private val container: AppContainer) : ViewModel() {
    private class Mesh(val state: RadioState, val names: Map<NodeId, String>)

    private val mesh: Flow<Mesh> = container.host.state.flatMapLatest { host ->
        if (host is HostState.Running) {
            combine(host.radio.state, host.radio.nodeNames, ::Mesh)
        } else {
            flowOf(Mesh(RadioState.Disconnected, emptyMap()))
        }
    }

    val state: StateFlow<SettingsState> = combine(container.settings.settings, mesh) { settings, mesh ->
        val connected = mesh.state as? RadioState.Connected
        val nodes = (settings.chosenNodes + mesh.names.keys - setOfNotNull(connected?.localNode))
            .map { it to mesh.names[it]?.let(DisplayText::clean)?.ifBlank { null } }
            .sortedWith(compareBy({ it.first !in settings.chosenNodes }, { it.second?.lowercase() ?: "￿" }))
        SettingsState(settings, connected?.channels.orEmpty(), nodes)
    }.asStateOf(this, SettingsState())

    fun setChannel(channel: Int) {
        viewModelScope.launch { container.settings.setChannel(channel) }
    }

    fun setSharingMode(mode: SharingMode) {
        viewModelScope.launch { container.settings.setSharingMode(mode) }
    }

    fun setChosen(node: NodeId, isChosen: Boolean) {
        viewModelScope.launch { container.settings.setChosen(node, isChosen) }
    }
}
