package com.loravoice.app.ui.main

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.loravoice.app.AppContainer
import com.loravoice.app.node.ChatMessage
import com.loravoice.app.node.HostState
import com.loravoice.app.node.SoundState
import com.loravoice.app.settings.SavedRadio
import com.loravoice.app.ui.asStateOf
import com.loravoice.protocol.DisplayText
import com.loravoice.protocol.NodeId
import com.loravoice.radio.NearbyRadio
import com.loravoice.radio.RadioException
import com.loravoice.radio.RadioState
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.runningFold
import kotlinx.coroutines.launch

data class MainState(
    val savedRadio: SavedRadio? = null,
    val host: HostState = HostState.Stopped,
    /** What the running node is doing, or null if none is running. */
    val node: NodeView? = null,
    /** The messages of the running node, or of the last one. */
    val messages: List<ChatMessage> = emptyList(),
    val names: Map<NodeId, String> = emptyMap(),
) {
    val isRunning: Boolean get() = host is HostState.Running || host == HostState.Starting

    /** How to call a node. The number always is part of it, since anyone can choose any name. */
    fun nameOf(node: NodeId): String {
        val name = names[node]?.let(DisplayText::clean)
        return if (name.isNullOrBlank()) node.toString() else "$name ($node)"
    }
}

data class NodeView(
    val radio: RadioState,
    val sound: SoundState,
    val isMuted: Boolean,
    val canSpeak: Boolean,
    val canListen: Boolean,
)

/** [hasFailed] means that Bluetooth is off or may not be used. */
data class NearbyRadios(val radios: List<NearbyRadio> = emptyList(), val hasFailed: Boolean = false)

@OptIn(ExperimentalCoroutinesApi::class)
class MainViewModel(private val container: AppContainer) : ViewModel() {
    private class Content(
        val view: NodeView?,
        val messages: List<ChatMessage>,
        val names: Map<NodeId, String>,
    )

    // Stopping the node should not wipe the conversation off the screen.
    private var last = Content(null, emptyList(), emptyMap())

    private val content: Flow<Content> = container.host.state.flatMapLatest { host ->
        if (host !is HostState.Running) {
            flowOf(Content(null, last.messages, last.names))
        } else {
            val node = host.node
            val view = combine(host.radio.state, node.sound, node.muted) { radio, sound, isMuted ->
                NodeView(radio, sound, isMuted, host.canSpeak, node.canListen)
            }
            combine(view, node.messages, host.radio.nodeNames) { current, messages, names ->
                Content(current, messages, names.ifEmpty { last.names })
            }
        }
    }.onEach { last = it }

    val state: StateFlow<MainState> =
        combine(container.settings.settings, container.host.state, content) { settings, host, content ->
            MainState(settings.radio, host, content.view, content.messages, content.names)
        }.asStateOf(this, MainState())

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

    fun scanAgain() {
        scanAttempt.value++
    }

    fun choose(radio: NearbyRadio) {
        viewModelScope.launch { container.settings.setRadio(SavedRadio(radio.address, radio.name)) }
    }

    /** Tries a radio again that the app has given up on. */
    fun reconnect() {
        val address = state.value.savedRadio?.address ?: return
        (container.host.state.value as? HostState.Running)?.radio?.connect(address)
    }

    fun setMuted(isMuted: Boolean) {
        (container.host.state.value as? HostState.Running)?.node?.setMuted(isMuted)
    }

    fun send(text: String) {
        (container.host.state.value as? HostState.Running)?.node?.send(text)
    }
}
