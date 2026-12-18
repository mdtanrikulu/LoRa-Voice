package com.loravoice.app.ui.main

import androidx.lifecycle.ViewModel
import com.loravoice.app.AppContainer
import com.loravoice.app.node.ChatMessage
import com.loravoice.app.node.HostState
import com.loravoice.app.node.KnownVoice
import com.loravoice.app.node.SoundState
import com.loravoice.app.node.TalkState
import com.loravoice.app.node.VoiceNode
import com.loravoice.app.settings.SavedRadio
import com.loravoice.app.ui.asStateOf
import com.loravoice.protocol.DisplayText
import com.loravoice.protocol.NodeId
import com.loravoice.radio.RadioState
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.onEach

data class MainState(
    val savedRadio: SavedRadio? = null,
    /** The channel of the settings. */
    val channel: Int = 0,
    val host: HostState = HostState.Stopped,
    /** What the running node is doing, or null if none is running. */
    val node: NodeView? = null,
    /** The messages of the running node, or of the last one. */
    val messages: List<ChatMessage> = emptyList(),
    val names: Map<NodeId, String> = emptyMap(),
    /** The voices of others that the running node knows. */
    val voices: Map<NodeId, KnownVoice> = emptyMap(),
) {
    val isConnected: Boolean get() = node?.radio is RadioState.Connected

    /** The name a node gave itself, cleaned, or null if it has none. Anyone can choose any name. */
    fun nameOf(node: NodeId): String? = names[node]?.let(DisplayText::clean)?.ifBlank { null }

    /** The name of the channel that messages go to, if the radio is connected and the channel has one. */
    val channelName: String?
        get() = (node?.radio as? RadioState.Connected)?.channels?.find { it.index == channel }?.name
            ?.let(DisplayText::clean)?.ifBlank { null }
}

data class NodeView(
    val radio: RadioState,
    val sound: SoundState,
    val talk: TalkState,
    val canSpeak: Boolean,
    val canListen: Boolean,
)

@OptIn(ExperimentalCoroutinesApi::class)
class MainViewModel(private val container: AppContainer) : ViewModel() {
    private class Content(
        val view: NodeView?,
        val messages: List<ChatMessage>,
        val names: Map<NodeId, String>,
        val voices: Map<NodeId, KnownVoice>,
    )

    // Stopping the node should not wipe the conversation off the screen. The voices go with the node.
    private var last = Content(null, emptyList(), emptyMap(), emptyMap())

    private val content: Flow<Content> = container.host.state.flatMapLatest { host ->
        if (host !is HostState.Running) {
            flowOf(Content(null, last.messages, last.names, emptyMap()))
        } else {
            val node = host.node
            val view = combine(host.radio.state, node.sound, node.talk) { radio, sound, talk ->
                NodeView(radio, sound, talk, host.canSpeak, node.canListen)
            }
            combine(view, node.messages, host.radio.nodeNames, node.voices) { current, messages, names, voices ->
                Content(current, messages, names.ifEmpty { last.names }, voices)
            }
        }
    }.onEach { last = it }

    val state: StateFlow<MainState> =
        combine(container.settings.settings, container.host.state, content) { settings, host, content ->
            MainState(
                savedRadio = settings.radio,
                channel = settings.channel,
                host = host,
                node = content.view,
                messages = content.messages,
                names = content.names,
                voices = content.voices,
            )
        }.asStateOf(this, MainState())

    /** How loud the microphone hears, from 0 to 1. It changes many times a second. */
    val level: StateFlow<Float> get() = container.microphoneLevel

    private var hasStarted = false

    /**
     * Whether to start the node now without being asked: once, when the user comes to talk. After that the user
     * decides, so that a node they stopped stays stopped.
     */
    fun shouldStart(): Boolean {
        if (hasStarted || container.host.state.value != HostState.Stopped) return false
        hasStarted = true
        return true
    }

    private val node: VoiceNode? get() = (container.host.state.value as? HostState.Running)?.node

    /** Tries a radio again that the app has given up on. */
    fun reconnect() {
        val address = state.value.savedRadio?.address ?: return
        (container.host.state.value as? HostState.Running)?.radio?.connect(address)
    }

    fun setTalking(isHeld: Boolean) {
        node?.setTalking(isHeld)
    }

    fun setHandsFree(isHandsFree: Boolean) {
        node?.setHandsFree(isHandsFree)
    }

    fun send(text: String) {
        node?.send(text)
    }

    fun speakAgain(message: Long) {
        node?.speakAgain(message)
    }
}
