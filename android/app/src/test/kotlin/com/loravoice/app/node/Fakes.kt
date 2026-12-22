package com.loravoice.app.node

import com.loravoice.protocol.ControlPacket
import com.loravoice.protocol.NodeId
import com.loravoice.protocol.VoiceModels
import com.loravoice.protocol.VoiceProfile
import com.loravoice.radio.Delivery
import com.loravoice.radio.MeshMessage
import com.loravoice.radio.MeshRadio
import com.loravoice.radio.RadioException
import com.loravoice.radio.RadioNode
import com.loravoice.radio.RadioState
import com.loravoice.stt.HeardSpeech
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlin.math.sin

/** A profile that differs for every [seed]. */
fun testVoice(seed: Int): VoiceProfile =
    checkNotNull(VoiceProfile.encode(VoiceModels.ZONOS3_MINI, FloatArray(192) { sin(it * 0.1f + seed) }))

/** Radios that hear each other, unless [isLost] says otherwise for a message from one node to another. */
class FakeMesh(private val airtimeMillis: Long = 1_000) {
    data class Sent(val from: NodeId, val to: NodeId, val text: String?, val packet: ControlPacket?)

    val radios = mutableListOf<FakeRadio>()
    val sent = mutableListOf<Sent>()
    var isLost: (Sent, receiver: NodeId) -> Boolean = { _, _ -> false }

    /** Nodes that only pass on what they hear. A message that they pass on is heard, but not received. */
    var relays = 0

    /** Returns who got the message. */
    suspend fun transmit(message: Sent): List<NodeId> {
        sent += message
        delay(airtimeMillis)
        val isDirect = message.to != NodeId.BROADCAST
        val receivers = radios.filter {
            it.node != message.from && (!isDirect || message.to == it.node) && !isLost(message, it.node)
        }
        for (receiver in receivers) {
            val heard = message.text?.let { MeshMessage.Text(message.from, it, isDirect) }
                ?: MeshMessage.Control(message.from, message.to, checkNotNull(message.packet).toByteArray())
            receiver.incoming.emit(heard)
        }
        return receivers.map { it.node }
    }
}

class FakeRadio(val node: NodeId, private val mesh: FakeMesh) : MeshRadio {
    init {
        mesh.radios += this
    }

    override val state = MutableStateFlow<RadioState>(RadioState.Connected(node, emptyList()))
    override val incoming = MutableSharedFlow<MeshMessage>(extraBufferCapacity = 64)
    override val nodes = MutableStateFlow<Map<NodeId, RadioNode>>(emptyMap())
    override var channel = 0

    /** Nodes whose key this radio lacks. It sends nothing to them alone. */
    val withoutKey = mutableSetOf<NodeId>()

    /** How long the receiver of a message takes to confirm it after it was heard, or null if it never does. */
    var receiverDelay: Long? = 0

    override fun connect(address: String) = Unit

    override suspend fun disconnect() = Unit

    override suspend fun sendText(text: String, to: NodeId?): Delivery =
        send(FakeMesh.Sent(node, to ?: NodeId.BROADCAST, text, packet = null))

    override suspend fun sendControl(to: NodeId, payload: ByteArray): Delivery =
        send(FakeMesh.Sent(node, to, text = null, ControlPacket.parse(payload)))

    private suspend fun send(message: FakeMesh.Sent): Delivery {
        if (state.value !is RadioState.Connected) throw RadioException("not connected")
        val isDirect = message.to != NodeId.BROADCAST
        if (isDirect && message.to in withoutKey) return outcome(Delivery.Outcome.NO_KEY, isReceived = false)
        val receivers = mesh.transmit(message)
        val wait = receiverDelay
        return when {
            isDirect && message.to in receivers && wait == 0L -> outcome(Delivery.Outcome.RECEIVED, isReceived = true)
            isDirect && message.to in receivers -> outcome(Delivery.Outcome.HEARD, isReceived = wait != null, wait)
            receivers.isNotEmpty() || mesh.relays > 0 -> outcome(Delivery.Outcome.HEARD, isReceived = false)
            else -> outcome(Delivery.Outcome.UNCONFIRMED, isReceived = false)
        }
    }

    private fun outcome(first: Delivery.Outcome, isReceived: Boolean, receiverDelay: Long? = null) =
        object : Delivery {
            override suspend fun await() = first

            override suspend fun awaitReceiver() {
                if (!isReceived) awaitCancellation()
                receiverDelay?.let { delay(it) }
            }
        }
}

/** Hears what the test says while the microphone is on. What is said before waits for it, to keep tests simple. */
class FakeEar : Ear {
    private val speech = Channel<HeardSpeech>(Channel.UNLIMITED)
    var failures = 0
    var isModelMissing = false

    /** How many microphones are on. More than one would be a mistake. */
    var microphones = 0

    fun say(text: String) {
        speech.trySend(HeardSpeech.Final(text))
    }

    fun begin(text: String) {
        speech.trySend(HeardSpeech.Partial(text))
    }

    override fun listen(wanted: Flow<Boolean>, onMicrophone: (isOn: Boolean) -> Unit): Flow<HeardSpeech> =
        channelFlow {
            if (failures > 0) {
                failures--
                error("no microphone")
            }
            if (isModelMissing) throw HearingModelMissingException()
            wanted.distinctUntilChanged().collectLatest { isWanted ->
                if (!isWanted) return@collectLatest
                var guess: String? = null
                microphones++
                onMicrophone(true)
                try {
                    for (heard in speech) {
                        guess = (heard as? HeardSpeech.Partial)?.text
                        send(heard)
                    }
                } finally {
                    microphones--
                    onMicrophone(false)
                    // As the real one does: what was begun is completed when the microphone goes off.
                    guess?.let { trySend(HeardSpeech.Final(it)) }
                }
            }
        }
}

/** Takes [millisPerMessage] for a message, or until [release] if that is null. */
class FakeMouth(private val clock: () -> Long, private val millisPerMessage: Long? = 1_000) : Mouth {
    data class Spoken(val at: Long, val text: String, val voice: List<Float>)

    val spoken = mutableListOf<Spoken>()
    var failures = 0
    var preparationFailures = 0

    /** Another app has the loudspeaker. */
    var isBlocked = false
    var attempts = 0
    var release = CompletableDeferred<Unit>()

    val texts: List<String> get() = spoken.map { it.text }

    override fun prepare(message: String): String? {
        if (preparationFailures > 0) {
            preparationFailures--
            error("no rules for numbers")
        }
        return message.takeIf { text -> text.any(Char::isLetterOrDigit) }
    }

    override suspend fun speak(text: String, voice: FloatArray): Boolean {
        if (failures > 0) {
            failures--
            error("no loudspeaker")
        }
        attempts++
        if (isBlocked) return false
        spoken += Spoken(clock(), text, voice.toList())
        if (millisPerMessage != null) delay(millisPerMessage) else release.await()
        // A call in the middle of it.
        return !isBlocked
    }
}
