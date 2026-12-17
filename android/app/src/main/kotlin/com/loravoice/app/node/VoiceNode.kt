package com.loravoice.app.node

import com.loravoice.protocol.DisplayText
import com.loravoice.protocol.NodeId
import com.loravoice.protocol.OutgoingPacket
import com.loravoice.protocol.ProfileRequest
import com.loravoice.protocol.ProfileSession
import com.loravoice.protocol.ProfileTiming
import com.loravoice.protocol.Sharing
import com.loravoice.protocol.TextMessages
import com.loravoice.protocol.VoiceProfile
import com.loravoice.radio.MeshMessage
import com.loravoice.radio.MeshRadio
import com.loravoice.radio.RadioException
import com.loravoice.radio.RadioState
import com.loravoice.stt.HeardSpeech
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.atomic.AtomicLong
import kotlin.random.Random

/** What the user shares of their voice. */
data class SharedVoice(val profile: VoiceProfile? = null, val sharing: Sharing = Sharing.Nobody)

/** A message of this session. Messages are kept in memory only. */
data class ChatMessage(
    val id: Long,
    /** The sender, or null for a message of the user. */
    val from: NodeId?,
    val text: String,
    val delivery: DeliveryState?,
    /** Somebody sent it to this node alone. */
    val isDirect: Boolean = false,
    /** It should have been spoken, but was not and will not be. */
    val isUnspoken: Boolean = false,
) {
    enum class DeliveryState {
        SENDING,

        /** Another node confirmed or repeated it. */
        HEARD,

        /** No other node reported hearing it. */
        NOT_CONFIRMED,

        /** The radio did not take it. */
        NOT_SENT,
    }
}

/** What the node is doing with sound right now. */
data class SoundState(
    /** The microphone is in use. */
    val isListening: Boolean = false,
    /** What the user is saying, as far as it is recognised. */
    val heard: String? = null,
    /** The sender whose message is being spoken. */
    val speakingFor: NodeId? = null,
    /** Messages wait because another app, or a call, needs the loudspeaker. */
    val isBlocked: Boolean = false,
    val problem: SoundProblem? = null,
)

enum class SoundProblem { HEARING_MODEL_MISSING, LISTENING_FAILED, SPEAKING_FAILED }

/**
 * A LoRa-Voice node: sends what the user says, and speaks what others send in their voices.
 *
 * All state is confined to the coroutine context of [run], which has to be single threaded.
 *
 * @param mouth null on a phone that cannot speak. The node is a text-only node then (section 8 of the specification)
 *   and neither asks for voices nor needs any.
 * @param clock milliseconds on a monotonic clock that keeps running while the phone sleeps.
 */
class VoiceNode(
    private val radio: MeshRadio,
    private val ear: Ear?,
    private val mouth: Mouth?,
    private val neutralVoice: VoiceProfile,
    private val sharedVoice: Flow<SharedVoice>,
    private val clock: () -> Long,
    private val random: Random = Random.Default,
) {
    private class Pending(
        val id: Long,
        val from: NodeId,
        val text: String,
        val receivedAt: Long,
        val holdUntil: Long?,
    )

    private class Outgoing(val id: Long, val text: String)

    /** Whether the user may speak instead of typing. */
    val canListen: Boolean get() = ear != null

    private val mutableMessages = MutableStateFlow<List<ChatMessage>>(emptyList())

    /** The latest messages, oldest first. */
    val messages: StateFlow<List<ChatMessage>> = mutableMessages.asStateFlow()

    private val mutableSound = MutableStateFlow(SoundState())
    val sound: StateFlow<SoundState> = mutableSound.asStateFlow()

    private val mutableMuted = MutableStateFlow(false)

    /** Whether the user switched the microphone off. */
    val muted: StateFlow<Boolean> = mutableMuted.asStateFlow()

    private val paused = MutableStateFlow(false)

    private val outgoing = Channel<Outgoing>(Channel.UNLIMITED)
    private val toSpeak = ArrayDeque<Pending>()
    private val speechChanged = Channel<Unit>(Channel.CONFLATED)
    private val knownSenders = mutableSetOf<NodeId>()

    /** Requests that wait for their moment. */
    private val scheduled = mutableMapOf<NodeId, Job>()
    private var session: ProfileSession? = null
    private var localNode: NodeId? = null
    private var shared = SharedVoice()
    private var lastHeardAt: Long? = null

    /** When to try again to speak, after the phone did not allow it. */
    private var blockedUntil: Long? = null
    private val nextId = AtomicLong()

    fun setMuted(muted: Boolean) {
        mutableMuted.value = muted
    }

    /** Neither listens nor starts to speak while paused, so that the user can record something else. */
    fun setPaused(paused: Boolean) {
        this.paused.value = paused
        speechChanged.trySend(Unit)
    }

    /** Sends text to everyone on the channel, in as many messages as it needs. */
    fun send(text: String) {
        // Unpaired surrogates cannot be sent. Encoding replaces them.
        for (message in TextMessages.split(text.encodeToByteArray().decodeToString())) {
            val id = nextId.incrementAndGet()
            show(ChatMessage(id, from = null, message, ChatMessage.DeliveryState.SENDING))
            outgoing.trySend(Outgoing(id, message))
        }
    }

    /** Runs the node until it is cancelled. */
    suspend fun run(): Unit = coroutineScope {
        // The radio does not repeat messages, so the collector has to exist before anything else suspends.
        launch(start = CoroutineStart.UNDISPATCHED) { radio.incoming.collect { receive(it, this@coroutineScope) } }
        launch(start = CoroutineStart.UNDISPATCHED) {
            radio.state.collect(::startSession)
        }
        launch {
            sharedVoice.collect {
                shared = it
                session?.ownProfile = it.profile
                session?.sharing = it.sharing
            }
        }
        launch { for (message in outgoing) transmit(message, this@coroutineScope) }
        if (ear != null) launch { listenWhenAllowed(ear) }
        if (mouth != null) launch { speakInTurn(mouth) }
    }

    private fun startSession(state: RadioState) {
        val node = (state as? RadioState.Connected)?.localNode
        if (node == null || node == localNode) return
        localNode = node
        scheduled.values.forEach(Job::cancel)
        scheduled.clear()
        session = ProfileSession(node, neutralVoice.modelId, shared.profile, shared.sharing)
    }

    private fun receive(message: MeshMessage, scope: CoroutineScope) {
        // Messages that waited in the radio may overtake the news that it is connected.
        if (session == null) startSession(radio.state.value)
        val session = session ?: return
        val now = clock()
        when (message) {
            is MeshMessage.Control -> {
                val reaction = session.onPacket(message.from, message.to, message.payload, now)
                reaction.cancelRequestTo?.let { scheduled.remove(it)?.cancel() }
                reaction.send?.let { sendAtItsTime(it, scope) }
                speechChanged.trySend(Unit)
            }

            is MeshMessage.Text -> {
                if (message.from == localNode || !message.from.isNode) return
                val text = DisplayText.clean(message.text)
                if (text.isEmpty()) return
                val id = nextId.incrementAndGet()
                show(ChatMessage(id, message.from, text, delivery = null, isDirect = message.isDirect))
                if (mouth == null) return
                val request = session.onText(message.from, now) {
                    random.nextLong(ProfileTiming.MIN_REQUEST_JITTER, ProfileTiming.MAX_REQUEST_JITTER + 1)
                }
                request?.let { scheduled[it.to] = sendAtItsTime(it, scope) }
                val isFirst = knownSenders.add(message.from)
                if (knownSenders.size > MAX_SENDERS) knownSenders.remove(knownSenders.first())
                val mayHold = isFirst && session.isExpectingVoiceOf(message.from, now)
                toSpeak += Pending(id, message.from, text, now, if (mayHold) now + FIRST_MESSAGE_HOLD else null)
                // Old news is worth less than new. A backlog builds up when others talk faster than the voice does.
                if (toSpeak.size > MAX_UNSPOKEN) giveUp(toSpeak.removeFirst())
                speechChanged.trySend(Unit)
            }
        }
    }

    private fun sendAtItsTime(packet: OutgoingPacket, scope: CoroutineScope): Job =
        scope.launch {
            delay(packet.atMillis - clock())
            if (packet.packet is ProfileRequest) scheduled.remove(packet.to)
            try {
                radio.sendControl(packet.to, packet.packet.toByteArray())
            } catch (_: RadioException) {
                // A refused packet counts as sent and unanswered (section 2). A later message starts the next try.
            }
        }

    private suspend fun transmit(message: Outgoing, scope: CoroutineScope) {
        val delivery = try {
            radio.sendText(message.text)
        } catch (_: RadioException) {
            return setDelivery(message.id, ChatMessage.DeliveryState.NOT_SENT)
        }
        scope.launch {
            val state =
                if (delivery.await()) ChatMessage.DeliveryState.HEARD else ChatMessage.DeliveryState.NOT_CONFIRMED
            setDelivery(message.id, state)
        }
    }

    private suspend fun listenWhenAllowed(ear: Ear) {
        combine(mutableMuted, paused) { muted, paused -> !muted && !paused }.distinctUntilChanged().collectLatest {
            if (!it) return@collectLatest
            while (true) {
                try {
                    val onStarted = { mutableSound.update { state -> state.copy(isListening = true, problem = null) } }
                    ear.listen(onStarted).collect(::onHeard)
                } catch (e: CancellationException) {
                    throw e
                } catch (_: HearingModelMissingException) {
                    mutableSound.update { state -> state.copy(problem = SoundProblem.HEARING_MODEL_MISSING) }
                } catch (_: Exception) {
                    mutableSound.update { state -> state.copy(problem = SoundProblem.LISTENING_FAILED) }
                } finally {
                    lastHeardAt = null
                    mutableSound.update { state -> state.copy(isListening = false, heard = null) }
                }
                // Another app may have taken the microphone for a moment.
                delay(RETRY_LISTENING)
            }
        }
    }

    private fun onHeard(heard: HeardSpeech) {
        when (heard) {
            is HeardSpeech.Partial -> {
                lastHeardAt = clock()
                mutableSound.update { it.copy(heard = heard.text) }
            }

            is HeardSpeech.Final -> {
                lastHeardAt = null
                mutableSound.update { it.copy(heard = null) }
                send(heard.text)
                speechChanged.trySend(Unit)
            }
        }
    }

    private suspend fun speakInTurn(mouth: Mouth) {
        while (true) {
            val wait = timeUntilUserIsDone() ?: timeUntilNextAttempt()
            val next = if (wait == null && !paused.value) takeNext() else null
            if (next == null) {
                withTimeoutOrNull(wait ?: timeUntilHoldEnds() ?: Long.MAX_VALUE) { speechChanged.receive() }
                continue
            }
            try {
                speak(next, mouth)
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                giveUp(next)
                mutableSound.update { it.copy(problem = SoundProblem.SPEAKING_FAILED) }
            } finally {
                mutableSound.update { it.copy(speakingFor = null) }
            }
        }
    }

    private suspend fun speak(message: Pending, mouth: Mouth) {
        val text = mouth.prepare(message.text) ?: return
        val voice = session?.voiceOf(message.from, clock()) ?: neutralVoice
        mutableSound.update { it.copy(speakingFor = message.from) }
        if (mouth.speak(text, voice.embedding())) {
            blockedUntil = null
            mutableSound.update {
                it.copy(
                    isBlocked = false,
                    problem = it.problem.takeIf { problem -> problem != SoundProblem.SPEAKING_FAILED },
                )
            }
        } else {
            postpone(message)
        }
    }

    /** Keeps a message that the phone did not let out, to be spoken from its beginning later. */
    private fun postpone(message: Pending) {
        val now = clock()
        toSpeak.addFirst(message)
        val (current, outdated) = toSpeak.partition { now - it.receivedAt < MAX_DELAY }
        val surplus = current.dropLast(MAX_UNSPOKEN)
        (outdated + surplus).forEach(::giveUp)
        toSpeak.clear()
        toSpeak += current.drop(surplus.size)
        blockedUntil = (now + RETRY_SPEAKING).takeIf { toSpeak.isNotEmpty() }
        mutableSound.update { it.copy(isBlocked = toSpeak.isNotEmpty()) }
    }

    private fun giveUp(message: Pending) =
        mutableMessages.update { all -> all.map { if (it.id == message.id) it.copy(isUnspoken = true) else it } }

    private fun timeUntilNextAttempt(): Long? = blockedUntil?.let { it - clock() }?.takeIf { it > 0 }

    /** Removes the first message that may be spoken now. A held message also holds later ones of the same sender. */
    private fun takeNext(): Pending? {
        val now = clock()
        val held = mutableSetOf<NodeId>()
        val next = toSpeak.firstOrNull { pending ->
            if (pending.isHeld(now)) held += pending.from
            pending.from !in held
        }
        next?.let(toSpeak::remove)
        return next
    }

    private fun Pending.isHeld(now: Long): Boolean {
        return holdUntil != null && now < holdUntil && session?.isExpectingVoiceOf(from, now) == true
    }

    private fun timeUntilHoldEnds(): Long? {
        val now = clock()
        return toSpeak.filter { it.isHeld(now) }.minOfOrNull { checkNotNull(it.holdUntil) - now }
    }

    /**
     * Speaking would cut the user off, since it switches the microphone off. Waits for a pause then, but not longer
     * than it takes to notice that nothing is being said.
     */
    private fun timeUntilUserIsDone(): Long? =
        lastHeardAt?.let { it + USER_PAUSE - clock() }?.takeIf { it > 0 }

    private fun show(message: ChatMessage) = mutableMessages.update { (it + message).takeLast(MAX_MESSAGES) }

    private fun setDelivery(id: Long, delivery: ChatMessage.DeliveryState) =
        mutableMessages.update { all -> all.map { if (it.id == id) it.copy(delivery = delivery) else it } }

    companion object {
        /** The longest that the specification allows to wait for a voice (section 4.4), in milliseconds. */
        const val FIRST_MESSAGE_HOLD = 10_000L
        const val MAX_UNSPOKEN = 20
        const val MAX_MESSAGES = 200
        const val MAX_SENDERS = 1_024
        const val RETRY_LISTENING = 5_000L

        /** How often to ask for the loudspeaker while somebody else has it. */
        const val RETRY_SPEAKING = 5_000L

        /** Messages older than this are not spoken any more if somebody else has the loudspeaker. */
        const val MAX_DELAY = 300_000L
        const val USER_PAUSE = 2_000L
    }
}
