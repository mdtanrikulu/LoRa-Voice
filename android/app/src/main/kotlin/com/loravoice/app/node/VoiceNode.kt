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
import com.loravoice.radio.Delivery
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
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.first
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
    /** The node that the user sent it to alone, or null for a message to everyone and for one of somebody else. */
    val to: NodeId? = null,
    /** It should have been spoken, but was not and will not be. */
    val isUnspoken: Boolean = false,
    /** The voice it was spoken with, or is being spoken with. Null as long as it has not been spoken. */
    val voice: SpokenVoice? = null,
) {
    enum class SpokenVoice {
        /** The voice that the sender shared. That anybody can send any voice, the specification says in section 7. */
        THEIRS,
        NEUTRAL,
    }

    enum class DeliveryState {
        SENDING,

        /** The node that it was for confirmed it. Only a message for one node gets this far. */
        RECEIVED,

        /** Another node confirmed or repeated it. */
        HEARD,

        /** No other node reported hearing it. */
        NOT_CONFIRMED,

        /** The radio lacks the key of the node that it was for, or that node the key of this radio. */
        NO_KEY,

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
    /** The id of that message. */
    val speaking: Long? = null,
    /** Messages wait because another app, or a call, needs the loudspeaker. */
    val isBlocked: Boolean = false,
    val problem: SoundProblem? = null,
)

enum class SoundProblem { HEARING_MODEL_MISSING, LISTENING_FAILED, SPEAKING_FAILED }

/** How the user talks. The microphone is in use while one of the two is true, and off otherwise. */
data class TalkState(
    /** The talk button is held down. */
    val isHeld: Boolean = false,
    /** The microphone stays on without the button. */
    val isHandsFree: Boolean = false,
) {
    val wantsMicrophone: Boolean get() = isHeld || isHandsFree
}

/** The voice of another node, for as long as this node keeps it. */
data class KnownVoice(
    val profile: VoiceProfile,
    /** The id of the newest message when the voice arrived, which tells where in the conversation that was. */
    val since: Long,
)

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

    private class Outgoing(val id: Long, val text: String, val to: NodeId?)

    /** Null stands for everyone, so this cannot be a nullable node. */
    private class Sentence(val to: NodeId?)

    /** Whether the user may speak instead of typing. */
    val canListen: Boolean get() = ear != null

    private val mutableMessages = MutableStateFlow<List<ChatMessage>>(emptyList())

    /** The latest messages, oldest first. */
    val messages: StateFlow<List<ChatMessage>> = mutableMessages.asStateFlow()

    private val mutableSound = MutableStateFlow(SoundState())
    val sound: StateFlow<SoundState> = mutableSound.asStateFlow()

    private val mutableTalk = MutableStateFlow(TalkState())

    /** Whether the user wants the microphone. It is off until they ask for it. */
    val talk: StateFlow<TalkState> = mutableTalk.asStateFlow()

    private val mutableVoices = MutableStateFlow<Map<NodeId, KnownVoice>>(emptyMap())

    /** The voices of other nodes that are known now. They are personal: show them, but do not log or store them. */
    val voices: StateFlow<Map<NodeId, KnownVoice>> = mutableVoices.asStateFlow()

    private val mutableTarget = MutableStateFlow<NodeId?>(null)

    /** The node that the user talks to alone, or null while they talk to everyone on the channel. */
    val target: StateFlow<NodeId?> = mutableTarget.asStateFlow()

    private val paused = MutableStateFlow(false)

    private val outgoing = Channel<Outgoing>(Channel.UNLIMITED)
    private val replays = Channel<Long>(Channel.UNLIMITED)
    private val toSpeak = ArrayDeque<Pending>()
    private val speechChanged = Channel<Unit>(Channel.CONFLATED)
    private val knownSenders = mutableSetOf<NodeId>()

    /** Requests that wait for their moment. */
    private val scheduled = mutableMapOf<NodeId, Job>()
    private var session: ProfileSession? = null
    private var localNode: NodeId? = null
    private var shared = SharedVoice()
    private var lastHeardAt: Long? = null

    /** Whom the user talked to when they began the sentence that is being recognised. */
    private var sentenceFor: Sentence? = null

    /** When to try again to speak, after the phone did not allow it. */
    private var blockedUntil: Long? = null
    private val nextId = AtomicLong()

    /**
     * The user holds the talk button down, or lets it go. Holding it cuts off a message that is being spoken, since
     * the phone cannot listen while it speaks. Letting it go sends what was said.
     */
    fun setTalking(isHeld: Boolean) {
        mutableTalk.update { it.copy(isHeld = isHeld) }
        speechChanged.trySend(Unit)
    }

    /** Keeps the microphone on without the button, or ends that. */
    fun setHandsFree(isHandsFree: Boolean) {
        mutableTalk.update { it.copy(isHandsFree = isHandsFree) }
    }

    /** Speaks a message of somebody else once more, before the ones that wait. */
    fun speakAgain(id: Long) {
        replays.trySend(id)
    }

    /** Neither listens nor starts to speak while paused, so that the user can record something else. */
    fun setPaused(paused: Boolean) {
        this.paused.value = paused
        speechChanged.trySend(Unit)
    }

    /**
     * From now on the user talks to [node] alone, or to everyone on the channel again if it is null. A sentence that
     * they have begun still goes to whom they began it for.
     */
    fun talkTo(node: NodeId?) {
        if (node != null && (!node.isNode || node == localNode)) return
        mutableTarget.value = node
    }

    /** Sends text to whom the user talks to, in as many messages as it needs. */
    fun send(text: String) = send(text, mutableTarget.value)

    private fun send(text: String, to: NodeId?) {
        // Unpaired surrogates cannot be sent. Encoding replaces them.
        for (message in TextMessages.split(text.encodeToByteArray().decodeToString())) {
            val id = nextId.incrementAndGet()
            show(ChatMessage(id, from = null, message, ChatMessage.DeliveryState.SENDING, to = to))
            outgoing.trySend(Outgoing(id, message, to))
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
        if (ear != null) launch { listenWhenWanted(ear) }
        if (mouth != null) {
            launch { for (id in replays) queueAgain(id) }
            launch { speakInTurn(mouth) }
        }
    }

    private fun startSession(state: RadioState) {
        val node = (state as? RadioState.Connected)?.localNode
        if (node == null || node == localNode) return
        localNode = node
        scheduled.values.forEach(Job::cancel)
        scheduled.clear()
        mutableVoices.value = emptyMap()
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
                showVoices(session, message.from, now)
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
            radio.sendText(message.text, message.to)
        } catch (_: RadioException) {
            return setDelivery(message.id, ChatMessage.DeliveryState.NOT_SENT)
        }
        scope.launch {
            val state = when (delivery.await()) {
                Delivery.Outcome.RECEIVED -> ChatMessage.DeliveryState.RECEIVED
                Delivery.Outcome.HEARD -> ChatMessage.DeliveryState.HEARD
                Delivery.Outcome.UNCONFIRMED -> ChatMessage.DeliveryState.NOT_CONFIRMED
                Delivery.Outcome.NO_KEY -> ChatMessage.DeliveryState.NO_KEY
            }
            setDelivery(message.id, state)
        }
        if (message.to == null) return
        // The word of the receiver can come after the first news, over several radios, or never.
        scope.launch {
            withTimeoutOrNull(RECEIVER_WAIT) { delivery.awaitReceiver() } ?: return@launch
            setDelivery(message.id, ChatMessage.DeliveryState.RECEIVED)
        }
    }

    /** Brings [voices] up to date after a packet of [from], which may have brought a voice or pushed one out. */
    private fun showVoices(session: ProfileSession, from: NodeId, now: Long) = mutableVoices.update { known ->
        (known.keys + from).mapNotNull { node ->
            val profile = session.knownVoiceOf(node, now) ?: return@mapNotNull null
            node to (known[node]?.takeIf { it.profile == profile } ?: KnownVoice(profile, since = nextId.get()))
        }.toMap()
    }

    private suspend fun listenWhenWanted(ear: Ear) {
        val wanted = combine(mutableTalk, paused) { talk, isPaused -> talk.wantsMicrophone && !isPaused }
        val onMicrophone = { isOn: Boolean ->
            mutableSound.update {
                if (isOn) it.copy(isListening = true, problem = null) else it.copy(isListening = false)
            }
        }
        while (true) {
            try {
                ear.listen(wanted, onMicrophone).collect(::onHeard)
            } catch (e: CancellationException) {
                throw e
            } catch (_: HearingModelMissingException) {
                mutableSound.update { state -> state.copy(problem = SoundProblem.HEARING_MODEL_MISSING) }
            } catch (_: Exception) {
                mutableSound.update { state -> state.copy(problem = SoundProblem.LISTENING_FAILED) }
            } finally {
                lastHeardAt = null
                sentenceFor = null
                mutableSound.update { state -> state.copy(isListening = false, heard = null) }
            }
            // Another app may have taken the microphone for a moment.
            delay(RETRY_LISTENING)
        }
    }

    private fun onHeard(heard: HeardSpeech) {
        when (heard) {
            is HeardSpeech.Partial -> {
                lastHeardAt = clock()
                if (sentenceFor == null) sentenceFor = Sentence(mutableTarget.value)
                mutableSound.update { it.copy(heard = heard.text) }
            }

            is HeardSpeech.Final -> {
                lastHeardAt = null
                // What was said to one person must not go to everyone because the user turned away at its end.
                val begun = sentenceFor
                sentenceFor = null
                mutableSound.update { it.copy(heard = null) }
                send(heard.text, if (begun != null) begun.to else mutableTarget.value)
                speechChanged.trySend(Unit)
            }
        }
    }

    private suspend fun speakInTurn(mouth: Mouth) {
        while (true) {
            val wait = timeUntilUserIsDone() ?: timeUntilNextAttempt()
            val isFree = wait == null && !paused.value && !mutableTalk.value.isHeld
            val next = if (isFree) takeNext() else null
            if (next == null) {
                withTimeoutOrNull(wait ?: timeUntilHoldEnds() ?: Long.MAX_VALUE) { speechChanged.receive() }
                continue
            }
            try {
                untilUserTalks { speak(next, mouth) }
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                giveUp(next)
                mutableSound.update { it.copy(problem = SoundProblem.SPEAKING_FAILED) }
            } finally {
                mutableSound.update { it.copy(speakingFor = null, speaking = null) }
            }
        }
    }

    /**
     * Runs [speech] until it ends or the user holds the talk button. What was cut off is not spoken again by itself:
     * its text is on the screen, and the user decided to talk over it.
     */
    private suspend fun untilUserTalks(speech: suspend () -> Unit) = coroutineScope {
        val speaking = launch { speech() }
        val watcher = launch {
            mutableTalk.first { it.isHeld }
            speaking.cancel()
        }
        speaking.join()
        watcher.cancel()
    }

    private fun queueAgain(id: Long) {
        val message = mutableMessages.value.find { it.id == id } ?: return
        val from = message.from ?: return
        if (mutableSound.value.speaking == id || toSpeak.any { it.id == id }) return
        toSpeak.addFirst(Pending(id, from, message.text, clock(), holdUntil = null))
        change(id) { it.copy(isUnspoken = false) }
        speechChanged.trySend(Unit)
    }

    private suspend fun speak(message: Pending, mouth: Mouth) {
        val text = mouth.prepare(message.text) ?: return
        val theirs = session?.voiceOf(message.from, clock())
        // The session forgets voices that were not confirmed for long, and this is where it shows.
        if (theirs == null) mutableVoices.update { it - message.from }
        change(message.id) {
            it.copy(voice = if (theirs != null) ChatMessage.SpokenVoice.THEIRS else ChatMessage.SpokenVoice.NEUTRAL)
        }
        mutableSound.update { it.copy(speakingFor = message.from, speaking = message.id) }
        if (mouth.speak(text, (theirs ?: neutralVoice).embedding())) {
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

    private fun giveUp(message: Pending) = change(message.id) { it.copy(isUnspoken = true) }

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
     * than it takes to notice that nothing is being said. While the talk button is held nothing is spoken at all.
     */
    private fun timeUntilUserIsDone(): Long? =
        lastHeardAt?.let { it + USER_PAUSE - clock() }?.takeIf { it > 0 }

    private fun show(message: ChatMessage) = mutableMessages.update { (it + message).takeLast(MAX_MESSAGES) }

    /** What the receiver said stands, whatever other nodes report later. */
    private fun setDelivery(id: Long, delivery: ChatMessage.DeliveryState) = change(id) {
        if (it.delivery == ChatMessage.DeliveryState.RECEIVED) it else it.copy(delivery = delivery)
    }

    private fun change(id: Long, change: (ChatMessage) -> ChatMessage) =
        mutableMessages.update { all -> all.map { if (it.id == id) change(it) else it } }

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

        /** How long to wait for the receiver of a message to confirm it, after which nothing is expected any more. */
        const val RECEIVER_WAIT = 300_000L
        const val USER_PAUSE = 2_000L
    }
}
