package com.loravoice.protocol

/** Who may have the user's voice. */
public sealed interface Sharing {
    public data object Nobody : Sharing

    public data object Everyone : Sharing

    public data class Only(val nodes: Set<NodeId>) : Sharing

    public fun allows(node: NodeId): Boolean = when (this) {
        Nobody -> false
        Everyone -> true
        is Only -> node in nodes
    }
}

/** A control packet to send to one node at [atMillis], on the clock the caller uses. */
public data class OutgoingPacket(val to: NodeId, val packet: ControlPacket, val atMillis: Long)

/** What an event makes the node do. */
public data class Reaction(
    val send: OutgoingPacket? = null,
    /** Do not send the request to this node that an earlier event scheduled. */
    val cancelRequestTo: NodeId? = null,
) {
    internal companion object {
        val NONE = Reaction()
    }
}

/** The constants of section 4.1, in milliseconds where they are times. */
public object ProfileTiming {
    public const val MIN_REQUEST_JITTER: Long = 500
    public const val MAX_REQUEST_JITTER: Long = 3_000
    public const val REPLY_WINDOW: Long = 900_000
    public const val UNAVAILABLE_HOLD: Long = 3_600_000
    public const val PROFILE_FRESH: Long = 86_400_000
    public const val PROFILE_MAX_AGE: Long = 604_800_000
    public const val REPLY_INTERVAL: Long = 240_000
    public const val BUDGET: Int = 60
    public const val BUDGET_PERIOD: Long = 3_600_000

    internal val RETRY_DELAYS = longArrayOf(300_000, 900_000, 86_400_000)
}

/**
 * Profile exchange, section 4 of the specification, as a state machine: events and the time go in, packets come out.
 *
 * It has no clock, radio or randomness of its own and is not thread safe. Times are milliseconds on a monotonic clock
 * that keeps running while the device sleeps, and must not go backwards. [modelId] is the voice model this node uses.
 *
 * Memory stays bounded however many node numbers are seen on the mesh, since anyone can invent them: at most
 * [maxProfiles] voices and the state of [maxNodes] nodes are kept.
 */
public class ProfileSession(
    private val localNode: NodeId,
    private val modelId: Int,
    /** The user's own profile, or null if there is none. */
    public var ownProfile: VoiceProfile? = null,
    /** Off until the user turns it on. */
    public var sharing: Sharing = Sharing.Nobody,
    private val maxProfiles: Int = 64,
    private val maxNodes: Int = 1024,
) {
    init {
        require(maxProfiles in 1..<maxNodes) { "maxProfiles must be at least 1 and less than maxNodes" }
    }

    private class Peer {
        var profile: VoiceProfile? = null
        var confirmedAt = 0L

        /** Order in which the voices were last spoken with. */
        var lastSpoken = 0L
        var unanswered = 0
        var requestedAt = 0L
        var windowEnd: Long? = null
        var holdEnd: Long? = null
        var repliedAt: Long? = null
    }

    /** Counts packets sent in the last [ProfileTiming.BUDGET_PERIOD], and those scheduled. */
    private class Budget {
        private val times = ArrayDeque<Long>()

        fun isUsedUp(now: Long): Boolean {
            times.removeAll { now - it >= ProfileTiming.BUDGET_PERIOD }
            return times.size >= ProfileTiming.BUDGET
        }

        fun spend(at: Long) {
            times += at
        }

        fun takeBack(at: Long) {
            times -= at
        }
    }

    // In access order, so that the first entries are the ones not heard from for the longest time.
    private val peers = LinkedHashMap<NodeId, Peer>(16, 0.75f, true)
    private val requests = Budget()
    private val replies = Budget()
    private var spoken = 0L

    /**
     * A text message from [from] arrived, and this node is able to speak it. Returns the request to send, if one is
     * due. [jitterMillis] is called only then and has to return a random value from
     * [ProfileTiming.MIN_REQUEST_JITTER] to [ProfileTiming.MAX_REQUEST_JITTER].
     */
    public fun onText(from: NodeId, nowMillis: Long, jitterMillis: () -> Long): OutgoingPacket? {
        if (!from.isRemote()) return null
        val peer = peer(from, nowMillis)
        val profile = peer.currentProfile(nowMillis)
        if (profile != null && nowMillis - peer.confirmedAt < ProfileTiming.PROFILE_FRESH) return null
        if (peer.holdEnd.let { it != null && nowMillis < it }) return null
        if (peer.unanswered > 0) {
            if (nowMillis - peer.requestedAt < ProfileTiming.RETRY_DELAYS[peer.unanswered - 1]) return null
            if (peer.unanswered == ProfileTiming.RETRY_DELAYS.size) peer.unanswered = 0
        }
        if (requests.isUsedUp(nowMillis)) return null
        val sendAt = nowMillis + jitterMillis()
        requests.spend(sendAt)
        peer.unanswered++
        peer.requestedAt = sendAt
        peer.windowEnd = sendAt + ProfileTiming.REPLY_WINDOW
        return OutgoingPacket(from, ProfileRequest(modelId, profile?.id ?: 0), sendAt)
    }

    /** A payload arrived on the control port. */
    public fun onPacket(from: NodeId, to: NodeId, payload: ByteArray, nowMillis: Long): Reaction {
        if (!from.isRemote() || to != localNode) return Reaction.NONE
        return when (val packet = ControlPacket.parse(payload)) {
            null -> Reaction.NONE
            is ProfileRequest -> Reaction(send = answer(from, packet, nowMillis))
            is VoiceProfile, is ProfileStatus -> onReply(from, packet, nowMillis)
        }
    }

    /** The voice to speak a message from [node] with, or null for the neutral voice. Counts as a use of it. */
    public fun voiceOf(node: NodeId, nowMillis: Long): VoiceProfile? {
        val peer = peers[node] ?: return null
        return peer.currentProfile(nowMillis)?.also { peer.lastSpoken = ++spoken }
    }

    /**
     * The voice of [node] if one is known, for showing it. Unlike [voiceOf] this is not a use of the voice, and it
     * changes nothing about which nodes and voices are forgotten first.
     */
    public fun knownVoiceOf(node: NodeId, nowMillis: Long): VoiceProfile? =
        // Looking a node up by its key would count as hearing from it.
        peers.entries.firstOrNull { it.key == node }?.value?.currentProfile(nowMillis)

    /** Whether a request to [node] is outstanding and no voice of it is known, so that one may arrive soon. */
    public fun isExpectingVoiceOf(node: NodeId, nowMillis: Long): Boolean {
        val peer = peers[node] ?: return false
        return peer.currentProfile(nowMillis) == null && peer.isWindowOpen(nowMillis)
    }

    private fun answer(from: NodeId, request: ProfileRequest, now: Long): OutgoingPacket? {
        val peer = peer(from, now)
        if (peer.repliedAt.let { it != null && now - it < ProfileTiming.REPLY_INTERVAL }) return null
        if (replies.isUsedUp(now)) return null
        replies.spend(now)
        peer.repliedAt = now
        val profile = ownProfile
        val reply = when {
            profile == null || profile.modelId != request.modelId || !sharing.allows(from) -> ProfileStatus.UNAVAILABLE
            profile.id == request.knownProfileId -> ProfileStatus.UNCHANGED
            else -> profile
        }
        return OutgoingPacket(from, reply, now)
    }

    private fun onReply(from: NodeId, reply: ControlPacket, now: Long): Reaction {
        val peer = peers[from] ?: return Reaction.NONE
        if (!peer.isWindowOpen(now)) return Reaction.NONE
        if (reply is VoiceProfile && reply.modelId != modelId) return Reaction.NONE
        if (reply == ProfileStatus.UNCHANGED && peer.currentProfile(now) == null) return Reaction.NONE

        val isScheduled = peer.unanswered > 0 && now < peer.requestedAt
        if (isScheduled) requests.takeBack(peer.requestedAt)
        peer.windowEnd = null
        peer.unanswered = 0
        when (reply) {
            is VoiceProfile -> {
                peer.profile = reply
                peer.confirmedAt = now
                peer.lastSpoken = ++spoken
                evictProfiles()
            }

            ProfileStatus.UNCHANGED -> {
                peer.confirmedAt = now
            }

            else -> {
                peer.profile = null
                peer.holdEnd = now + ProfileTiming.UNAVAILABLE_HOLD
            }
        }
        return if (isScheduled) Reaction(cancelRequestTo = from) else Reaction.NONE
    }

    private fun peer(node: NodeId, now: Long): Peer {
        peers[node]?.let { return it }
        if (peers.size >= maxNodes) {
            // Forgetting a node with nothing pending has no effect at all. If there is none, a voice is worth more than
            // a timer, so that a flood of invented nodes cannot push out voices.
            val dispensable = peers.entries.firstOrNull { !it.value.isPending(now) }
                ?: peers.entries.first { it.value.profile == null }
            peers.remove(dispensable.key)
        }
        return Peer().also { peers[node] = it }
    }

    /** Whether anything about the node still influences what happens next. */
    private fun Peer.isPending(now: Long): Boolean = currentProfile(now) != null ||
        isWindowOpen(now) ||
        (unanswered > 0 && now - requestedAt < ProfileTiming.RETRY_DELAYS[unanswered - 1]) ||
        holdEnd.let { it != null && now < it } ||
        repliedAt.let { it != null && now - it < ProfileTiming.REPLY_INTERVAL }

    private fun evictProfiles() {
        val cached = peers.values.filter { it.profile != null }
        if (cached.size > maxProfiles) cached.minBy { it.lastSpoken }.profile = null
    }

    /** The cached profile, unless it has not been confirmed for too long. */
    private fun Peer.currentProfile(now: Long): VoiceProfile? {
        if (now - confirmedAt >= ProfileTiming.PROFILE_MAX_AGE) profile = null
        return profile
    }

    private fun Peer.isWindowOpen(now: Long): Boolean = windowEnd.let { it != null && now <= it }

    private fun NodeId.isRemote(): Boolean = isNode && this != localNode
}
