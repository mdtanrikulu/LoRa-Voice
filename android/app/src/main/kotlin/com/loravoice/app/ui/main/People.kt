package com.loravoice.app.ui.main

import com.loravoice.protocol.NodeId
import com.loravoice.radio.RadioNode

/** Who can read what the user says to one node. */
enum class Privacy {
    /** Only that node: the radio encrypts it with the key of that node. */
    ENCRYPTED,

    /** Everyone on the channel: a licensed amateur station does not encrypt. The message is still for one node. */
    OPEN,

    /** Nobody, because nothing goes out: the radio does not know the key of that node. */
    NO_KEY,
}

/** What becomes of words for [node] alone, as far as the radio can tell before it tries. */
fun MainState.privacyOf(node: NodeId): Privacy = when {
    isLicensed -> Privacy.OPEN
    people[node]?.hasKey == true -> Privacy.ENCRYPTED
    else -> Privacy.NO_KEY
}

/**
 * The nodes that the user can talk to alone: those that read messages, the ones heard last first. The node that the
 * user talks to is among them even if the radio has forgotten it, since it must be possible to see and to leave it.
 */
fun peopleOf(state: MainState): List<RadioNode> {
    val known = state.people.values.filter { it.takesMessages || it.id == state.target }
    val unknown = state.target?.takeIf { it !in state.people }?.let { RadioNode(it, name = null) }
    return (known + listOfNotNull(unknown))
        .sortedWith(compareByDescending<RadioNode> { it.lastHeard ?: 0L }.thenBy { it.id.raw.toUInt() })
}

/** How long ago the radio heard a node, in milliseconds, or null if it does not know or its clock disagrees. */
fun RadioNode.heardAgo(nowMillis: Long): Long? {
    val heard = lastHeard ?: return null
    val ago = nowMillis - heard * 1_000
    // A radio without the time counts from when it was switched on, which looks like decades ago.
    return ago.takeIf { it in -CLOCK_SLACK..MAX_AGE }?.coerceAtLeast(0)
}

private const val CLOCK_SLACK = 5 * 60_000L
private const val MAX_AGE = 30 * 24 * 3_600_000L
