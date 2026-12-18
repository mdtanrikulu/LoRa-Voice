package com.loravoice.app.ui.main

import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.loravoice.app.R
import com.loravoice.app.ui.ChoiceRow
import com.loravoice.app.ui.Note
import com.loravoice.app.ui.Page
import com.loravoice.app.ui.SectionTitle
import com.loravoice.app.ui.Type
import com.loravoice.app.ui.appViewModel
import com.loravoice.app.ui.palette
import com.loravoice.protocol.NodeId
import com.loravoice.radio.RadioNode
import kotlinx.coroutines.delay

/** The list of people with what it needs from outside: the running node, and the time. */
@Composable
fun PeopleRoute(onBack: () -> Unit) {
    val model = appViewModel(::MainViewModel)
    val state by model.state.collectAsStateWithLifecycle()
    var now by remember { mutableLongStateOf(System.currentTimeMillis()) }
    LaunchedEffect(Unit) {
        while (true) {
            delay(MINUTE_MILLIS / 2)
            now = System.currentTimeMillis()
        }
    }
    PeopleScreen(
        state = state,
        now = now,
        onChoose = {
            model.talkTo(it)
            onBack()
        },
        onBack = onBack,
    )
}

/**
 * Whom to talk to: everyone on the channel, or one of the radios that the user's radio has heard.
 *
 * @param now milliseconds since 1970, to say how long ago a radio was heard.
 */
@Composable
fun PeopleScreen(state: MainState, now: Long, onChoose: (NodeId?) -> Unit, onBack: () -> Unit) {
    val isRunning = state.node != null
    // What a node that has stopped knew of others is old news, and nobody can be talked to through it.
    val people = remember(state.people, state.target, isRunning) { if (isRunning) peopleOf(state) else emptyList() }
    Page(stringResource(R.string.people_title), onBack) {
        ChoiceRow(
            text = stringResource(R.string.people_everyone, channelOf(state)),
            isSelected = state.target == null,
            onSelect = { onChoose(null) },
            isEnabled = isRunning,
            detail = stringResource(R.string.people_everyone_detail),
        )
        SectionTitle(R.string.people_heard_title)
        Text(
            stringResource(if (state.isLicensed) R.string.people_text_open else R.string.people_text),
            style = Type.small,
            color = palette.quiet,
        )
        for (person in people) {
            ChoiceRow(
                text = state.nameOf(person.id) ?: person.id.toString(),
                isSelected = state.target == person.id,
                onSelect = { onChoose(person.id) },
                detail = detailOf(state, person, now),
                leading = { Face(state, person.id, 40.dp) },
            )
        }
        when {
            !isRunning -> Note(R.drawable.ic_radio, stringResource(R.string.people_not_running))
            people.isEmpty() -> Note(R.drawable.ic_radio, stringResource(R.string.people_none))
            else -> Note(R.drawable.ic_warning, stringResource(R.string.people_names))
        }
    }
}

/** The number of a radio if its name is shown above, when and how it was heard, and what stands in the way. */
@Composable
private fun detailOf(state: MainState, person: RadioNode, now: Long): String {
    val heard = person.heardAgo(now)?.let { ago ->
        val minutes = (ago / MINUTE_MILLIS).toInt()
        val hours = minutes / 60
        val days = hours / 24
        when {
            minutes < 1 -> stringResource(R.string.people_heard_now)
            hours < 1 -> pluralStringResource(R.plurals.people_heard_minutes, minutes, minutes)
            days < 2 -> pluralStringResource(R.plurals.people_heard_hours, hours, hours)
            else -> pluralStringResource(R.plurals.people_heard_days, days, days)
        }
    }
    val way = when (val hops = person.hops) {
        null -> null
        0 -> stringResource(R.string.people_direct)
        else -> pluralStringResource(R.plurals.people_hops, hops, hops)
    }
    val number = person.id.toString().takeIf { state.nameOf(person.id) != null }
    val first = listOfNotNull(number, heard, way).joinToString(", ")
    val problem = stringResource(R.string.people_no_key).takeIf { state.privacyOf(person.id) == Privacy.NO_KEY }
    return listOfNotNull(first.ifEmpty { null }, problem).joinToString("\n")
}

private const val MINUTE_MILLIS = 60_000L
