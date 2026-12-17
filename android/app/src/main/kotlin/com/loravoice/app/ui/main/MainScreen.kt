package com.loravoice.app.ui.main

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.loravoice.app.R
import com.loravoice.app.node.ChatMessage
import com.loravoice.app.node.HostState
import com.loravoice.app.node.SoundProblem
import com.loravoice.app.service.Permissions
import com.loravoice.app.service.VoiceService
import com.loravoice.app.ui.StatusText
import com.loravoice.app.ui.appViewModel
import com.loravoice.app.ui.connectionText
import com.loravoice.radio.RadioState

/** What the user can do on the main screen. */
class MainActions(
    val onStart: () -> Unit,
    val onStop: () -> Unit,
    val onMute: (Boolean) -> Unit,
    val onSend: (String) -> Unit,
    val onReconnect: () -> Unit,
    val onChooseRadio: () -> Unit,
    val onSettings: () -> Unit,
)

@Composable
fun MainRoute(onSettings: () -> Unit) {
    val model = appViewModel(::MainViewModel)
    val state by model.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    var isChoosing by rememberSaveable { mutableStateOf(false) }

    val start = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        // Without the microphone the user can still type. Without Bluetooth nothing works, and the dialog says why.
        if (Permissions.areGranted(context, Permissions.BLUETOOTH)) VoiceService.start(context) else isChoosing = true
    }
    MainScreen(
        state = state,
        actions = MainActions(
            // Android asks only for what is not granted yet, and answers at once if that is nothing.
            onStart = { start.launch((Permissions.BLUETOOTH + Permissions.MICROPHONE).toTypedArray()) },
            onStop = { VoiceService.stop(context) },
            onMute = model::setMuted,
            onSend = model::send,
            onReconnect = model::reconnect,
            onChooseRadio = { isChoosing = true },
            onSettings = onSettings,
        ),
    )
    if (isChoosing) {
        val nearby by model.nearby.collectAsStateWithLifecycle(NearbyRadios())
        RadioDialog(
            nearby = nearby,
            onRetry = model::scanAgain,
            onChoose = {
                model.choose(it)
                isChoosing = false
            },
            onDismiss = { isChoosing = false },
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MainScreen(state: MainState, actions: MainActions) {
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(stringResource(R.string.app_name), Modifier.semantics { heading() }) },
                actions = {
                    IconButton(actions.onSettings) {
                        Icon(painterResource(R.drawable.ic_settings), stringResource(R.string.action_settings))
                    }
                },
            )
        },
    ) { padding ->
        Column(
            modifier = Modifier.fillMaxSize().padding(padding).imePadding().padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            RadioCard(state, actions)
            Messages(state, Modifier.weight(1f))
            SoundStatus(state)
            Controls(state, actions)
        }
    }
}

@Composable
private fun RadioCard(state: MainState, actions: MainActions) {
    val radio = state.savedRadio
    Card(Modifier.fillMaxWidth()) {
        Row(Modifier.padding(start = 16.dp, end = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f).padding(vertical = 12.dp)) {
                Text(
                    text = when {
                        radio == null -> stringResource(R.string.radio_none)
                        else -> radio.name ?: stringResource(R.string.radio_unnamed)
                    },
                    style = MaterialTheme.typography.titleMedium,
                )
                val failed = state.node?.radio is RadioState.Failed || state.host is HostState.Failed
                StatusText(stringResource(connectionText(state.host, state.node?.radio)), isError = failed)
            }
            if (state.node?.radio is RadioState.Failed) {
                TextButton(actions.onReconnect) { Text(stringResource(R.string.action_retry)) }
            }
            TextButton(actions.onChooseRadio) {
                Text(stringResource(if (radio == null) R.string.radio_choose else R.string.radio_change))
            }
        }
    }
}

@Composable
private fun Messages(state: MainState, modifier: Modifier) {
    if (state.messages.isEmpty()) {
        Text(
            text = stringResource(R.string.messages_empty),
            modifier = modifier.fillMaxWidth().padding(vertical = 16.dp),
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        return
    }
    val list = rememberLazyListState()
    val newest = state.messages.last().id
    LaunchedEffect(newest) { list.animateScrollToItem(0) }
    LazyColumn(
        modifier = modifier.fillMaxWidth(),
        state = list,
        reverseLayout = true,
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        items(state.messages.asReversed(), key = { it.id }) { MessageCard(it, state) }
    }
}

@Composable
private fun MessageCard(message: ChatMessage, state: MainState) {
    val isMine = message.from == null
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = if (isMine) 48.dp else 0.dp, end = if (isMine) 0.dp else 48.dp)
            .semantics(mergeDescendants = true) {},
        colors = if (isMine) {
            CardDefaults.cardColors(MaterialTheme.colorScheme.primaryContainer)
        } else {
            CardDefaults.cardColors()
        },
    ) {
        Column(Modifier.padding(12.dp)) {
            Text(
                text = when {
                    message.from == null -> stringResource(R.string.message_from_me)
                    message.isDirect -> stringResource(R.string.message_direct, state.nameOf(message.from))
                    else -> state.nameOf(message.from)
                },
                style = MaterialTheme.typography.labelMedium,
            )
            Text(message.text)
            message.delivery?.let {
                val text = when (it) {
                    ChatMessage.DeliveryState.SENDING -> R.string.message_sending
                    ChatMessage.DeliveryState.HEARD -> R.string.message_heard
                    ChatMessage.DeliveryState.NOT_CONFIRMED -> R.string.message_not_confirmed
                    ChatMessage.DeliveryState.NOT_SENT -> R.string.message_not_sent
                }
                Text(stringResource(text), style = MaterialTheme.typography.labelSmall)
            }
            if (message.isUnspoken) {
                StatusText(stringResource(R.string.message_unspoken), isError = true)
            }
        }
    }
}

@Composable
private fun SoundStatus(state: MainState) {
    val node = state.node ?: return
    val sound = node.sound
    val speaker = sound.speakingFor
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        val isConnected = node.radio is RadioState.Connected
        val text = when {
            speaker != null -> stringResource(R.string.status_speaking, state.nameOf(speaker))
            !node.canListen -> stringResource(R.string.status_no_microphone)
            node.isMuted -> stringResource(R.string.status_muted)
            sound.isListening && !isConnected -> stringResource(R.string.status_listening_offline)
            sound.isListening -> stringResource(R.string.status_listening)
            sound.problem == null -> stringResource(R.string.status_microphone_starting)
            else -> null
        }
        text?.let { StatusText(it) }
        // Changes several times a second, which would keep a screen reader talking over the user.
        sound.heard?.let { Text(stringResource(R.string.status_heard, it)) }
        if (sound.isBlocked) StatusText(stringResource(R.string.status_blocked))
        val problem = when (sound.problem) {
            SoundProblem.HEARING_MODEL_MISSING -> R.string.problem_hearing_model
            SoundProblem.LISTENING_FAILED -> R.string.problem_listening
            SoundProblem.SPEAKING_FAILED -> R.string.problem_speaking
            null -> null
        }
        problem?.let { StatusText(stringResource(it), isError = true) }
        val note = if (node.canSpeak) R.string.voice_is_no_proof else R.string.status_cannot_speak
        Text(
            text = stringResource(note),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun Controls(state: MainState, actions: MainActions) {
    val node = state.node
    if (node != null) {
        var draft by rememberSaveable { mutableStateOf("") }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            OutlinedTextField(
                value = draft,
                onValueChange = { draft = it },
                modifier = Modifier.weight(1f),
                label = { Text(stringResource(R.string.message_hint)) },
                maxLines = 4,
            )
            IconButton(
                onClick = {
                    actions.onSend(draft)
                    draft = ""
                },
                enabled = draft.isNotBlank() && node.radio is RadioState.Connected,
            ) { Icon(painterResource(R.drawable.ic_send), stringResource(R.string.message_send)) }
        }
    }
    Row(
        modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (state.isRunning) {
            OutlinedButton(actions.onStop, Modifier.weight(1f)) { Text(stringResource(R.string.action_stop)) }
        } else {
            Button(actions.onStart, Modifier.weight(1f), enabled = state.savedRadio != null) {
                Text(stringResource(R.string.action_start))
            }
        }
        if (node != null && node.canListen) {
            IconButton({ actions.onMute(!node.isMuted) }) {
                Icon(
                    painterResource(if (node.isMuted) R.drawable.ic_mic_off else R.drawable.ic_mic),
                    stringResource(if (node.isMuted) R.string.microphone_unmute else R.string.microphone_mute),
                )
            }
        }
    }
}
