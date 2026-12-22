package com.loravoice.app.ui.main

import android.Manifest
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBars
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.input.clearText
import androidx.compose.foundation.text.input.rememberTextFieldState
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.loravoice.app.R
import com.loravoice.app.node.ChatMessage
import com.loravoice.app.node.HostState
import com.loravoice.app.node.SoundProblem
import com.loravoice.app.service.Permissions
import com.loravoice.app.service.VoiceService
import com.loravoice.app.ui.Badge
import com.loravoice.app.ui.Brand
import com.loravoice.app.ui.BrandButton
import com.loravoice.app.ui.ButtonKind
import com.loravoice.app.ui.CardShape
import com.loravoice.app.ui.Dot
import com.loravoice.app.ui.Hills
import com.loravoice.app.ui.LevelBars
import com.loravoice.app.ui.LowScreen
import com.loravoice.app.ui.PageWidth
import com.loravoice.app.ui.RoundButton
import com.loravoice.app.ui.StatusText
import com.loravoice.app.ui.SystemBars
import com.loravoice.app.ui.TextLink
import com.loravoice.app.ui.TouchTarget
import com.loravoice.app.ui.Type
import com.loravoice.app.ui.VoiceAvatar
import com.loravoice.app.ui.VoicePrint
import com.loravoice.app.ui.WAVE
import com.loravoice.app.ui.WaveBars
import com.loravoice.app.ui.appViewModel
import com.loravoice.app.ui.bytesText
import com.loravoice.app.ui.hardShadow
import com.loravoice.app.ui.loop
import com.loravoice.app.ui.openAppSettings
import com.loravoice.app.ui.palette
import com.loravoice.app.ui.voice.PROFILE_BYTES
import com.loravoice.app.ui.voice.levelsOf
import com.loravoice.protocol.MAX_TEXT_BYTES
import com.loravoice.protocol.NodeId
import com.loravoice.protocol.TextMessages
import com.loravoice.radio.RadioProblem
import com.loravoice.radio.RadioState
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/** What the user can do on the main screen. */
class TalkActions(
    /** Starts the node, asking for what it needs first. */
    val onStart: () -> Unit = {},
    val onHold: (Boolean) -> Unit = {},
    val onHandsFree: (Boolean) -> Unit = {},
    val onSend: (String) -> Unit = {},
    val onAgain: (Long) -> Unit = {},
    /** Talks to one node alone from now on, or to everyone again if it is null. */
    val onTalkTo: (NodeId?) -> Unit = {},
    val onReconnect: () -> Unit = {},
    val onAllowMicrophone: () -> Unit = {},
    val onAndroidSettings: () -> Unit = {},
    val onRadio: () -> Unit = {},
    val onModels: () -> Unit = {},
    val onPeople: () -> Unit = {},
    val onSettings: () -> Unit = {},
)

/** The main screen with what it needs from Android: permissions, and the service that keeps the node running. */
@Composable
fun TalkRoute(onRadio: () -> Unit, onModels: () -> Unit, onPeople: () -> Unit, onSettings: () -> Unit) {
    val model = appViewModel(::MainViewModel)
    val state by model.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    var isBluetoothRefused by rememberSaveable { mutableStateOf(false) }
    var isMicrophoneRefused by rememberSaveable { mutableStateOf(false) }

    val start = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        // Without the microphone the user can still type. Without Bluetooth nothing works, and the screen says so.
        isBluetoothRefused = !Permissions.areGranted(context, Permissions.BLUETOOTH)
        if (!isBluetoothRefused) VoiceService.start(context)
    }
    // Android asks only for what is not granted yet, and answers at once if that is nothing.
    val everything = (Permissions.BLUETOOTH + Permissions.MICROPHONE + Permissions.NOTIFICATIONS).toTypedArray()
    val microphone = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
        isMicrophoneRefused = !isGranted
        // A running service cannot take up the microphone later. A new one can.
        if (isGranted) {
            VoiceService.stop(context)
            VoiceService.start(context)
        }
    }
    LaunchedEffect(Unit) { if (model.shouldStart()) start.launch(everything) }
    // A node that could not start for lack of a radio is not one that the user stopped. It starts when there is one.
    val lacksRadio = (state.host as? HostState.Failed)?.reason == HostState.Failed.Reason.NO_RADIO_CHOSEN
    LaunchedEffect(lacksRadio, state.savedRadio != null) {
        if (lacksRadio && state.savedRadio != null) start.launch(everything)
    }
    TalkScreen(
        state = state,
        level = model.level,
        isBluetoothRefused = isBluetoothRefused,
        isMicrophoneRefused = isMicrophoneRefused,
        actions = TalkActions(
            onStart = { start.launch(everything) },
            onHold = model::setTalking,
            onHandsFree = model::setHandsFree,
            onSend = model::send,
            onAgain = model::speakAgain,
            onTalkTo = model::talkTo,
            onReconnect = model::reconnect,
            onAllowMicrophone = { microphone.launch(Manifest.permission.RECORD_AUDIO) },
            onAndroidSettings = { openAppSettings(context) },
            onRadio = onRadio,
            onModels = onModels,
            onPeople = onPeople,
            onSettings = onSettings,
        ),
    )
}

/** What the large button does, which follows from everything else on the screen. */
enum class TalkMode {
    /** Nothing runs. The button starts the node. */
    STOPPED,

    /** The node cannot be used yet, or not now. */
    WAITING,

    /** The app may not use the microphone. The button asks for it. */
    NO_MICROPHONE,
    IDLE,

    /** A message is being spoken. Holding the button cuts it off. */
    ANSWER,
    HELD,
    HANDS_FREE,
}

fun talkModeOf(state: MainState): TalkMode {
    val node = state.node
    return when {
        state.host == HostState.Starting -> TalkMode.WAITING
        node == null -> TalkMode.STOPPED
        node.radio !is RadioState.Connected -> TalkMode.WAITING
        !node.canListen -> TalkMode.NO_MICROPHONE
        node.talk.isHeld -> TalkMode.HELD
        node.talk.isHandsFree -> TalkMode.HANDS_FREE
        node.sound.speaking != null -> TalkMode.ANSWER
        else -> TalkMode.IDLE
    }
}

/**
 * A walkie-talkie: the conversation under the sky, and the talk button on the hills.
 *
 * @param level how loud the microphone hears, which changes too often to be part of [state].
 */
@Composable
fun TalkScreen(
    state: MainState,
    actions: TalkActions,
    level: StateFlow<Float> = remember { MutableStateFlow(0f) },
    isBluetoothRefused: Boolean = false,
    isMicrophoneRefused: Boolean = false,
) {
    val colors = palette
    val mode = talkModeOf(state)
    var isTyping by rememberSaveable { mutableStateOf(false) }
    BackHandler(isTyping) { isTyping = false }
    SystemBars(isTopDark = colors.isDark, isBottomDark = true)
    BoxWithConstraints(Modifier.fillMaxSize().background(colors.sky)) {
        // A phone on its side leaves little room, and the conversation matters more than the size of the button.
        val isLow = maxHeight < LowScreen
        val below = WindowInsets.navigationBars.asPaddingValues().calculateBottomPadding()
        Hills(Modifier.align(Alignment.BottomCenter).fillMaxWidth().height((if (isLow) 230.dp else 330.dp) + below))
        Column(
            modifier = Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.systemBars).imePadding(),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Header(state, actions, Modifier.widthIn(max = PageWidth))
            Conversation(
                state = state,
                mode = mode,
                level = level,
                isBluetoothRefused = isBluetoothRefused,
                isMicrophoneRefused = isMicrophoneRefused,
                actions = actions,
                modifier = Modifier.weight(1f).widthIn(max = PageWidth),
            )
            // On a low screen the same bar takes the place of the words under the button.
            val target = state.target
            if (target != null && (isTyping || !isLow)) {
                Alone(state, target, actions.onTalkTo, Modifier.widthIn(max = PageWidth).padding(bottom = 12.dp))
            }
            if (isTyping) {
                Typing(state, actions.onSend, onClose = { isTyping = false }, Modifier.widthIn(max = PageWidth))
            } else {
                Console(
                    state = state,
                    mode = mode,
                    isLow = isLow,
                    actions = actions,
                    onType = { isTyping = true },
                    modifier = Modifier.widthIn(max = PageWidth),
                )
            }
        }
    }
}

/** The radio and how it is doing, which is also the way to another radio, and the settings. */
@Composable
private fun Header(state: MainState, actions: TalkActions, modifier: Modifier) {
    val colors = palette
    val node = state.node
    val radio = node?.radio
    val isLost = node != null && radio !is RadioState.Connected && radio != RadioState.Connecting
    val status = when {
        state.host == HostState.Starting -> stringResource(R.string.pill_starting)

        state.host is HostState.Failed -> stringResource(R.string.pill_problem)

        node == null -> stringResource(R.string.pill_stopped)

        radio is RadioState.Connected -> stringResource(R.string.pill_connected, channelOf(state))

        radio is RadioState.Failed -> when (radio.problem) {
            RadioProblem.FIRMWARE_TOO_OLD -> stringResource(R.string.pill_firmware)
            RadioProblem.UNREACHABLE -> stringResource(R.string.pill_failed)
        }

        radio == RadioState.Reconnecting -> stringResource(R.string.pill_lost)

        else -> stringResource(R.string.pill_connecting)
    }
    val lamp = when {
        radio is RadioState.Connected -> Brand.Green
        isLost -> Brand.Signal
        else -> Brand.Grey
    }
    Row(
        modifier = modifier.fillMaxWidth().padding(start = 16.dp, end = 16.dp, top = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        val back = if (isLost) Brand.Ink else colors.card
        Row(
            modifier = Modifier
                .weight(1f)
                .hardShadow(colors.shadow, CircleShape)
                .clip(CircleShape)
                .background(back)
                .clickable(
                    role = Role.Button,
                    onClickLabel = stringResource(R.string.radio_choose_other),
                    onClick = actions.onRadio,
                )
                .padding(start = 6.dp, end = 16.dp, top = 6.dp, bottom = 6.dp)
                .semantics(mergeDescendants = true) {},
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Badge(R.drawable.ic_radio, lamp, if (radio is RadioState.Connected) Color.White else Brand.Ink)
            Column {
                Text(
                    text = radioNameOf(state),
                    style = Type.label.copy(fontSize = 15.sp, lineHeight = 18.sp),
                    color = if (isLost) Color.White else colors.ink,
                    maxLines = 1,
                )
                StatusText(
                    text = status,
                    style = Type.small.copy(fontSize = 13.sp, lineHeight = 16.sp),
                    color = if (isLost) Brand.SoftOnDark else colors.quiet,
                )
            }
        }
        RoundButton(
            icon = R.drawable.ic_people,
            label = stringResource(R.string.people_title),
            onClick = actions.onPeople,
            size = 52.dp,
            isEnabled = node != null,
        )
        RoundButton(R.drawable.ic_tune, stringResource(R.string.action_settings), actions.onSettings, size = 52.dp)
    }
}

/** Whom the user talks to alone, where it cannot be overlooked, and the way back to everyone. */
@Composable
private fun Alone(state: MainState, target: NodeId, onTalkTo: (NodeId?) -> Unit, modifier: Modifier = Modifier) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp)
            .hardShadow(palette.shadow, CircleShape)
            .clip(CircleShape)
            .background(Brand.Ink)
            .border(3.dp, Brand.colorOf(target), CircleShape)
            .padding(6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Face(state, target, 40.dp, back = Brand.Hollow)
        StatusText(
            text = stringResource(R.string.talk_alone, senderOf(state, target)),
            modifier = Modifier.weight(1f),
            style = Type.label.copy(fontSize = 15.sp, lineHeight = 18.sp),
            color = Color.White,
        )
        Box(
            modifier = Modifier
                .heightIn(min = 44.dp)
                .clip(CircleShape)
                .background(Brand.Sun)
                .clickable(
                    role = Role.Button,
                    onClickLabel = stringResource(R.string.talk_everyone_label, channelOf(state)),
                    onClick = { onTalkTo(null) },
                )
                .padding(horizontal = 16.dp),
            contentAlignment = Alignment.Center,
        ) {
            Text(
                stringResource(R.string.talk_everyone),
                style = Type.small.copy(fontWeight = FontWeight(800)),
                color = Brand.Ink,
            )
        }
    }
}

@Composable
private fun radioNameOf(state: MainState): String = when (val radio = state.savedRadio) {
    null -> stringResource(R.string.radio_none)
    else -> radio.name?.ifBlank { null } ?: stringResource(R.string.radio_unnamed)
}

/** The channel as it is called in a sentence: by its name, or by its number if it has none. */
@Composable
fun channelOf(state: MainState): String {
    val connected = state.node?.radio as? RadioState.Connected
    val isPrimary = connected?.channels?.find { it.index == state.channel }?.isPrimary ?: (state.channel == 0)
    return state.channelName ?: if (isPrimary) {
        stringResource(R.string.channel_primary)
    } else {
        stringResource(R.string.channel_number, state.channel)
    }
}

/** How a sender is called. The number is always part of it, since anyone can choose any name. */
@Composable
fun senderOf(state: MainState, node: NodeId): String = state.nameOf(node) ?: node.toString()

@Composable
private fun Conversation(
    state: MainState,
    mode: TalkMode,
    level: StateFlow<Float>,
    isBluetoothRefused: Boolean,
    isMicrophoneRefused: Boolean,
    actions: TalkActions,
    modifier: Modifier,
) {
    val sound = state.node?.sound
    val feed = remember(state.messages, state.voices) { feedOf(state.messages, state.voices).asReversed() }
    val isLive = mode == TalkMode.HELD || mode == TalkMode.HANDS_FREE || sound?.heard != null
    val speaking = state.messages.find { it.id == sound?.speaking }
    val list = rememberLazyListState()
    LaunchedEffect(feed.firstOrNull()?.key, isLive) { list.animateScrollToItem(0) }
    Column(modifier.fillMaxWidth()) {
        if (speaking?.from != null) Speaker(state, speaking, Modifier.padding(start = 16.dp, end = 16.dp, top = 14.dp))
        LazyColumn(
            modifier = Modifier.weight(1f).fillMaxWidth(),
            state = list,
            reverseLayout = true,
            contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 14.dp, bottom = 18.dp),
            // A conversation that does not fill the screen starts at the top, under the radio.
            verticalArrangement = Arrangement.spacedBy(14.dp, Alignment.Top),
        ) {
            item(key = "help") { Help(state, isBluetoothRefused, isMicrophoneRefused, actions) }
            if (isLive) {
                item(key = "live") {
                    val title = state.target?.let { stringResource(R.string.talk_live_alone, senderOf(state, it)) }
                        ?: stringResource(R.string.talk_live)
                    Live(title, sound?.heard, sound?.isListening == true, level)
                }
            }
            items(feed, key = { it.key }) { item ->
                when (item) {
                    is FeedItem.Message -> if (item.message.from == null) {
                        Sent(state, item.message)
                    } else {
                        Heard(state, item.message, actions)
                    }

                    is FeedItem.VoiceArrived -> VoiceArrived(state, item.node)
                }
            }
            if (feed.isEmpty() && !isLive) item(key = "empty") { Empty(state) }
        }
    }
}

/** What stands in the way of talking, and what to do about it. Nothing, most of the time. */
@Composable
private fun Help(state: MainState, isBluetoothRefused: Boolean, isMicrophoneRefused: Boolean, actions: TalkActions) {
    val node = state.node
    val host = state.host
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        when {
            isBluetoothRefused && node == null -> {
                HelpCard(R.string.problem_bluetooth_title, stringResource(R.string.problem_bluetooth)) {
                    BrandButton(stringResource(R.string.action_allow), actions.onStart, Modifier.fillMaxWidth())
                    TextLink(
                        stringResource(R.string.permission_open_settings),
                        actions.onAndroidSettings,
                        Modifier.fillMaxWidth(),
                    )
                }
            }

            host is HostState.Failed -> {
                StartHelp(host.reason, hasRadio = state.savedRadio != null, actions)
            }

            node != null && node.radio !is RadioState.Connected -> {
                // Connecting takes a few seconds every time. Advice is for when it takes longer.
                var isSlow by remember { mutableStateOf(false) }
                LaunchedEffect(node.radio) {
                    isSlow = false
                    delay(PATIENCE_MILLIS)
                    isSlow = true
                }
                if (node.radio != RadioState.Connecting || isSlow) RadioHelp(node.radio, actions)
            }
        }
        if (node != null) {
            val sound = node.sound
            val problem = when (sound.problem) {
                SoundProblem.HEARING_MODEL_MISSING -> R.string.problem_hearing_model
                SoundProblem.LISTENING_FAILED -> R.string.problem_listening
                SoundProblem.SPEAKING_FAILED -> R.string.problem_speaking
                null -> null
            }
            problem?.let { Remark(stringResource(it), isBad = true) }
            if (sound.isBlocked) Remark(stringResource(R.string.status_blocked), isBad = false)
            if (isMicrophoneRefused && !node.canListen) {
                Remark(stringResource(R.string.permission_in_settings), isBad = false, actions.onAndroidSettings)
            }
        }
    }
}

/** Why no node could be started, and the way out. */
@Composable
private fun StartHelp(reason: HostState.Failed.Reason, hasRadio: Boolean, actions: TalkActions) {
    val wide = Modifier.fillMaxWidth()
    when (reason) {
        HostState.Failed.Reason.NO_RADIO_CHOSEN -> {
            // With a radio the node starts by itself, and there is nothing to say.
            if (!hasRadio) {
                HelpCard(R.string.radio_none, stringResource(R.string.problem_no_radio)) {
                    BrandButton(stringResource(R.string.radio_choose), actions.onRadio, wide)
                }
            }
        }

        HostState.Failed.Reason.MODELS_MISSING -> {
            HelpCard(R.string.problem_models_title, stringResource(R.string.problem_models_missing)) {
                BrandButton(stringResource(R.string.setup_models_title), actions.onModels, wide)
                BrandButton(stringResource(R.string.action_retry), actions.onStart, wide, ButtonKind.PLAIN)
            }
        }

        HostState.Failed.Reason.ENGINE_FAILED -> {
            HelpCard(R.string.problem_engine_title, stringResource(R.string.problem_engine)) {
                BrandButton(stringResource(R.string.action_retry), actions.onStart, wide)
            }
        }
    }
}

@Composable
private fun RadioHelp(radio: RadioState, actions: TalkActions) {
    if (radio is RadioState.Failed && radio.problem == RadioProblem.FIRMWARE_TOO_OLD) {
        HelpCard(R.string.help_firmware_title, stringResource(R.string.status_radio_firmware)) {
            BrandButton(
                stringResource(R.string.radio_choose_other),
                actions.onRadio,
                Modifier.fillMaxWidth(),
                ButtonKind.PLAIN,
            )
        }
        return
    }
    val title = if (radio == RadioState.Connecting) R.string.help_radio_connecting_title else R.string.help_radio_title
    HelpCard(title, text = null) {
        for (check in listOf(R.string.help_radio_on, R.string.help_radio_near, R.string.help_radio_free)) {
            Row(
                modifier = Modifier.heightIn(min = 30.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Dot(palette.ink)
                Text(stringResource(check), style = Type.body, color = palette.ink)
            }
        }
        Box(Modifier.height(4.dp))
        if (radio is RadioState.Failed) {
            BrandButton(stringResource(R.string.action_retry), actions.onReconnect, Modifier.fillMaxWidth())
        }
        BrandButton(
            stringResource(R.string.radio_choose_other),
            actions.onRadio,
            Modifier.fillMaxWidth(),
            ButtonKind.PLAIN,
        )
    }
}

@Composable
private fun HelpCard(title: Int, text: String?, content: @Composable () -> Unit) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .hardShadow(palette.shadow, CardShape, 5.dp)
            .clip(CardShape)
            .background(palette.card)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        StatusText(stringResource(title), Modifier.semantics { heading() }, style = Type.heading)
        if (text != null) Text(text, Modifier.padding(bottom = 6.dp), style = Type.body, color = palette.ink)
        content()
    }
}

/** A short remark in the conversation, about something that is not a message. */
@Composable
private fun Remark(text: String, isBad: Boolean, onClick: (() -> Unit)? = null) {
    Box(Modifier.fillMaxWidth(), Alignment.Center) {
        StatusText(
            text = text,
            modifier = Modifier
                .hardShadow(palette.shadow, NoticeShape)
                .clip(NoticeShape)
                .background(palette.card)
                .then(if (onClick != null) Modifier.clickable(role = Role.Button, onClick = onClick) else Modifier)
                .padding(horizontal = 14.dp, vertical = 8.dp),
            isError = isBad,
            style = Type.small.copy(fontWeight = FontWeight(700)),
        )
    }
}

/** How long the radio may take to connect before the screen offers advice. */
private const val PATIENCE_MILLIS = 8_000L

private val NoticeShape = RoundedCornerShape(18.dp)
private val HeardShape = RoundedCornerShape(16.dp, 16.dp, 16.dp, 4.dp)
private val SenderShape = RoundedCornerShape(12.dp)
private val SentShape = RoundedCornerShape(16.dp, 16.dp, 4.dp, 16.dp)

@Composable
private fun Empty(state: MainState) {
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Remark(stringResource(R.string.messages_empty), isBad = false)
        if (state.node?.canSpeak == false) Remark(stringResource(R.string.status_cannot_speak), isBad = false)
    }
}

/** The face of a sender: the picture of their voice if it is known, their colour and first letter if not. */
@Composable
fun Face(
    state: MainState,
    node: NodeId,
    size: Dp,
    // By night a bubble is as dark as the ink.
    back: Color = if (palette.isDark) Brand.Hollow else Brand.Ink,
) {
    val voice = state.voices[node]?.profile
    val color = Brand.colorOf(node)
    if (voice != null) {
        VoiceAvatar(remember(voice) { levelsOf(voice) }, color, size, back = back)
    } else {
        Box(Modifier.size(size).clip(CircleShape).background(back), Alignment.Center) {
            val letter = state.nameOf(node)?.firstOrNull { it.isLetterOrDigit() }?.uppercase() ?: "?"
            Text(letter, style = Type.label.copy(fontSize = (size.value * 0.42f).sp), color = color)
        }
    }
}

/** The voice of a node arrived. It is also the moment to say what a voice does not prove. */
@Composable
private fun VoiceArrived(state: MainState, node: NodeId) {
    Box(Modifier.fillMaxWidth(), Alignment.Center) {
        Row(
            modifier = Modifier
                .hardShadow(palette.shadow, NoticeShape)
                .clip(NoticeShape)
                .background(palette.card)
                .padding(start = 6.dp, end = 14.dp, top = 6.dp, bottom = 6.dp)
                .semantics(mergeDescendants = true) {},
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Face(state, node, 32.dp)
            Column {
                Text(
                    text = pluralStringResource(
                        R.plurals.voice_arrived,
                        PROFILE_BYTES,
                        senderOf(state, node),
                        PROFILE_BYTES,
                    ),
                    style = Type.small.copy(fontSize = 13.sp, fontWeight = FontWeight(700)),
                    color = palette.ink,
                )
                Text(
                    stringResource(R.string.voice_is_no_proof),
                    style = Type.small.copy(fontSize = 12.sp, lineHeight = 16.sp),
                    color = palette.quiet,
                )
            }
        }
    }
}

/** A message of somebody else, with a border in their colour. Pressing the sender is the way to talk to them alone. */
@Composable
private fun Heard(state: MainState, message: ChatMessage, actions: TalkActions) {
    val from = message.from ?: return
    val isSpeaking = state.node?.sound?.speaking == message.id
    val canAnswer = state.node != null && state.target != from
    val canRepeat = state.node?.canSpeak == true && !isSpeaking
    Box(Modifier.fillMaxWidth().padding(end = 40.dp)) {
        Column(
            modifier = Modifier
                .hardShadow(palette.shadow, HeardShape, 5.dp)
                .clip(HeardShape)
                .background(palette.card)
                .border(4.dp, Brand.colorOf(from), HeardShape)
                .padding(horizontal = 14.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier
                    .clip(SenderShape)
                    .clickable(
                        enabled = canAnswer,
                        role = Role.Button,
                        onClickLabel = stringResource(R.string.talk_alone_label, senderOf(state, from)),
                        onClick = { actions.onTalkTo(from) },
                    )
                    .semantics(mergeDescendants = true) {},
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Face(state, from, 44.dp)
                Column {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        val name = state.nameOf(from)
                        val bold = Type.label.copy(fontSize = 15.sp)
                        if (name != null) Text(name, style = bold, color = palette.ink, maxLines = 1)
                        Text(
                            from.toString(),
                            style = Type.mono.copy(fontWeight = FontWeight(500), fontSize = 12.sp),
                            color = palette.quiet,
                        )
                    }
                    val how = when {
                        message.isUnspoken -> R.string.message_unspoken
                        message.voice == ChatMessage.SpokenVoice.THEIRS -> R.string.message_their_voice
                        message.voice == ChatMessage.SpokenVoice.NEUTRAL -> R.string.message_neutral_voice
                        state.node?.canSpeak == false -> R.string.message_text_only
                        else -> R.string.message_waiting
                    }
                    Text(stringResource(how), style = Type.small.copy(fontSize = 13.sp), color = palette.quiet)
                }
            }
            Text(
                text = message.text,
                style = if (isSpeaking) Type.body.copy(fontSize = 19.sp, lineHeight = 25.sp) else Type.body,
                fontWeight = if (isSpeaking) FontWeight(600) else null,
                color = palette.ink,
            )
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Row(
                    modifier = Modifier.weight(1f).semantics(mergeDescendants = true) {},
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        bytesText(bytesOf(message.text)),
                        style = Type.mono,
                        color = palette.ink,
                    )
                    if (message.isDirect) {
                        Text(
                            stringResource(R.string.message_direct),
                            style = Type.small.copy(fontSize = 13.sp),
                            color = palette.quiet,
                        )
                    }
                }
                if (!message.isDirect && canRepeat) {
                    Pill(R.drawable.ic_again, R.string.message_again) { actions.onAgain(message.id) }
                }
            }
            // What came to the user alone is answered the same way, and the button says so.
            if (message.isDirect && (canAnswer || canRepeat)) {
                Row(Modifier.align(Alignment.End), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    if (canAnswer) Pill(R.drawable.ic_reply, R.string.message_reply) { actions.onTalkTo(from) }
                    if (canRepeat) Pill(R.drawable.ic_again, R.string.message_again) { actions.onAgain(message.id) }
                }
            }
        }
    }
}

/** A small button under a message. */
@Composable
private fun Pill(icon: Int, text: Int, onClick: () -> Unit) {
    Row(
        modifier = Modifier
            .heightIn(min = 44.dp)
            .clip(CircleShape)
            .border(2.dp, palette.ink, CircleShape)
            .clickable(role = Role.Button, onClick = onClick)
            .padding(horizontal = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Icon(painterResource(icon), null, Modifier.size(18.dp), palette.ink)
        Text(
            stringResource(text),
            style = Type.small.copy(fontWeight = FontWeight(700)),
            color = palette.ink,
        )
    }
}

/**
 * A message of the user, with its size and what became of it. One for a single node has a border in the colour of
 * that node, as the messages of that node have.
 */
@Composable
private fun Sent(state: MainState, message: ChatMessage) {
    val to = message.to
    Box(Modifier.fillMaxWidth().padding(start = 48.dp), Alignment.CenterEnd) {
        Column(
            modifier = Modifier
                .hardShadow(palette.shadow, SentShape, 5.dp)
                .clip(SentShape)
                .background(palette.card)
                .then(if (to != null) Modifier.border(4.dp, Brand.colorOf(to), SentShape) else Modifier)
                .padding(horizontal = 14.dp, vertical = 12.dp)
                .semantics(mergeDescendants = true) {},
            verticalArrangement = Arrangement.spacedBy(3.dp),
        ) {
            Text(
                text = to?.let { stringResource(R.string.message_from_me_alone, senderOf(state, it)) }
                    ?: stringResource(R.string.message_from_me),
                style = Type.small.copy(fontWeight = FontWeight(800)),
                color = palette.quiet,
            )
            Text(message.text, style = Type.body, color = palette.ink)
            Row(Modifier.padding(top = 5.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(bytesText(bytesOf(message.text)), style = Type.mono, color = palette.ink)
                val (delivery, isBad) = when (message.delivery) {
                    ChatMessage.DeliveryState.SENDING -> R.string.message_sending to false
                    ChatMessage.DeliveryState.RECEIVED -> R.string.message_received to false
                    ChatMessage.DeliveryState.HEARD -> R.string.message_heard to false
                    ChatMessage.DeliveryState.NOT_CONFIRMED -> R.string.message_not_confirmed to false
                    ChatMessage.DeliveryState.NO_KEY -> R.string.message_no_key to true
                    ChatMessage.DeliveryState.NOT_SENT -> R.string.message_not_sent to true
                    null -> return@Row
                }
                StatusText(
                    text = stringResource(delivery),
                    isError = isBad,
                    style = Type.small.copy(fontSize = 13.sp, fontWeight = FontWeight(if (isBad) 700 else 400)),
                    color = palette.quiet,
                )
            }
        }
    }
}

/** What the user is saying right now, as far as it is recognised, and how much of a message it fills. */
@Composable
private fun Live(title: String, heard: String?, isListening: Boolean, level: StateFlow<Float>) {
    val colors = palette
    val text = heard.orEmpty()
    val bytes = bytesOf(text)
    Box(Modifier.fillMaxWidth().padding(start = 24.dp), Alignment.CenterEnd) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .hardShadow(colors.shadow, SentShape, 5.dp)
                .clip(SentShape)
                .background(colors.card)
                .border(4.dp, colors.main, SentShape)
                .padding(start = 16.dp, end = 16.dp, top = 14.dp, bottom = 16.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    title,
                    Modifier.weight(1f),
                    style = Type.small.copy(fontWeight = FontWeight(800)),
                    color = colors.ink,
                )
                // Shows that the microphone works. It says nothing to somebody who cannot see it.
                val loudness by level.collectAsStateWithLifecycle()
                LevelBars(
                    if (isListening) loudness else 0f,
                    colors.good,
                    Modifier.size(32.dp, 22.dp).clearAndSetSemantics {},
                )
            }
            val waiting = if (isListening) R.string.talk_listening else R.string.talk_preparing
            // Changes several times a second. Reading it out would keep a screen reader talking over the user.
            Text(
                text = text.ifEmpty { stringResource(waiting) },
                modifier = Modifier.padding(top = 6.dp),
                style = Type.body.copy(fontSize = 22.sp, lineHeight = 28.sp, fontWeight = FontWeight(700)),
                color = if (text.isEmpty()) colors.quiet else colors.ink,
            )
            Box(Modifier.padding(top = 14.dp).fillMaxWidth().height(8.dp).clip(CircleShape).background(colors.track)) {
                // The bar starts again with every message that the text fills.
                val rest = bytes % MAX_TEXT_BYTES
                val share = if (bytes > 0 && rest == 0) 1f else rest.toFloat() / MAX_TEXT_BYTES
                Box(Modifier.fillMaxWidth(share).height(8.dp).clip(CircleShape).background(Brand.Teal))
            }
            Size(text, Modifier.padding(top = 6.dp))
        }
    }
}

/** The size of a text that is not sent yet: of one message, or of how many it takes. */
@Composable
private fun Size(text: String, modifier: Modifier = Modifier) {
    val bytes = bytesOf(text)
    // Half a pair of characters cannot be sent. Sending replaces it, and so does counting.
    val messages = remember(text) { TextMessages.split(text.encodeToByteArray().decodeToString()).size }
    Row(modifier.clearAndSetSemantics {}, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        if (messages <= 1) {
            Text(
                pluralStringResource(R.plurals.bytes_of, MAX_TEXT_BYTES, bytes, MAX_TEXT_BYTES),
                style = Type.mono,
                color = palette.ink,
            )
            Text(
                stringResource(R.string.talk_in_message),
                style = Type.small.copy(fontSize = 13.sp),
                color = palette.quiet,
            )
        } else {
            Text(bytesText(bytes), style = Type.mono, color = palette.ink)
            Text(
                pluralStringResource(R.plurals.talk_in_messages, messages, messages),
                style = Type.small.copy(fontSize = 13.sp),
                color = palette.quiet,
            )
        }
    }
}

/** Who is speaking, large enough to see from an arm's length. */
@Composable
private fun Speaker(state: MainState, message: ChatMessage, modifier: Modifier) {
    val from = message.from ?: return
    val color = Brand.colorOf(from)
    val voice = state.voices[from]?.profile?.takeIf { message.voice == ChatMessage.SpokenVoice.THEIRS }
    Row(
        modifier = modifier
            .fillMaxWidth()
            .clip(CardShape)
            .background(Brand.Ink)
            .padding(14.dp)
            .semantics(mergeDescendants = true) {},
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Box(
            modifier = Modifier
                .size(84.dp)
                .clip(CircleShape)
                .background(color)
                .padding(4.dp)
                .clip(CircleShape)
                .background(Brand.Hollow),
            contentAlignment = Alignment.Center,
        ) {
            if (voice != null) {
                val levels = remember(voice) { levelsOf(voice) }
                VoicePrint(
                    levels,
                    color,
                    Modifier.size(76.dp),
                    strokes = 48,
                    base = 50f,
                    reach = 70f,
                    width = 6f,
                    hollow = null,
                )
            } else {
                Face(state, from, 76.dp)
            }
        }
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(senderOf(state, from), style = Type.heading, color = Color.White, maxLines = 1)
            val how = if (voice != null) R.string.speaking_their_voice else R.string.speaking_neutral_voice
            StatusText(stringResource(how), style = Type.small, color = Brand.SoftOnDark)
            val played = (loop(2_400, still = 0.45f).value * WAVE.size).toInt()
            WaveBars(Color.White, played, Modifier.fillMaxWidth().height(30.dp))
        }
    }
}

/** The talk button with the way to typing on one side and the lock on the other, and what the button does. */
@Composable
private fun Console(
    state: MainState,
    mode: TalkMode,
    isLow: Boolean,
    actions: TalkActions,
    onType: () -> Unit,
    modifier: Modifier,
) {
    val target = state.target
    val speaker = state.messages.find { it.id == state.node?.sound?.speaking }?.from
    val (title, hint) = when (mode) {
        TalkMode.STOPPED -> stringResource(R.string.talk_stopped) to stringResource(R.string.talk_stopped_hint)

        TalkMode.WAITING -> if (state.host == HostState.Starting) {
            stringResource(R.string.talk_starting) to stringResource(R.string.talk_starting_hint)
        } else {
            stringResource(R.string.talk_waiting) to stringResource(R.string.talk_waiting_hint)
        }

        TalkMode.NO_MICROPHONE -> stringResource(R.string.talk_no_microphone) to
            stringResource(R.string.talk_no_microphone_hint)

        TalkMode.IDLE -> stringResource(R.string.talk_hold) to idleHint(state)

        TalkMode.ANSWER -> stringResource(R.string.talk_answer) to
            stringResource(R.string.talk_answer_hint, speaker?.let { senderOf(state, it) }.orEmpty())

        TalkMode.HELD -> stringResource(R.string.talk_release) to stringResource(R.string.talk_release_hint)

        TalkMode.HANDS_FREE -> stringResource(R.string.talk_hands_free) to stringResource(R.string.talk_hands_free_hint)
    }
    val canTalk = mode in setOf(TalkMode.IDLE, TalkMode.ANSWER, TalkMode.HELD, TalkMode.HANDS_FREE)
    Column(
        modifier = modifier.fillMaxWidth().padding(start = 16.dp, end = 16.dp, bottom = 14.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(26.dp)) {
            RoundButton(
                icon = R.drawable.ic_keyboard,
                label = stringResource(R.string.talk_keyboard),
                onClick = onType,
                isEnabled = state.isConnected,
            )
            TalkButton(mode, if (isLow) 104.dp else 156.dp, title, actions)
            val isLocked = mode == TalkMode.HANDS_FREE
            RoundButton(
                icon = if (isLocked) R.drawable.ic_lock else R.drawable.ic_lock_open,
                label = stringResource(if (isLocked) R.string.talk_unlock else R.string.talk_lock),
                onClick = { actions.onHandsFree(!isLocked) },
                back = if (isLocked || mode == TalkMode.HELD) Brand.Ink else palette.card,
                tint = if (isLocked || mode == TalkMode.HELD) Brand.Sun else palette.ink,
                isEnabled = canTalk,
            )
        }
        if (isLow && target != null) {
            Alone(state, target, actions.onTalkTo, Modifier.padding(top = 12.dp))
            return@Column
        }
        // What the button does is its name for a screen reader, so the title is not read twice.
        Text(
            text = title,
            modifier = Modifier.padding(top = 18.dp).clearAndSetSemantics {},
            style = Type.heading.copy(fontSize = 22.sp, lineHeight = 26.sp),
            color = Color.White,
        )
        StatusText(hint, Modifier.padding(top = 2.dp), style = Type.small, color = Brand.SoftOnDark)
    }
}

/** Who hears what the user says next, which is the one thing to know before talking. */
@Composable
private fun idleHint(state: MainState): String {
    val target = state.target ?: return stringResource(R.string.talk_hold_hint, channelOf(state))
    val text = when (state.privacyOf(target)) {
        Privacy.ENCRYPTED -> R.string.talk_hold_hint_alone
        Privacy.OPEN -> R.string.talk_hold_hint_open
        Privacy.NO_KEY -> R.string.talk_hold_hint_no_key
    }
    return stringResource(text, senderOf(state, target))
}

/** Typing instead of talking: the text, how much of a message it fills, and the way back to the button. */
@Composable
private fun Typing(state: MainState, onSend: (String) -> Unit, onClose: () -> Unit, modifier: Modifier) {
    val draft = rememberTextFieldState()
    val text = draft.text.toString()
    Column(
        modifier = modifier.fillMaxWidth().padding(start = 16.dp, end = 16.dp, bottom = 14.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            val hint = state.target?.let { stringResource(R.string.message_hint_alone, senderOf(state, it)) }
                ?: stringResource(R.string.message_hint, channelOf(state))
            MessageField(draft, hint, Modifier.weight(1f))
            RoundButton(
                icon = R.drawable.ic_send,
                label = stringResource(R.string.message_send),
                onClick = {
                    onSend(text)
                    draft.clearText()
                },
                back = palette.main,
                tint = palette.onMain,
                isEnabled = text.isNotBlank() && state.isConnected,
            )
        }
        Row(
            modifier = Modifier
                .hardShadow(palette.shadow, NoticeShape)
                .clip(NoticeShape)
                .background(palette.card)
                .padding(start = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Size(text, Modifier.weight(1f))
            Box(
                modifier = Modifier
                    .size(TouchTarget)
                    .clip(CircleShape)
                    .clickable(
                        role = Role.Button,
                        onClickLabel = stringResource(R.string.talk_keyboard_close),
                        onClick = onClose,
                    ),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    painterResource(R.drawable.ic_mic),
                    stringResource(R.string.talk_keyboard_close),
                    Modifier.size(24.dp),
                    palette.ink,
                )
            }
        }
    }
}
