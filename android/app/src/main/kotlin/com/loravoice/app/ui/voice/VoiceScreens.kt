package com.loravoice.app.ui.voice

import android.Manifest
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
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
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.loravoice.app.R
import com.loravoice.app.service.Permissions
import com.loravoice.app.settings.Settings
import com.loravoice.app.settings.SharingMode
import com.loravoice.app.ui.Brand
import com.loravoice.app.ui.BrandButton
import com.loravoice.app.ui.ButtonKind
import com.loravoice.app.ui.CheckRow
import com.loravoice.app.ui.ChoiceRow
import com.loravoice.app.ui.Note
import com.loravoice.app.ui.NoteShape
import com.loravoice.app.ui.OnLeave
import com.loravoice.app.ui.SectionTitle
import com.loravoice.app.ui.StatusText
import com.loravoice.app.ui.StepBars
import com.loravoice.app.ui.StepPage
import com.loravoice.app.ui.TextLink
import com.loravoice.app.ui.TitleBlock
import com.loravoice.app.ui.Type
import com.loravoice.app.ui.VoicePrint
import com.loravoice.app.ui.WAVE
import com.loravoice.app.ui.WaveBars
import com.loravoice.app.ui.appViewModel
import com.loravoice.app.ui.bytesText
import com.loravoice.app.ui.loop
import com.loravoice.app.ui.openAppSettings
import com.loravoice.app.ui.palette
import com.loravoice.app.ui.settings.SettingsState
import com.loravoice.app.ui.settings.SettingsViewModel
import com.loravoice.app.voice.VoiceRecorder
import com.loravoice.protocol.NodeId
import com.loravoice.protocol.VoiceProfile
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class VoiceActions(
    /** Starts a recording. The user has agreed to it. */
    val onRecord: () -> Unit = {},
    val onFinish: () -> Unit = {},
    val onCancel: () -> Unit = {},
    val onDelete: () -> Unit = {},
    /** Speaks a sentence in the user's voice, or stops it. */
    val onSample: () -> Unit = {},
    val onSharing: (SharingMode) -> Unit = {},
    val onChosen: (NodeId, Boolean) -> Unit = { _, _ -> },
    val onAndroidSettings: () -> Unit = {},
    /** Leaves the screens of the voice, with or without one. */
    val onDone: () -> Unit = {},
)

/** Records the user's voice, shows it and lets them decide who may have it. A step of the setup, and there later. */
@Composable
fun VoiceRoute(isSetup: Boolean, onDone: () -> Unit) {
    val voice = appViewModel(::VoiceViewModel)
    val state by voice.state.collectAsStateWithLifecycle()
    val settings = appViewModel(::SettingsViewModel)
    val sharing by settings.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    var wasRefused by rememberSaveable { mutableStateOf(false) }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
        wasRefused = !isGranted
        if (isGranted) voice.record()
    }
    val sentence = stringResource(R.string.voice_sample_sentence)
    // Android silences the microphone of an app that is not visible, and nobody listens to a sample then.
    OnLeave {
        voice.cancel()
        voice.stopSample()
    }
    VoiceScreen(
        state = state,
        sharing = sharing,
        isSetup = isSetup,
        isMicrophoneRefused = wasRefused,
        actions = VoiceActions(
            onRecord = {
                if (Permissions.areGranted(context, Permissions.MICROPHONE)) {
                    voice.record()
                } else {
                    ask.launch(Manifest.permission.RECORD_AUDIO)
                }
            },
            onFinish = voice::finish,
            onCancel = voice::cancel,
            onDelete = voice::delete,
            onSample = { voice.toggleSample(sentence) },
            onSharing = settings::setSharingMode,
            onChosen = settings::setChosen,
            onAndroidSettings = { openAppSettings(context) },
            onDone = {
                voice.stopSample()
                onDone()
            },
        ),
    )
}

@Composable
fun VoiceScreen(
    state: VoiceState,
    sharing: SettingsState,
    isSetup: Boolean,
    isMicrophoneRefused: Boolean,
    actions: VoiceActions,
) {
    // The user wants another recording although there is a voice.
    var isAgain by rememberSaveable { mutableStateOf(false) }
    LaunchedEffect(state.profile) { isAgain = false }
    val profile = state.profile
    when {
        state.recording !is RecordingState.Idle -> {
            RecordingScreen(state.recording, isSetup, actions)
        }

        profile != null && !isAgain -> {
            ReadyScreen(profile, state, sharing, isSetup, actions, onAgain = { isAgain = true })
        }

        else -> {
            IntroScreen(
                state = state,
                isSetup = isSetup,
                isMicrophoneRefused = isMicrophoneRefused,
                actions = actions,
                onLeave = if (profile != null) ({ isAgain = false }) else actions.onDone,
            )
        }
    }
}

/** Says what a voice profile is and what sharing it means, and asks for consent. */
@Composable
private fun IntroScreen(
    state: VoiceState,
    isSetup: Boolean,
    isMicrophoneRefused: Boolean,
    actions: VoiceActions,
    onLeave: () -> Unit,
) {
    // Consent is asked for before every recording, since the next one may be of somebody else.
    var hasConsent by remember { mutableStateOf(false) }
    val isReady = state.availability == VoiceAvailability.READY
    StepPage(
        isSceneDark = true,
        scene = { Story(state.profile) },
        buttons = {
            BrandButton(
                text = stringResource(if (state.hasVoice) R.string.voice_record_again else R.string.voice_record),
                onClick = actions.onRecord,
                modifier = Modifier.fillMaxWidth(),
                isEnabled = isReady && hasConsent,
            )
            if (isMicrophoneRefused) {
                TextLink(
                    stringResource(R.string.permission_open_settings),
                    actions.onAndroidSettings,
                    Modifier.fillMaxWidth(),
                )
            }
            val leave = when {
                state.hasVoice -> R.string.action_back
                isSetup -> R.string.voice_not_now
                else -> R.string.action_back
            }
            TextLink(stringResource(leave), onLeave, Modifier.fillMaxWidth())
        },
    ) {
        if (isSetup) StepBars(2)
        val longest = VoiceRecorder.MAX_SECONDS
        val length = pluralStringResource(R.plurals.voice_intro_length, longest, VoiceRecorder.MIN_SECONDS, longest)
        val size = pluralStringResource(R.plurals.voice_intro_size, PROFILE_BYTES, PROFILE_BYTES)
        TitleBlock(stringResource(R.string.voice_title), "$length $size")
        Note(R.drawable.ic_warning, stringResource(R.string.voice_risk))
        (state.recording as? RecordingState.Idle)?.problem?.let { StatusText(stringResource(it), isError = true) }
        when (state.availability) {
            VoiceAvailability.UNSUPPORTED -> {
                Text(stringResource(R.string.voice_not_supported), style = Type.body, color = palette.ink)
            }

            VoiceAvailability.MODEL_MISSING -> {
                Text(stringResource(R.string.voice_needs_model), style = Type.body, color = palette.ink)
            }

            VoiceAvailability.READY -> {
                CheckRow(stringResource(R.string.voice_consent), hasConsent, { hasConsent = it })
                if (isMicrophoneRefused) {
                    StatusText(stringResource(R.string.voice_microphone_needed), isError = true)
                    Text(stringResource(R.string.permission_in_settings), style = Type.small, color = palette.quiet)
                }
            }
        }
    }
}

/** A recording becomes a voice, and the voice fits into a few bytes: the story of this step as a picture. */
@Composable
private fun Story(profile: VoiceProfile?) {
    val clock = WindowInsets.statusBars.asPaddingValues().calculateTopPadding()
    // Without a voice of the user the picture shows one that nobody has.
    val levels = remember(profile) {
        profile?.let(::levelsOf) ?: List(192) { 7.5f + 6f * sin(it * 0.37f) * cos(it * 0.11f) }
    }
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(156.dp + clock)
            .background(palette.deep)
            .padding(top = clock)
            .clearAndSetSemantics {},
        horizontalArrangement = Arrangement.spacedBy(10.dp, Alignment.CenterHorizontally),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        WaveBars(Color.White, WAVE.size, Modifier.width(78.dp).height(54.dp))
        Icon(painterResource(R.drawable.ic_arrow), null, Modifier.size(22.dp), Brand.Mint)
        VoicePrint(levels, Brand.Sun, Modifier.size(108.dp), strokes = 64, width = 3.4f)
        Icon(painterResource(R.drawable.ic_arrow), null, Modifier.size(22.dp), Brand.Mint)
        Text(
            text = bytesText(PROFILE_BYTES),
            modifier = Modifier
                .clip(RoundedCornerShape(8.dp))
                .background(Brand.Sun)
                .padding(horizontal = 10.dp, vertical = 8.dp),
            style = Type.mono.copy(fontSize = 15.sp),
            color = Brand.Ink,
        )
    }
}

/** A ring that fills as the recording gets long enough, with a stroke for every moment of it. */
@Composable
private fun RecordingScreen(recording: RecordingState, isSetup: Boolean, actions: VoiceActions) {
    val progress = (recording as? RecordingState.Recording)?.progress
    val heard = (recording as? RecordingState.Recording)?.levels.orEmpty()
    val ring = RecordingState.Recording.RING_SIZE
    val isComputing = recording is RecordingState.Computing
    val seconds = progress?.seconds ?: 0
    val missing = VoiceRecorder.MIN_SECONDS - seconds
    StepPage(
        onDark = true,
        buttons = {
            if (!isComputing) {
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    val wide = Modifier.weight(1f)
                    BrandButton(
                        stringResource(R.string.action_cancel),
                        actions.onCancel,
                        wide,
                        ButtonKind.PLAIN,
                        onDark = true,
                    )
                    BrandButton(
                        stringResource(R.string.voice_finish),
                        actions.onFinish,
                        wide,
                        ButtonKind.SUN,
                        isEnabled = missing <= 0,
                    )
                }
            }
            Text(
                text = stringResource(R.string.voice_forgotten),
                modifier = Modifier.fillMaxWidth().padding(top = 6.dp),
                style = Type.small,
                color = Brand.QuietOnDark,
                textAlign = TextAlign.Center,
            )
        },
    ) {
        if (isSetup) StepBars(2, onDark = true)
        Row(verticalAlignment = Alignment.Bottom) {
            StatusText(
                text = stringResource(if (isComputing) R.string.voice_computing else R.string.voice_recording),
                modifier = Modifier.weight(1f).semantics { heading() },
                style = Type.title,
                color = Brand.OnDark,
            )
            if (!isComputing) {
                Text(
                    text = stringResource(R.string.voice_time, seconds / 60, seconds % 60),
                    modifier = Modifier.clearAndSetSemantics {},
                    style = Type.mono.copy(fontSize = 26.sp, lineHeight = 30.sp),
                    color = Brand.Sun,
                )
            }
        }
        val spoken = stringResource(R.string.voice_seconds, seconds, VoiceRecorder.MIN_SECONDS)
        Box(
            modifier = Modifier
                .align(Alignment.CenterHorizontally)
                .widthIn(max = 300.dp)
                .fillMaxWidth()
                .aspectRatio(1f)
                .clearAndSetSemantics { contentDescription = spoken },
            contentAlignment = Alignment.Center,
        ) {
            // A stroke for each tenth of a second, as long as it was loud. Speech seldom fills a third of the range.
            val strokes = List(ring) { index ->
                val loudness = heard.getOrNull(index)?.let { (it * 3f).coerceAtMost(1f) }
                if (loudness == null && !isComputing) 8.5f else 8.5f + 6.5f * (loudness ?: 1f)
            }
            val turn = if (isComputing) loop(1_400).value else 1f
            VoicePrint(
                levels = strokes,
                color = Brand.Sun,
                modifier = Modifier.fillMaxWidth().aspectRatio(1f),
                base = 62f,
                reach = 34f,
                width = 2.4f,
                share = if (isComputing) turn else heard.size.toFloat() / ring,
            )
            Icon(painterResource(R.drawable.ic_mic), null, Modifier.size(44.dp), Color.White)
        }
        val advice = when {
            isComputing -> stringResource(R.string.voice_computing_text)
            missing > 0 -> pluralStringResource(R.plurals.voice_more_seconds, missing, missing)
            else -> pluralStringResource(R.plurals.voice_enough, VoiceRecorder.MAX_SECONDS, VoiceRecorder.MAX_SECONDS)
        }
        Text(
            text = advice,
            modifier = Modifier.fillMaxWidth(),
            style = Type.heading,
            color = Brand.OnDark,
            textAlign = TextAlign.Center,
        )
        if (!isComputing) {
            Text(
                text = stringResource(R.string.voice_read_aloud),
                modifier = Modifier.fillMaxWidth(),
                style = Type.body,
                color = Brand.QuietOnDark,
                textAlign = TextAlign.Center,
            )
        }
    }
}

/** Shows the voice that was made: its picture, its bytes and its sound, and asks who may have it. */
@Composable
private fun ReadyScreen(
    profile: VoiceProfile,
    state: VoiceState,
    sharing: SettingsState,
    isSetup: Boolean,
    actions: VoiceActions,
    onAgain: () -> Unit,
) {
    val packet = remember(profile) { profile.toByteArray() }
    val levels = remember(profile) { levelsOf(profile) }
    StepPage(
        onDark = true,
        buttons = {
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                val wide = Modifier.weight(1f)
                BrandButton(stringResource(R.string.voice_record_again), onAgain, wide, ButtonKind.PLAIN, onDark = true)
                val done = if (isSetup) R.string.action_continue else R.string.action_done
                BrandButton(stringResource(done), actions.onDone, wide, ButtonKind.SUN)
            }
            if (!isSetup) DeleteVoice(actions.onDelete)
        },
    ) {
        Text(
            text = stringResource(R.string.voice_ready_title),
            modifier = Modifier.semantics { heading() },
            style = Type.title,
            color = Brand.OnDark,
        )
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            val picture = stringResource(R.string.voice_picture)
            VoicePrint(levels, Brand.Sun, Modifier.size(150.dp).clearAndSetSemantics { contentDescription = picture })
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = bytesText(packet.size),
                    style = Type.mono.copy(fontSize = 28.sp, lineHeight = 30.sp),
                    color = Brand.Sun,
                )
                Text(
                    text = pluralStringResource(R.plurals.voice_ready_text, profile.dimension, profile.dimension),
                    style = Type.body.copy(fontSize = 15.sp),
                    color = Brand.QuietOnDark,
                )
            }
        }
        HexStrip(packet)
        if (state.availability == VoiceAvailability.READY) Sample(state.sample, actions.onSample)
        (state.recording as? RecordingState.Idle)?.problem?.let {
            StatusText(stringResource(it), color = palette.bad.takeIf { palette.isDark } ?: Brand.Signal)
        }
        SectionTitle(R.string.settings_sharing, onDark = true)
        SharingChoice(sharing, actions.onSharing, actions.onChosen, onDark = true)
    }
}

/**
 * The first bytes of the packet, in the colours of the website: what says that this is a voice, the model it is for,
 * the scale, and then the values, brighter the further they are from the middle.
 */
@Composable
private fun HexStrip(packet: ByteArray) {
    Column(Modifier.fillMaxWidth().clearAndSetSemantics {}, verticalArrangement = Arrangement.spacedBy(3.dp)) {
        for (row in 0 until HEX_ROWS) {
            Row(horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                for (column in 0 until HEX_COLUMNS) {
                    val index = row * HEX_COLUMNS + column
                    val byte = packet.getOrNull(index)?.toInt()?.and(0xFF)
                    val (back, front) = when {
                        byte == null -> {
                            Color.Transparent to Color.Transparent
                        }

                        index < 4 -> {
                            Brand.QuietOnDark to Brand.Ink
                        }

                        index < 8 -> {
                            Brand.Mint to Brand.Ink
                        }

                        index < 12 -> {
                            Color.White to Brand.Ink
                        }

                        else -> {
                            val strength = (abs((byte shr 4) - 7.5f) + abs((byte and 15) - 7.5f)) / 15f
                            lerp(Brand.Ink, Brand.Sun, 0.2f + strength * 0.6f) to Color.White
                        }
                    }
                    Box(
                        Modifier.weight(1f).height(24.dp).clip(RoundedCornerShape(4.dp)).background(back),
                        Alignment.Center,
                    ) {
                        Text(
                            text = byte?.toString(16)?.padStart(2, '0').orEmpty(),
                            style = Type.mono.copy(fontSize = 11.sp, lineHeight = 12.sp),
                            color = front,
                            maxLines = 1,
                        )
                    }
                }
            }
        }
    }
}

private const val HEX_ROWS = 2
private const val HEX_COLUMNS = 13

/** The size of a voice profile of the model in use, in bytes. */
const val PROFILE_BYTES = 112

/** The values of a profile for [VoicePrint]. */
fun levelsOf(profile: VoiceProfile): List<Float> = profile.levels().map { it.toFloat() }

@Composable
private fun Sample(state: SampleState, onSample: () -> Unit) {
    val isBusy = state !is SampleState.Idle
    val label = when (state) {
        is SampleState.Idle -> R.string.voice_sample
        SampleState.Preparing -> R.string.voice_sample_preparing
        SampleState.Speaking -> R.string.voice_sample_speaking
    }
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 60.dp)
                .clip(NoteShape)
                .border(2.dp, Brand.LineOnDark, NoteShape)
                .clickable(role = Role.Button, onClick = onSample)
                .padding(start = 8.dp, end = 12.dp, top = 8.dp, bottom = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Box(Modifier.size(44.dp).clip(CircleShape).background(Brand.Sun), Alignment.Center) {
                val icon = if (isBusy) R.drawable.ic_stop else R.drawable.ic_play
                Icon(painterResource(icon), null, Modifier.size(20.dp), Brand.Ink)
            }
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                StatusText(
                    stringResource(label),
                    style = Type.body.copy(fontWeight = FontWeight(600)),
                    color = Brand.OnDark,
                )
                val turn = if (state == SampleState.Speaking) loop(2_400, still = 1f).value else 0f
                WaveBars(Brand.Sun, (turn * WAVE.size).toInt(), Modifier.fillMaxWidth().height(20.dp))
            }
        }
        (state as? SampleState.Idle)?.problem?.let { StatusText(stringResource(it), color = Brand.SoftOnDark) }
    }
}

/** Who may have the voice. Nobody, until the user says otherwise. */
@Composable
fun SharingChoice(
    state: SettingsState,
    onMode: (SharingMode) -> Unit,
    onChosen: (NodeId, Boolean) -> Unit,
    onDark: Boolean = false,
) {
    val settings: Settings = state.settings
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Column(Modifier.selectableGroup(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            for (mode in SharingMode.entries) {
                val text = when (mode) {
                    SharingMode.NOBODY -> R.string.settings_sharing_nobody
                    SharingMode.EVERYONE -> R.string.settings_sharing_everyone
                    SharingMode.CHOSEN -> R.string.settings_sharing_chosen
                }
                ChoiceRow(stringResource(text), settings.sharingMode == mode, { onMode(mode) }, onDark = onDark)
            }
        }
        if (settings.sharingMode != SharingMode.CHOSEN) return@Column
        if (state.nodes.isEmpty()) {
            Text(
                text = stringResource(R.string.settings_sharing_no_nodes),
                style = Type.small,
                color = if (onDark) Brand.QuietOnDark else palette.quiet,
            )
        }
        for ((node, name) in state.nodes) {
            val label = if (name == null) node.toString() else "$name ($node)"
            CheckRow(label, node in settings.chosenNodes, { onChosen(node, it) }, onDark = onDark)
        }
    }
}

@Composable
fun DeleteVoice(onDelete: () -> Unit, onDark: Boolean = true) {
    var isAsking by rememberSaveable { mutableStateOf(false) }
    TextLink(
        text = stringResource(R.string.voice_delete),
        onClick = { isAsking = true },
        modifier = Modifier.fillMaxWidth(),
        color = if (onDark) Brand.OnDark else palette.ink,
    )
    if (isAsking) {
        AlertDialog(
            onDismissRequest = { isAsking = false },
            text = { Text(stringResource(R.string.voice_delete_question)) },
            confirmButton = {
                TextButton({
                    isAsking = false
                    onDelete()
                }) { Text(stringResource(R.string.action_delete)) }
            },
            dismissButton = { TextButton({ isAsking = false }) { Text(stringResource(R.string.action_cancel)) } },
        )
    }
}
