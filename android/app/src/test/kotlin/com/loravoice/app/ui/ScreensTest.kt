package com.loravoice.app.ui

import android.app.Application
import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import android.provider.Settings.Global
import android.view.PixelCopy
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.runtime.Composable
import com.loravoice.app.models.DownloadState
import com.loravoice.app.models.ModelCatalog
import com.loravoice.app.node.ChatMessage
import com.loravoice.app.node.HostState
import com.loravoice.app.node.KnownVoice
import com.loravoice.app.node.SoundProblem
import com.loravoice.app.node.SoundState
import com.loravoice.app.node.TalkState
import com.loravoice.app.settings.SavedRadio
import com.loravoice.app.settings.Settings
import com.loravoice.app.settings.SharingMode
import com.loravoice.app.ui.main.MainState
import com.loravoice.app.ui.main.NodeView
import com.loravoice.app.ui.main.PeopleScreen
import com.loravoice.app.ui.main.TalkActions
import com.loravoice.app.ui.main.TalkScreen
import com.loravoice.app.ui.settings.SettingsActions
import com.loravoice.app.ui.settings.SettingsScreen
import com.loravoice.app.ui.settings.SettingsState
import com.loravoice.app.ui.setup.ModelStatus
import com.loravoice.app.ui.setup.ModelsActions
import com.loravoice.app.ui.setup.ModelsScreen
import com.loravoice.app.ui.setup.ModelsState
import com.loravoice.app.ui.setup.NearbyRadios
import com.loravoice.app.ui.setup.RadioActions
import com.loravoice.app.ui.setup.RadioScreen
import com.loravoice.app.ui.setup.RadioScreenState
import com.loravoice.app.ui.setup.TrialState
import com.loravoice.app.ui.setup.WelcomeScreen
import com.loravoice.app.ui.voice.PROFILE_BYTES
import com.loravoice.app.ui.voice.RecordingState
import com.loravoice.app.ui.voice.SampleState
import com.loravoice.app.ui.voice.SharingChoice
import com.loravoice.app.ui.voice.VoiceActions
import com.loravoice.app.ui.voice.VoiceAvailability
import com.loravoice.app.ui.voice.VoiceScreen
import com.loravoice.app.ui.voice.VoiceState
import com.loravoice.app.voice.VoiceRecorder
import com.loravoice.protocol.NodeId
import com.loravoice.protocol.VoiceModels
import com.loravoice.protocol.VoiceProfile
import com.loravoice.radio.NearbyRadio
import com.loravoice.radio.RadioChannel
import com.loravoice.radio.RadioNode
import com.loravoice.radio.RadioProblem
import com.loravoice.radio.RadioState
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import kotlin.math.cos
import kotlin.math.sin
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Draws every screen by day and by night, with made-up content. A screen that cannot be drawn fails here and not on a
 * phone. The pictures are written to `build/screens` for people to look at: this test does not judge them.
 */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
// The newest level that Robolectric can run on JDK 17, and no need for the parts of the real app.
@Config(sdk = [35], application = Application::class, qualifiers = "w412dp-h892dp-420dpi")
class ScreensTest {
    class Screen : ComponentActivity()

    private val catalog = ModelCatalog.parse(
        voiceModels = File(System.getProperty("loravoice.core"), "models.json").readText(),
        hearingModels = File("src/main/assets/hearing-models.json").readText(),
    )

    private val imogen = NodeId(0x1A2B3C4D)
    private val tobias = NodeId(0x5E6F7082)
    private val me = NodeId(0x0BADCAFE)

    /** A voice that belongs to nobody. */
    private fun voice(seed: Int): VoiceProfile {
        val values = FloatArray(VoiceModels.dimensionOf(VoiceModels.ZONOS3_MINI)!!) {
            sin(it * 0.37f + seed) * cos(it * 0.11f * seed) + 0.3f * sin(it * 1.7f)
        }
        return VoiceProfile.encode(VoiceModels.ZONOS3_MINI, values)!!
    }

    private val radio = SavedRadio("C4:4F:33:6A:1F:5A", "Meshtastic 1f5a")
    private val channels = listOf(RadioChannel(0, "Hikers", isPrimary = true), RadioChannel(1, null, isPrimary = false))
    private val connected = RadioState.Connected(me, channels)
    private val nearby = NearbyRadios(
        listOf(
            NearbyRadio("C4:4F:33:6A:1F:5A", "Meshtastic 1f5a", -58),
            NearbyRadio("D0:21:9B:00:77:C2", "Meshtastic 77c2", -84),
            NearbyRadio("EE:10:42:9C:0A:31", null, null),
        ),
    )

    private val messages = listOf(
        ChatMessage(1, null, "I am at the hut. Where are you?", ChatMessage.DeliveryState.HEARD),
        ChatMessage(
            2,
            imogen,
            "Ten minutes below the ridge. The path is icy.",
            null,
            voice = ChatMessage.SpokenVoice.THEIRS,
        ),
        ChatMessage(
            3,
            tobias,
            "I will wait at the bridge.",
            null,
            isDirect = true,
            voice = ChatMessage.SpokenVoice.NEUTRAL,
        ),
        ChatMessage(4, null, "Take your time.", ChatMessage.DeliveryState.SENDING),
    )

    private fun talking(
        radio: RadioState = connected,
        sound: SoundState = SoundState(),
        talk: TalkState = TalkState(),
        canListen: Boolean = true,
        messages: List<ChatMessage> = this.messages,
    ) = MainState(
        savedRadio = this.radio,
        // The screen shows a node by what it does, whatever the host says.
        node = NodeView(radio, sound, talk, canSpeak = true, canListen = canListen),
        messages = messages,
        names = mapOf(imogen to "Imogen", tobias to "Tobias"),
        voices = mapOf(imogen to KnownVoice(voice(3), since = 1)),
    )

    private fun models(installed: Boolean, download: DownloadState = DownloadState.Idle) = ModelsState(
        language = "en",
        voice = ModelStatus(catalog.voice, installed),
        hearing = catalog.hearing.map { ModelStatus(it, installed && it.language == "en") },
        download = download,
    )

    @Test
    fun `the welcome can be drawn`() {
        draw("welcome") { WelcomeScreen("1.0 GB", PROFILE_BYTES, onStart = {}) }
    }

    @Test
    fun `finding a radio can be drawn in every state`() {
        fun radio(name: String, state: RadioScreenState) = draw("radio-$name") {
            RadioScreen(state, RadioActions(onLeave = {}))
        }
        val first = nearby.radios.first()
        radio("searching", RadioScreenState(isSetup = true))
        radio("none", RadioScreenState(isSetup = true, isSlow = true))
        radio("bluetooth-off", RadioScreenState(isSetup = true, isBluetoothOn = false))
        radio("scan-refused", RadioScreenState(isSetup = true, nearby = NearbyRadios(hasFailed = true)))
        radio("not-allowed", RadioScreenState(isSetup = true, isAllowed = false, wasRefused = true))
        radio("found", RadioScreenState(isSetup = true, nearby = nearby, chosen = first.address))
        radio("connecting", RadioScreenState(isSetup = true, nearby = nearby, trial = TrialState.Connecting(first)))
        radio("works", RadioScreenState(isSetup = true, nearby = nearby, trial = TrialState.Works(first)))
        radio(
            name = "fails",
            state = RadioScreenState(
                isSetup = false,
                nearby = nearby,
                trial = TrialState.Fails(first, RadioProblem.UNREACHABLE),
            ),
        )
        radio("other", RadioScreenState(isSetup = false, nearby = nearby, chosen = nearby.radios[1].address))
    }

    @Test
    fun `getting the models can be drawn in every state`() {
        fun models(name: String, state: ModelsState, isSetup: Boolean = true) = draw("models-$name") {
            ModelsScreen(state, isSetup, radio.name.takeIf { isSetup }, ModelsActions(), onContinue = {})
        }
        val size = catalog.voice.size + catalog.hearing("en").size
        models("missing", models(installed = false))
        models("downloading", models(installed = false, download = DownloadState.Active(size * 42 / 100, size)))
        models("ready", models(installed = true))
        models("later", models(installed = false), isSetup = false)
    }

    @Test
    fun `making a voice can be drawn in every state`() {
        val sharing = SettingsState(
            settings = Settings(sharingMode = SharingMode.CHOSEN, chosenNodes = setOf(imogen)),
            nodes = listOf(imogen to "Imogen", tobias to null),
        )

        fun voice(name: String, state: VoiceState, isSetup: Boolean = true, isRefused: Boolean = false) =
            draw("voice-$name") { VoiceScreen(state, sharing, isSetup, isRefused, VoiceActions()) }

        val heard = List(70) { 0.05f + 0.25f * (0.5f + 0.5f * sin(it * 0.9f)) }
        val recording = RecordingState.Recording(VoiceRecorder.Progress(7, 0.2f), heard)
        voice("intro", VoiceState())
        voice("intro-refused", VoiceState(), isRefused = true)
        voice("no-model", VoiceState(availability = VoiceAvailability.MODEL_MISSING), isSetup = false)
        voice("recording", VoiceState(recording = recording))
        voice("computing", VoiceState(recording = RecordingState.Computing))
        voice("ready", VoiceState(profile = voice(5)))
        voice("mine", VoiceState(profile = voice(5), sample = SampleState.Speaking), isSetup = false)
    }

    @Test
    fun `talking can be drawn in every state`() {
        fun talk(name: String, state: MainState, isRefused: Boolean = false) = draw("talk-$name") {
            TalkScreen(state, TalkActions(), isBluetoothRefused = isRefused, isMicrophoneRefused = isRefused)
        }
        val saying = SoundState(isListening = true, heard = "Take your time, I have tea")
        talk("stopped", MainState(savedRadio = radio))
        talk("not-allowed", MainState(savedRadio = radio), isRefused = true)
        talk("starting", MainState(savedRadio = radio, host = HostState.Starting))
        talk("no-models", MainState(savedRadio = radio, host = failed(HostState.Failed.Reason.MODELS_MISSING)))
        talk("no-radio", MainState(host = failed(HostState.Failed.Reason.NO_RADIO_CHOSEN)))
        talk("empty", talking(messages = emptyList()))
        talk("idle", talking())
        talk("held", talking(sound = saying, talk = TalkState(isHeld = true)))
        talk("hands-free", talking(sound = SoundState(isListening = true), talk = TalkState(isHandsFree = true)))
        talk("speaking", talking(sound = SoundState(speakingFor = imogen, speaking = 2)))
        talk("connecting", talking(radio = RadioState.Connecting, messages = emptyList()))
        talk("lost", talking(radio = RadioState.Reconnecting))
        talk("unreachable", talking(radio = RadioState.Failed(RadioProblem.UNREACHABLE)))
        talk("firmware", talking(radio = RadioState.Failed(RadioProblem.FIRMWARE_TOO_OLD)))
        talk("no-microphone", talking(canListen = false), isRefused = true)
        talk("problems", talking(sound = SoundState(isBlocked = true, problem = SoundProblem.SPEAKING_FAILED)))
    }

    /** A conversation in which the user talks to one node alone. */
    private val alone = listOf(
        ChatMessage(
            1,
            imogen,
            "Ten minutes below the ridge. The path is icy.",
            null,
            voice = ChatMessage.SpokenVoice.THEIRS,
        ),
        ChatMessage(
            2,
            tobias,
            "Can you bring my gloves? They are in the hut.",
            null,
            isDirect = true,
            voice = ChatMessage.SpokenVoice.NEUTRAL,
        ),
        ChatMessage(3, null, "I have them. See you at the bridge.", ChatMessage.DeliveryState.RECEIVED, to = tobias),
        ChatMessage(4, null, "Is the bridge free of ice?", ChatMessage.DeliveryState.HEARD, to = tobias),
    )

    /** The other nodes as the radio knows them. The times are seconds since 1970. */
    private val now = 1_800_000_000_000L
    private val people = listOf(
        RadioNode(imogen, "Imogen", lastHeard = now / 1_000 - 40, hops = 0, hasKey = true),
        RadioNode(tobias, "Tobias", lastHeard = now / 1_000 - 420, hops = 2, hasKey = true),
        RadioNode(NodeId(0x7C0FFEE1), "Hut relay", lastHeard = now / 1_000 - 9_000, hops = 1, takesMessages = false),
        RadioNode(NodeId(0x3D9A11B0), null, lastHeard = now / 1_000 - 86_400, hops = 3),
        RadioNode(NodeId(0x52E4A6C8), "Valley station"),
    ).associateBy { it.id }

    @Test
    fun `talking to one node and choosing it can be drawn`() {
        fun talk(name: String, state: MainState) = draw("talk-$name") { TalkScreen(state, TalkActions()) }

        fun people(name: String, state: MainState) = draw("people-$name") {
            PeopleScreen(state, now, onChoose = {}, onBack = {})
        }
        val everyone = talking().copy(people = people, names = people.names())
        val one = talking(messages = alone).copy(people = people, names = people.names(), target = tobias)
        val saying = SoundState(isListening = true, heard = "Is the bridge free of")
        val licensed = connected.copy(isLicensed = true)
        talk("alone", one)
        talk("alone-held", one.copy(node = one.node?.copy(sound = saying, talk = TalkState(isHeld = true))))
        talk("alone-no-key", one.copy(people = emptyMap()))
        talk("alone-open", one.copy(node = one.node?.copy(radio = licensed)))
        people("everyone", everyone)
        people("one", one)
        people("open", one.copy(node = one.node?.copy(radio = licensed)))
        people("nobody", talking().copy(names = emptyMap(), voices = emptyMap()))
        people("stopped", MainState(savedRadio = radio, people = people, names = people.names()))
    }

    @Test
    fun `the settings can be drawn`() {
        val state = SettingsState(
            settings = Settings(radio = radio, sharingMode = SharingMode.CHOSEN, chosenNodes = setOf(imogen)),
            channels = channels,
            nodes = listOf(imogen to "Imogen", tobias to null),
            isRunning = true,
        )

        fun settings(name: String, voice: VoiceState, models: ModelsState) = draw("settings-$name") {
            SettingsScreen(state, voice, models, SettingsActions(), ModelsActions()) {
                SharingChoice(state, {}, { _, _ -> })
            }
        }
        settings("voice", VoiceState(profile = voice(5)), models(installed = true))
        settings("empty", VoiceState(), models(installed = false))
    }

    @Test
    @Config(qualifiers = "w800dp-h360dp-land-420dpi")
    fun `the screens can be drawn on a phone on its side`() {
        val first = nearby.radios.first()
        val found = RadioScreenState(isSetup = true, nearby = nearby, chosen = first.address)
        draw("side-welcome") { WelcomeScreen("1.0 GB", PROFILE_BYTES, onStart = {}) }
        draw("side-radio") { RadioScreen(found, RadioActions(onLeave = {})) }
        draw("side-voice") { VoiceScreen(VoiceState(), SettingsState(), true, false, VoiceActions()) }
        draw("side-talk") { TalkScreen(talking(), TalkActions()) }
        draw("side-talk-alone") { TalkScreen(talking(messages = alone).copy(target = tobias), TalkActions()) }
        val known = talking().copy(people = people, names = people.names())
        draw("side-people") { PeopleScreen(known, now, onChoose = {}, onBack = {}) }
    }

    private fun failed(reason: HostState.Failed.Reason) = HostState.Failed(reason)

    /** Draws [content] by day and by night and writes both pictures. */
    private fun draw(name: String, content: @Composable () -> Unit) {
        for (isDark in listOf(false, true)) {
            val activity = Robolectric.buildActivity(Screen::class.java).setup().get()
            // Pictures of something that moves would differ from run to run.
            Global.putFloat(activity.contentResolver, Global.ANIMATOR_DURATION_SCALE, 0f)
            activity.setContent { LoRaVoiceTheme(isDark) { content() } }
            shadowOf(Looper.getMainLooper()).idle()
            val view = activity.window.decorView
            val picture = Bitmap.createBitmap(view.width, view.height, Bitmap.Config.ARGB_8888)
            var result = PixelCopy.ERROR_UNKNOWN
            PixelCopy.request(activity.window, picture, { result = it }, Handler(Looper.getMainLooper()))
            shadowOf(Looper.getMainLooper()).idle()
            assertEquals(PixelCopy.SUCCESS, result, name)

            val file = File("build/screens/$name-${if (isDark) "night" else "day"}.png")
            file.parentFile?.mkdirs()
            file.outputStream().use { picture.compress(Bitmap.CompressFormat.PNG, 100, it) }
            // A screen that shows nothing is of one colour.
            val colours = (0 until picture.height step 16).flatMap { y ->
                (0 until picture.width step 16).map { x -> picture.getPixel(x, y) }
            }.toSet()
            assertTrue(colours.size > 4, "$name shows almost nothing")
            activity.finish()
        }
    }
}
