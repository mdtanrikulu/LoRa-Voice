package com.loravoice.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.IBinder
import android.util.Log
import com.loravoice.protocol.LatentMetadata
import com.loravoice.stt.SpeechToText
import com.loravoice.transport.LoRaTransport
import com.loravoice.tts.TextToSpeech
import kotlinx.coroutines.*

/**
 * Foreground service running the voice pipeline.
 *
 * Lifecycle:
 * 1. Load TTS models
 * 2. Encode reference audio → VQ tokens
 * 3. Connect to Meshtastic radio via BLE
 * 4. Broadcast voice latents once
 * 5. Start STT capture → transcribed text sent over LoRa
 * 6. Incoming text + cached latents → TTS → AudioTrack playback
 *
 * Runs as a foreground service so Android doesn't kill the process
 * while the mic is active and BLE is connected.
 */
class VoiceService : Service() {

    companion object {
        private const val TAG = "VoiceService"
        private const val CHANNEL_ID = "lora_voice_channel"
        private const val NOTIFICATION_ID = 1

        const val EXTRA_MODEL_DIR = "model_dir"
        const val EXTRA_CHECKPOINT_DIR = "checkpoint_dir"
        const val EXTRA_REFERENCE_AUDIO = "reference_audio"
        const val EXTRA_SEND_LATENTS = "send_latents"
    }

    private var stt: SpeechToText? = null
    private var tts: TextToSpeech? = null
    private var transport: LoRaTransport? = null
    private var audioTrack: AudioTrack? = null
    private var scope: CoroutineScope? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        startForeground(NOTIFICATION_ID, buildNotification("Starting..."))
        scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val modelDir = intent?.getStringExtra(EXTRA_MODEL_DIR)
            ?: "${filesDir.absolutePath}/moonshine"
        val checkpointDir = intent?.getStringExtra(EXTRA_CHECKPOINT_DIR)
            ?: "${filesDir.absolutePath}/fish-speech"
        val refAudio = intent?.getStringExtra(EXTRA_REFERENCE_AUDIO)
            ?: "${filesDir.absolutePath}/voice.wav"
        val sendLatents = intent?.getBooleanExtra(EXTRA_SEND_LATENTS, true) ?: true

        scope?.launch {
            startPipeline(modelDir, checkpointDir, refAudio, sendLatents)
        }

        return START_STICKY
    }

    override fun onDestroy() {
        stopPipeline()
        scope?.cancel()
        scope = null
        super.onDestroy()
    }

    private suspend fun startPipeline(
        modelDir: String,
        checkpointDir: String,
        refAudio: String,
        sendLatents: Boolean,
    ) {
        updateNotification("Loading models...")

        // 1. Load TTS
        tts = TextToSpeech(
            checkpointDir = checkpointDir,
            referenceAudioPath = refAudio,
        ).apply { loadModels() }
        Log.i(TAG, "TTS loaded")

        // 2. Encode reference and get metadata
        var refTokens: ByteArray? = null
        var refCodebooks = 0
        var refFrames = 0
        if (sendLatents) {
            val (tokens, cb, fr) = tts!!.encodeReferenceWithMetadata()
            refTokens = tokens
            refCodebooks = cb
            refFrames = fr
            Log.i(TAG, "Reference encoded: ${cb}x$fr")
        }

        // 3. Connect transport
        transport = LoRaTransport(
            context = this@VoiceService,
            onTextReceived = { text, fromId -> onTextReceived(text, fromId) },
            onLatentsReceived = { tokens, meta, fromId ->
                Log.i(TAG, "Cached latents from $fromId: ${meta.numCodebooks}x${meta.numFrames}")
            },
        ).apply { connect() }
        Log.i(TAG, "Transport connected")

        // 4. Broadcast voice latents
        if (sendLatents && refTokens != null) {
            transport?.sendLatents(
                tokens = refTokens,
                numCodebooks = refCodebooks,
                numFrames = refFrames,
            )
            Log.i(TAG, "Voice latents broadcast started")
        }

        // 5. Init audio playback
        initAudioTrack()

        // 6. Start STT
        updateNotification("Listening...")
        stt = SpeechToText(
            modelDir = modelDir,
            onSentence = { text -> onSentenceDetected(text) },
        ).apply { start() }
        Log.i(TAG, "STT started — pipeline active")
    }

    private fun stopPipeline() {
        stt?.stop()
        stt = null
        transport?.disconnect()
        transport = null
        tts?.release()
        tts = null
        audioTrack?.stop()
        audioTrack?.release()
        audioTrack = null
        Log.i(TAG, "Pipeline stopped")
    }

    private fun onSentenceDetected(text: String) {
        Log.i(TAG, "STT: $text")
        transport?.sendText(text)
    }

    private fun onTextReceived(text: String, fromId: Long) {
        Log.i(TAG, "Received from $fromId: $text")

        scope?.launch {
            val synthesizer = tts ?: return@launch

            val (audio, sampleRate) = try {
                // check if we have cached latents for this sender
                val cached = transport?.getCachedLatents(fromId)
                if (cached != null) {
                    val (tokens, meta) = cached
                    synthesizer.synthesizeWithLatents(
                        text = text,
                        vqTokens = tokens,
                        codebooks = meta.numCodebooks,
                        frames = meta.numFrames,
                    )
                } else {
                    // fall back to local reference voice
                    synthesizer.synthesize(text)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Synthesis failed", e)
                return@launch
            }

            playAudio(audio, sampleRate)
        }
    }

    private fun initAudioTrack() {
        val sampleRate = TextToSpeech.SAMPLE_RATE
        val bufSize = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_FLOAT,
        )

        audioTrack = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setSampleRate(sampleRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(bufSize)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()

        audioTrack?.play()
    }

    private fun playAudio(samples: FloatArray, sampleRate: Int) {
        val track = audioTrack ?: return
        // AudioTrack.write is blocking for MODE_STREAM — writes until all data is consumed
        track.write(samples, 0, samples.size, AudioTrack.WRITE_BLOCKING)
    }

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            "LoRa Voice",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Voice pipeline active"
            setShowBadge(false)
        }
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(channel)
    }

    private fun buildNotification(status: String): Notification {
        val intent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP
        }
        val pendingIntent = PendingIntent.getActivity(
            this, 0, intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        return Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("LoRa Voice")
            .setContentText(status)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentIntent(pendingIntent)
            .setOngoing(true)
            .build()
    }

    private fun updateNotification(status: String) {
        val manager = getSystemService(NotificationManager::class.java)
        manager.notify(NOTIFICATION_ID, buildNotification(status))
    }
}
