package com.loravoice.app.voice

import com.loravoice.protocol.VoiceProfile
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * The user's own voice, stored as the 112-byte packet that other nodes may ask for. The recording it was made from is
 * never stored.
 */
class OwnVoice(private val file: File, private val dispatcher: CoroutineDispatcher = Dispatchers.IO) {
    private val mutableProfile = MutableStateFlow<VoiceProfile?>(null)

    /** Null until [load] has run, and if there is none. */
    val profile: StateFlow<VoiceProfile?> = mutableProfile.asStateFlow()

    suspend fun load(): Unit = withContext(dispatcher) {
        mutableProfile.value = try {
            file.takeIf { it.isFile }?.readBytes()?.let(VoiceProfile::parse)
        } catch (_: IOException) {
            null
        }
    }

    /** Replaces the profile. Throws [IOException] if it cannot be stored. */
    suspend fun save(profile: VoiceProfile): Unit = withContext(dispatcher) {
        val part = file.resolveSibling(file.name + ".part")
        FileOutputStream(part).use {
            it.write(profile.toByteArray())
            it.fd.sync()
        }
        val target = file.toPath()
        Files.move(part.toPath(), target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        mutableProfile.value = profile
    }

    /** Throws [IOException] if the profile cannot be deleted. */
    suspend fun delete(): Unit = withContext(dispatcher) {
        Files.deleteIfExists(file.toPath())
        mutableProfile.value = null
    }
}
