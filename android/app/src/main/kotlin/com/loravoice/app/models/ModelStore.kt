package com.loravoice.app.models

import com.loravoice.app.models.ModelInstallException.Reason
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

/** A model could not be installed. */
class ModelInstallException(val reason: Reason, cause: Throwable? = null) : Exception(reason.name, cause) {
    enum class Reason {
        NO_SPACE,

        /** The network or the server failed. What has arrived is kept, and the next attempt continues there. */
        NETWORK,

        /** The content is not what the catalogue describes. It has been deleted. */
        WRONG_CONTENT,

        /** A file could not be read or written. */
        STORAGE,
    }
}

/**
 * Where models live on the phone. A file gets its final name only after its size and checksum were found to be right,
 * so a file with that name is good.
 *
 * @param freeSpace bytes that can still be written to a directory.
 */
class ModelStore(
    private val root: File,
    private val internet: Download = HttpsDownload,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val freeSpace: (File) -> Long = File::getUsableSpace,
) {
    private val importPart = root.resolve("import.part")
    private val mutex = Mutex()
    private val mutableRevision = MutableStateFlow(0)

    /** Changes whenever a file was added or a model deleted. */
    val revision: StateFlow<Int> = mutableRevision.asStateFlow()

    fun directoryOf(model: Model): File = root.resolve(model.name)

    fun fileOf(model: Model, file: ModelFile): File = directoryOf(model).resolve(file.name)

    fun isInstalled(model: Model): Boolean = model.files.all { fileOf(model, it).length() == it.size }

    /**
     * Downloads what is missing of [model], continuing where an earlier attempt stopped. [onProgress] gets the number
     * of bytes that are there.
     *
     * @throws ModelInstallException if that does not work.
     */
    suspend fun download(model: Model, onProgress: (Long) -> Unit = {}): Unit = exclusively {
        // Android may have ended the app during an import, which cannot be continued.
        importPart.delete()
        val missing = model.files.filter { fileOf(model, it).length() != it.size }
        var present = model.size - missing.sumOf { it.size }
        onProgress(present)
        for (file in missing) {
            val part = partOf(model, file)
            if (part.length() < file.size) {
                requireSpace(file.size - part.length())
                val before = present
                fetch(file, part) { onProgress(before + it) }
            }
            if (part.length() < file.size) throw ModelInstallException(Reason.NETWORK)
            if (sha256(part) != file.sha256) {
                part.delete()
                throw ModelInstallException(Reason.WRONG_CONTENT)
            }
            accept(part, model, file)
            present += file.size
            onProgress(present)
        }
    }

    /**
     * Copies [content] and keeps it if it is a file of one of [models]. The checksum tells which one, since browsers
     * and messengers change names. Returns whether it was one.
     *
     * @throws ModelInstallException if it cannot be read or stored.
     */
    suspend fun import(content: InputStream, models: List<Model>): Boolean = exclusively {
        root.mkdirs()
        val part = importPart
        try {
            val longest = models.maxOf { model -> model.files.maxOf { it.size } }
            requireSpace(0)
            FileOutputStream(part).use { output -> content.copy(output, longest + 1, Reason.STORAGE) {} }
            val checksum = sha256(part)
            val matches = models.flatMap { model -> model.files.map { model to it } }
                .filter { (_, file) -> file.sha256 == checksum }
            matches.forEachIndexed { index, (model, file) ->
                // Models may have a file in common. The last one gets the file itself, the others a copy.
                val own = partOf(model, file)
                if (index < matches.lastIndex) part.copyTo(own, overwrite = true) else move(part, own)
                accept(own, model, file)
            }
            matches.isNotEmpty()
        } finally {
            part.delete()
        }
    }

    /** Deletes [model] and everything half downloaded of it. */
    suspend fun delete(model: Model): Unit = exclusively {
        directoryOf(model).deleteRecursively()
        importPart.delete()
        mutableRevision.update { it + 1 }
    }

    private suspend fun fetch(file: ModelFile, part: File, onProgress: (Long) -> Unit) {
        val body = try {
            internet.open(file.url, part.length())
        } catch (e: IOException) {
            throw ModelInstallException(Reason.NETWORK, e)
        }
        body.content.use { content ->
            val start = if (body.isContinued) part.length() else 0
            FileOutputStream(part, body.isContinued).use { output ->
                content.copy(output, file.size - start, Reason.NETWORK) { onProgress(start + it) }
            }
        }
    }

    private suspend fun InputStream.copy(
        output: FileOutputStream,
        limit: Long,
        readFailure: Reason,
        onProgress: (Long) -> Unit,
    ) {
        val buffer = ByteArray(BUFFER_SIZE)
        var copied = 0L
        while (copied < limit) {
            currentCoroutineContext().ensureActive()
            val count = try {
                read(buffer, 0, minOf(buffer.size.toLong(), limit - copied).toInt())
            } catch (e: IOException) {
                throw ModelInstallException(readFailure, e)
            }
            if (count < 0) break
            output.write(buffer, 0, count)
            copied += count
            onProgress(copied)
        }
        output.fd.sync()
    }

    private suspend fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(BUFFER_SIZE)
            while (true) {
                currentCoroutineContext().ensureActive()
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().toHexString()
    }

    private fun accept(part: File, model: Model, file: ModelFile) {
        move(part, fileOf(model, file))
        mutableRevision.update { it + 1 }
    }

    private fun move(from: File, to: File) {
        Files.move(from.toPath(), to.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    }

    private fun partOf(model: Model, file: ModelFile): File {
        val directory = directoryOf(model)
        if (!directory.isDirectory && !directory.mkdirs()) throw IOException("cannot create $directory")
        return directory.resolve(file.name + ".part")
    }

    private fun requireSpace(bytes: Long) {
        root.mkdirs()
        if (freeSpace(root) < bytes + SPACE_TO_LEAVE) throw ModelInstallException(Reason.NO_SPACE)
    }

    private suspend fun <T> exclusively(action: suspend () -> T): T = mutex.withLock {
        withContext(dispatcher) {
            try {
                action()
            } catch (e: IOException) {
                throw ModelInstallException(Reason.STORAGE, e)
            }
        }
    }

    private companion object {
        const val BUFFER_SIZE = 256 * 1024

        /** Android misbehaves on a completely full phone. */
        const val SPACE_TO_LEAVE = 100L * 1024 * 1024
    }
}
