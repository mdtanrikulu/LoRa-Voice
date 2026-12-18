package com.loravoice.app.models

import com.loravoice.app.models.ModelInstallException.Reason
import com.loravoice.stt.MoonshineSize
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.IOException
import java.io.InputStream
import java.security.MessageDigest
import kotlin.random.Random
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class ModelStoreTest {
    @get:Rule
    val folder = TemporaryFolder()

    private val contents = mapOf(
        "https://example.org/a" to Random(1).nextBytes(700_000),
        "https://example.org/b" to Random(2).nextBytes(300_000),
    )
    private val model = model("first", "https://example.org/a", "https://example.org/b")
    private var freeSpace = Long.MAX_VALUE / 2
    private val requests = mutableListOf<Pair<String, Long>>()

    /** Breaks the connection after this many bytes of a response. */
    private var breakAfter = Int.MAX_VALUE
    private var supportsRanges = true
    private var served = contents

    private val store by lazy {
        ModelStore(folder.root.resolve("models"), internet = { url, offset ->
            requests += url to offset
            val content = served[url] ?: throw IOException("not found")
            val start = if (supportsRanges) offset.toInt() else 0
            Download.Body(Breaking(content.copyOfRange(start, content.size), breakAfter), supportsRanges && offset > 0)
        }, freeSpace = { freeSpace })
    }

    private class Breaking(content: ByteArray, private val after: Int) : InputStream() {
        private val input = ByteArrayInputStream(content)
        private var count = 0

        override fun read(): Int = error("not used")

        override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
            if (count >= after) throw IOException("connection reset")
            return input.read(buffer, offset, minOf(length, after - count)).also { count += it }
        }
    }

    private fun model(name: String, vararg urls: String) = HearingModel(
        language = "en",
        name = name,
        sizeClass = MoonshineSize.TINY,
        files = urls.map { url ->
            val content = contents.getValue(url)
            val hash = MessageDigest.getInstance("SHA-256").digest(content).toHexString()
            ModelFile(url.substringAfterLast('/') + ".bin", url, content.size.toLong(), hash)
        },
    )

    private fun assertInstalled() {
        assertTrue(store.isInstalled(model))
        for (file in model.files) assertContentEquals(contents[file.url], store.fileOf(model, file).readBytes())
        assertEquals(setOf("a.bin", "b.bin"), store.directoryOf(model).list()?.toSet())
    }

    private suspend fun failure(action: suspend () -> Unit): Reason =
        assertFailsWith<ModelInstallException> { action() }.reason

    @Test
    fun `downloads all files and reports progress`() = runBlocking {
        val progress = mutableListOf<Long>()
        assertFalse(store.isInstalled(model))
        store.download(model, progress::add)
        assertInstalled()
        assertEquals(progress.sorted(), progress)
        assertEquals(0, progress.first())
        assertEquals(1_000_000, progress.last())
        assertEquals(2, store.revision.value)

        requests.clear()
        store.download(model)
        assertEquals(emptyList(), requests)
    }

    @Test
    fun `continues an interrupted download`() = runBlocking {
        breakAfter = 400_000
        assertEquals(Reason.NETWORK, failure { store.download(model) })
        assertFalse(store.isInstalled(model))
        breakAfter = Int.MAX_VALUE
        requests.clear()
        val progress = mutableListOf<Long>()
        store.download(model, progress::add)
        assertInstalled()
        assertEquals("https://example.org/a" to 400_000L, requests.first())
        assertTrue(progress[1] > 400_000)
    }

    @Test
    fun `starts again if the server cannot continue`() = runBlocking {
        breakAfter = 400_000
        failure { store.download(model) }
        breakAfter = Int.MAX_VALUE
        supportsRanges = false
        store.download(model)
        assertInstalled()
    }

    @Test
    fun `an interrupted connection that looks like the end is noticed`() = runBlocking {
        served = contents.mapValues { it.value.copyOf(1_000) }
        assertEquals(Reason.NETWORK, failure { store.download(model) })
        served = contents
        store.download(model)
        assertInstalled()
    }

    @Test
    fun `wrong content is deleted`() = runBlocking {
        served = contents.mapValues { (_, content) -> content.copyOf().also { it[500]++ } }
        assertEquals(Reason.WRONG_CONTENT, failure { store.download(model) })
        assertEquals(0, store.directoryOf(model).list()?.size)
        served = contents
        store.download(model)
        assertInstalled()
    }

    @Test
    fun `needs room for the file and some more`() = runBlocking {
        freeSpace = 50_000_000
        assertEquals(Reason.NO_SPACE, failure { store.download(model) })
        assertEquals(emptyList(), requests)
        assertEquals(Reason.NO_SPACE, failure { store.import(ByteArrayInputStream(ByteArray(1)), listOf(model)) })
    }

    @Test
    fun `cancelling keeps what has arrived`() = runBlocking {
        val job = launch { store.download(model) { if (it > 0) coroutineContext[kotlinx.coroutines.Job]?.cancel() } }
        job.join()
        job.cancelAndJoin()
        assertFalse(store.isInstalled(model))
        requests.clear()
        store.download(model)
        assertInstalled()
        assertTrue(requests.first().second > 0)
    }

    @Test
    fun `imports files by content into every model that has them`() = runBlocking {
        val second = model("second", "https://example.org/a")
        val models = listOf(model, second)
        assertTrue(store.import(contents.getValue("https://example.org/a").inputStream(), models))
        assertTrue(store.isInstalled(second))
        assertFalse(store.isInstalled(model))
        assertTrue(store.import(contents.getValue("https://example.org/b").inputStream(), models))
        assertInstalled()
        assertFalse(store.import(Random(3).nextBytes(700_000).inputStream(), models))
        assertFalse(store.import(Random(3).nextBytes(900_000).inputStream(), models))
        assertFalse(store.import(ByteArray(0).inputStream(), models))
        assertFalse(folder.root.resolve("models/import.part").exists())
    }

    @Test
    fun `what an interrupted import left behind is deleted`() = runBlocking {
        val left = folder.root.resolve("models").apply { mkdirs() }.resolve("import.part")
        left.writeBytes(ByteArray(10))
        store.download(model)
        assertFalse(left.exists())
    }

    @Test
    fun `an unreadable import is a storage problem`() = runBlocking {
        val reason = failure { store.import(Breaking(ByteArray(1_000), 10), listOf(model)) }
        assertEquals(Reason.STORAGE, reason)
    }

    @Test
    fun `deletes a model`() = runBlocking {
        store.download(model)
        store.delete(model)
        assertFalse(store.isInstalled(model))
        assertFalse(store.directoryOf(model).exists())
    }

    @Test
    fun `the installer counts all models together and keeps the reason of a failure`() = runBlocking {
        val installer = ModelInstaller(store)
        installer.install(listOf(model, model("second", "https://example.org/b")))
        assertEquals(DownloadState.Idle, installer.state.value)
        assertTrue(store.isInstalled(model))
        served = emptyMap()
        installer.install(listOf(model("third", "https://example.org/b")))
        assertEquals(DownloadState.Failed(Reason.NETWORK), installer.state.value)
        assertEquals(50, DownloadState.Active(1, 2).percent)
    }
}
