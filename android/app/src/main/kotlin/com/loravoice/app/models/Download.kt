package com.loravoice.app.models

import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URI

/** Opens a file on the internet at a byte offset. Throws [IOException] if it cannot. */
fun interface Download {
    /** [isContinued] says whether the server honoured the offset. If not, [content] starts at the beginning. */
    class Body(val content: InputStream, val isContinued: Boolean)

    fun open(url: String, offset: Long): Body
}

/** The only use this app makes of the internet. */
object HttpsDownload : Download {
    private const val TIMEOUT_MILLIS = 30_000

    override fun open(url: String, offset: Long): Download.Body {
        val address = URI(url).toURL()
        require(address.protocol == "https") { "models are downloaded over HTTPS only" }
        // Redirects are followed, but the platform never follows one from HTTPS to HTTP.
        val connection = address.openConnection() as HttpURLConnection
        connection.connectTimeout = TIMEOUT_MILLIS
        connection.readTimeout = TIMEOUT_MILLIS
        // Offsets and sizes make no sense in a compressed transfer.
        connection.setRequestProperty("Accept-Encoding", "identity")
        if (offset > 0) connection.setRequestProperty("Range", "bytes=$offset-")
        try {
            return when (val status = connection.responseCode) {
                HttpURLConnection.HTTP_OK -> Download.Body(connection.inputStream, isContinued = false)
                HttpURLConnection.HTTP_PARTIAL -> Download.Body(connection.inputStream, isContinued = true)
                else -> throw IOException("the server answered with status $status")
            }
        } catch (e: IOException) {
            connection.disconnect()
            throw e
        }
    }
}
