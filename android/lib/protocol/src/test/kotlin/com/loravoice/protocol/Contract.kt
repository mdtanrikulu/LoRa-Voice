package com.loravoice.protocol

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Access to the files in `core/`, which define the protocol for every implementation. */
internal object Contract {
    private val directory = File(System.getProperty("loravoice.core") ?: "../../../core")

    fun load(name: String): JsonObject = Json.parseToJsonElement(directory.resolve(name).readText()).jsonObject
}

internal fun JsonElement.objects(key: String): List<JsonObject> = array(key).map { it.jsonObject }

internal fun JsonElement.array(key: String): JsonArray = jsonObject.getValue(key).jsonArray

internal fun JsonElement.string(key: String): String = jsonObject.getValue(key).jsonPrimitive.content

internal fun JsonElement.long(key: String): Long = jsonObject.getValue(key).jsonPrimitive.long

internal fun JsonElement.hex(key: String): ByteArray = string(key).hexToByteArray()

internal fun JsonElement.floats(key: String): FloatArray {
    val buffer = ByteBuffer.wrap(hex(key)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
    return FloatArray(buffer.remaining()).also { buffer.get(it) }
}
