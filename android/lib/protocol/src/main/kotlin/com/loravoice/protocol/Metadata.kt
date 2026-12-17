package com.loravoice.protocol

import java.nio.ByteBuffer
import java.nio.ByteOrder

data class LatentMetadata(
    val numCodebooks: Int,
    val numFrames: Int,
    val vocabSize: Int,
    val frameRateHz: Int,
)

fun encodeStartMetadata(meta: LatentMetadata): ByteArray {
    val buf = ByteBuffer.allocate(START_METADATA_SIZE).order(ByteOrder.LITTLE_ENDIAN)
    buf.putShort(meta.numCodebooks.toShort())
    buf.putShort(meta.numFrames.toShort())
    buf.putShort(meta.vocabSize.toShort())
    buf.putShort(meta.frameRateHz.toShort())
    return buf.array()
}

fun decodeStartMetadata(data: ByteArray): LatentMetadata {
    val buf = ByteBuffer.wrap(data, 0, START_METADATA_SIZE).order(ByteOrder.LITTLE_ENDIAN)
    return LatentMetadata(
        numCodebooks = buf.getShort().toInt() and 0xFFFF,
        numFrames = buf.getShort().toInt() and 0xFFFF,
        vocabSize = buf.getShort().toInt() and 0xFFFF,
        frameRateHz = buf.getShort().toInt() and 0xFFFF,
    )
}
