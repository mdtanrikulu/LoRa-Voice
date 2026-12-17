package com.loravoice.protocol

import kotlin.random.Random

class LatentSender(
    private val tokens: ByteArray,
    private val numCodebooks: Int,
    private val numFrames: Int,
    private val vocabSize: Int = 160,
    private val frameRateHz: Int = 21,
) {
    val transferId: Long = Random.nextLong(0, 0xFFFFFFFFL)
    var packets: List<LatentPacket> = emptyList()
        private set

    private val retryCounts = mutableMapOf<Int, Int>()

    fun preparePackets(): List<LatentPacket> {
        val metadata = encodeStartMetadata(
            LatentMetadata(numCodebooks, numFrames, vocabSize, frameRateHz)
        )
        val allData = metadata + tokens

        val chunks = mutableListOf<ByteArray>()
        var offset = 0
        while (offset < allData.size) {
            val end = minOf(offset + MAX_PAYLOAD_SIZE, allData.size)
            chunks.add(allData.copyOfRange(offset, end))
            offset = end
        }

        val total = chunks.size
        packets = chunks.mapIndexed { i, chunk ->
            val msgType = when {
                i == total - 1 -> MessageType.LATENT_END
                i == 0 -> MessageType.LATENT_START
                else -> MessageType.LATENT_CHUNK
            }
            LatentPacket(
                msgType = msgType,
                transferId = transferId,
                seqNum = i,
                totalChunks = total,
                payload = chunk,
            )
        }
        return packets
    }

    fun handleNack(seqNum: Int): LatentPacket? {
        val count = retryCounts.getOrDefault(seqNum, 0)
        if (count >= MAX_RETRIES) return null
        retryCounts[seqNum] = count + 1
        return packets.firstOrNull { it.seqNum == seqNum }
    }
}
