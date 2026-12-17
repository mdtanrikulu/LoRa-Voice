package com.loravoice.protocol

class LatentReceiver(
    private val onComplete: (tokens: ByteArray, metadata: LatentMetadata) -> Unit,
    private val timeoutMs: Long = 60_000L,
) {
    private class Reassembly(
        val transferId: Long,
        var totalChunks: Int = 0,
        val chunks: MutableMap<Int, ByteArray> = mutableMapOf(),
        val createdAt: Long = System.currentTimeMillis(),
    )

    private val transfers = mutableMapOf<Long, Reassembly>()
    private val completed = mutableSetOf<Long>()

    fun handlePacket(data: ByteArray): ByteArray? {
        cleanupStale()

        val pkt = try {
            LatentPacket.fromBytes(data)
        } catch (_: Exception) {
            return null
        }

        if (pkt.msgType == MessageType.LATENT_ACK || pkt.msgType == MessageType.LATENT_NACK)
            return null

        if (pkt.transferId in completed)
            return makeAck(pkt.transferId, pkt.seqNum)

        val reassembly = transfers.getOrPut(pkt.transferId) {
            Reassembly(pkt.transferId, pkt.totalChunks)
        }
        reassembly.totalChunks = pkt.totalChunks

        // duplicate
        if (pkt.seqNum in reassembly.chunks)
            return makeAck(pkt.transferId, pkt.seqNum)

        reassembly.chunks[pkt.seqNum] = pkt.payload

        if (pkt.msgType == MessageType.LATENT_END) {
            val missing = (0 until reassembly.totalChunks).filter { it !in reassembly.chunks }
            if (missing.isNotEmpty())
                return makeNack(pkt.transferId, missing.first())

            reassemble(reassembly)
            return makeAck(pkt.transferId, pkt.seqNum)
        }

        return makeAck(pkt.transferId, pkt.seqNum)
    }

    private fun reassemble(reassembly: Reassembly) {
        val ordered = ByteArray(reassembly.chunks.values.sumOf { it.size })
        var pos = 0
        for (i in 0 until reassembly.totalChunks) {
            val chunk = reassembly.chunks[i]!!
            chunk.copyInto(ordered, pos)
            pos += chunk.size
        }

        val metadata = decodeStartMetadata(ordered)
        val tokenData = ordered.copyOfRange(START_METADATA_SIZE, ordered.size)
        val expectedSize = metadata.numCodebooks * metadata.numFrames
        val tokens = if (tokenData.size > expectedSize) {
            tokenData.copyOfRange(0, expectedSize)
        } else {
            tokenData
        }

        transfers.remove(reassembly.transferId)
        completed.add(reassembly.transferId)
        onComplete(tokens, metadata)
    }

    private fun makeAck(transferId: Long, seqNum: Int): ByteArray =
        LatentPacket(
            msgType = MessageType.LATENT_ACK,
            transferId = transferId,
            seqNum = seqNum,
            totalChunks = 0,
        ).toBytes()

    private fun makeNack(transferId: Long, seqNum: Int): ByteArray =
        LatentPacket(
            msgType = MessageType.LATENT_NACK,
            transferId = transferId,
            seqNum = seqNum,
            totalChunks = 0,
        ).toBytes()

    private fun cleanupStale() {
        val now = System.currentTimeMillis()
        val stale = transfers.filter { now - it.value.createdAt > timeoutMs }.keys.toList()
        stale.forEach { transfers.remove(it) }
    }
}
