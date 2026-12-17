package com.loravoice.transport

import android.content.Context
import android.util.Log
import com.loravoice.protocol.*
import kotlinx.coroutines.*

class LoRaTransport(
    private val context: Context,
    private val onTextReceived: ((text: String, fromId: Long) -> Unit)? = null,
    private val onLatentsReceived: ((tokens: ByteArray, metadata: LatentMetadata, fromId: Long) -> Unit)? = null,
) {
    companion object {
        private const val TAG = "LoRaTransport"
        private const val MAX_CACHE = 10
    }

    private var ble: MeshtasticBle? = null
    private val latentCache = LinkedHashMap<Long, Pair<ByteArray, LatentMetadata>>(MAX_CACHE, 0.75f, true)
    private var currentSenderId: Long = 0

    private val receiver = LatentReceiver(
        onComplete = { tokens, metadata -> onLatentComplete(tokens, metadata) }
    )

    fun connect() {
        ble = MeshtasticBle(context, ::onPacketReceived)
        ble?.scan { device ->
            Log.i(TAG, "Found Meshtastic device: ${device.address}")
            ble?.connect(device)
        }
    }

    fun disconnect() {
        ble?.disconnect()
        ble = null
    }

    fun sendText(text: String) {
        ble?.sendText(text)
    }

    fun sendLatents(
        tokens: ByteArray,
        numCodebooks: Int,
        numFrames: Int,
        interPacketDelayMs: Long = 500,
    ) {
        val sender = LatentSender(tokens, numCodebooks, numFrames)
        val packets = sender.preparePackets()

        CoroutineScope(Dispatchers.IO).launch {
            for (pkt in packets) {
                ble?.sendData(pkt.toBytes())
                delay(interPacketDelayMs)
            }
            Log.i(TAG, "Sent ${packets.size} latent packets")
        }
    }

    fun getCachedLatents(nodeId: Long): Pair<ByteArray, LatentMetadata>? =
        latentCache[nodeId]

    private fun onPacketReceived(fromId: Long, portNum: Int, payload: ByteArray) {
        when (portNum) {
            MeshtasticBle.PORTNUM_TEXT_MESSAGE -> {
                val text = payload.toString(Charsets.UTF_8)
                if (text.isNotEmpty()) {
                    Log.i(TAG, "Text from $fromId: $text")
                    onTextReceived?.invoke(text, fromId)
                }
            }
            MeshtasticBle.PORTNUM_PRIVATE_APP -> {
                currentSenderId = fromId
                val response = receiver.handlePacket(payload)
                currentSenderId = 0
                if (response != null) {
                    ble?.sendData(response)
                }
            }
        }
    }

    private fun onLatentComplete(tokens: ByteArray, metadata: LatentMetadata) {
        val senderId = currentSenderId
        // LRU eviction
        if (latentCache.size >= MAX_CACHE) {
            val oldest = latentCache.keys.first()
            latentCache.remove(oldest)
        }
        latentCache[senderId] = Pair(tokens, metadata)
        Log.i(TAG, "Cached latents from $senderId: ${metadata.numCodebooks}x${metadata.numFrames}")
        onLatentsReceived?.invoke(tokens, metadata, senderId)
    }
}
