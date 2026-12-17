package com.loravoice.tts

import org.json.JSONObject
import java.io.File

/**
 * Text tokenizer for Fish Speech.
 *
 * Reads a HuggingFace tokenizer.json and provides encode/decode
 * for the text portion of Fish Speech's input. The VQ token
 * vocabulary is separate and handled by the codec, not this tokenizer.
 */
class FishTokenizer(path: String) {

    private val tokenToId: Map<String, Int>
    private val idToToken: Map<Int, String>
    private val merges: List<Pair<String, String>>

    init {
        val json = JSONObject(File(path).readText())
        val model = json.getJSONObject("model")
        val vocab = model.getJSONObject("vocab")

        val t2i = mutableMapOf<String, Int>()
        for (key in vocab.keys()) {
            t2i[key] = vocab.getInt(key)
        }
        tokenToId = t2i
        idToToken = t2i.entries.associate { it.value to it.key }

        // load BPE merges
        val mergesArray = model.optJSONArray("merges")
        val m = mutableListOf<Pair<String, String>>()
        if (mergesArray != null) {
            for (i in 0 until mergesArray.length()) {
                val parts = mergesArray.getString(i).split(" ", limit = 2)
                if (parts.size == 2) {
                    m.add(parts[0] to parts[1])
                }
            }
        }
        merges = m
    }

    /**
     * Encode text to token IDs using byte-level BPE.
     */
    fun encode(text: String): IntArray {
        // byte-level BPE: convert text to byte-level tokens first
        val byteTokens = text.toByteArray(Charsets.UTF_8).map { b ->
            BYTE_ENCODER[b.toInt() and 0xFF] ?: '?'
        }.map { it.toString() }.toMutableList()

        // apply BPE merges
        applyMerges(byteTokens)

        // lookup token IDs
        return byteTokens.mapNotNull { tokenToId[it] }.toIntArray()
    }

    fun decode(tokens: IntArray): String {
        val sb = StringBuilder()
        for (id in tokens) {
            sb.append(idToToken[id] ?: "")
        }
        // reverse byte-level encoding
        val bytes = sb.toString().map { c ->
            BYTE_DECODER[c] ?: c.code
        }.map { it.toByte() }.toByteArray()
        return String(bytes, Charsets.UTF_8)
    }

    private fun applyMerges(tokens: MutableList<String>) {
        for ((a, b) in merges) {
            var i = 0
            while (i < tokens.size - 1) {
                if (tokens[i] == a && tokens[i + 1] == b) {
                    tokens[i] = a + b
                    tokens.removeAt(i + 1)
                } else {
                    i++
                }
            }
        }
    }

    companion object {
        // GPT-2 byte-level BPE character mapping
        private val BYTE_ENCODER: Map<Int, Char> = buildMap {
            val bs = mutableListOf<Int>()
            // printable ASCII ranges
            for (b in '!'.code..'~'.code) bs.add(b)
            for (b in '¡'.code..'¬'.code) bs.add(b)
            for (b in '®'.code..'ÿ'.code) bs.add(b)

            val cs = bs.toMutableList()
            var n = 0
            for (b in 0..255) {
                if (b !in bs) {
                    bs.add(b)
                    cs.add(256 + n)
                    n++
                }
            }
            for (i in bs.indices) {
                put(bs[i], cs[i].toChar())
            }
        }

        private val BYTE_DECODER: Map<Char, Int> = BYTE_ENCODER.entries.associate { it.value to it.key }
    }
}
