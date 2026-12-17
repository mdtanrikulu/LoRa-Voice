package com.loravoice.stt

import org.json.JSONObject
import java.io.File

/**
 * Minimal BPE tokenizer for Moonshine models.
 *
 * Reads a tokenizer.json (HuggingFace format) and supports decode only —
 * encoding is handled by the model's own token generation. We only need
 * to convert output token IDs back to text.
 *
 * The vocab maps integer IDs to string tokens. BPE tokens use "Ġ" (U+0120)
 * to represent leading spaces, following the GPT-2/Whisper convention.
 */
class MoonshineTokenizer(path: String) {

    private val idToToken: Map<Int, String>

    init {
        val json = JSONObject(File(path).readText())
        val model = json.getJSONObject("model")
        val vocab = model.getJSONObject("vocab")

        val map = mutableMapOf<Int, String>()
        for (key in vocab.keys()) {
            map[vocab.getInt(key)] = key
        }
        idToToken = map
    }

    fun decode(tokens: IntArray): String {
        val sb = StringBuilder()
        for (id in tokens) {
            val token = idToToken[id] ?: continue
            sb.append(token)
        }
        // BPE convention: "Ġ" → space, clean up
        return sb.toString()
            .replace("Ġ", " ")
            .replace("Ċ", "\n")
            .trim()
    }
}
