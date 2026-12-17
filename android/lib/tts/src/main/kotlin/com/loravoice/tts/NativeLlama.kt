package com.loravoice.tts

import android.util.Log

/**
 * JNI wrapper for llama.cpp inference.
 *
 * Loads a GGUF model and runs autoregressive generation for
 * Fish Speech's text-to-semantic-token pipeline. The native
 * library handles KV cache management, sampling, and token
 * generation internally.
 *
 * The native implementation is in src/main/cpp/llama_jni.cpp
 * and links against the llama.cpp static library built via CMake.
 */
class NativeLlama {

    companion object {
        private const val TAG = "NativeLlama"

        init {
            System.loadLibrary("llama_jni")
        }
    }

    // pointer to the native llama_context, held as a long
    private var nativeHandle: Long = 0

    fun load(modelPath: String, numThreads: Int = 4) {
        nativeHandle = nativeLoad(modelPath, numThreads)
        if (nativeHandle == 0L) {
            throw RuntimeException("Failed to load model: $modelPath")
        }
        Log.i(TAG, "Loaded GGUF model: $modelPath (threads=$numThreads)")
    }

    fun release() {
        if (nativeHandle != 0L) {
            nativeFree(nativeHandle)
            nativeHandle = 0
            Log.i(TAG, "Released")
        }
    }

    /**
     * Generate VQ tokens from text tokens and voice prompt tokens.
     *
     * @param textTokens tokenized text input
     * @param promptVqTokens flattened VQ tokens from reference audio (voice identity)
     * @param promptCodebooks number of VQ codebooks (10 for Fish Speech)
     * @param promptFrames number of time frames in the voice prompt
     * @param maxNewTokens maximum tokens to generate
     * @param temperature sampling temperature
     * @param topP nucleus sampling threshold
     * @return generated VQ token indices, flattened row-major [cb0_f0, cb0_f1, ..., cbN_fM]
     */
    fun generate(
        textTokens: IntArray,
        promptVqTokens: IntArray,
        promptCodebooks: Int,
        promptFrames: Int,
        maxNewTokens: Int = 2048,
        temperature: Float = 0.7f,
        topP: Float = 0.9f,
    ): IntArray {
        if (nativeHandle == 0L) throw IllegalStateException("Model not loaded")

        return nativeGenerate(
            nativeHandle,
            textTokens,
            promptVqTokens,
            promptCodebooks,
            promptFrames,
            maxNewTokens,
            temperature,
            topP,
        )
    }

    // --- JNI declarations ---

    private external fun nativeLoad(modelPath: String, numThreads: Int): Long
    private external fun nativeFree(handle: Long)
    private external fun nativeGenerate(
        handle: Long,
        textTokens: IntArray,
        promptVqTokens: IntArray,
        promptCodebooks: Int,
        promptFrames: Int,
        maxNewTokens: Int,
        temperature: Float,
        topP: Float,
    ): IntArray
}
