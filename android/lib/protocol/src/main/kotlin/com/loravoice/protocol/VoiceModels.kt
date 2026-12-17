package com.loravoice.protocol

/** The voice model registry, section 5 of the specification. */
public object VoiceModels {
    /** ZONOS3-Mini with the MECT-B2 speaker encoder. */
    public const val ZONOS3_MINI: Int = 0x0001

    private val dimensions = mapOf(ZONOS3_MINI to 192)

    /** Length of the model's embeddings, or null for a model that is not registered. */
    public fun dimensionOf(modelId: Int): Int? = dimensions[modelId]
}
