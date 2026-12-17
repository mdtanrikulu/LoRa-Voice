# native/jni/loravoice_jni.cpp looks these up by name.
-keep,includedescriptorclasses class com.loravoice.tts.NativeTts {
    native <methods>;
}
-keep class com.loravoice.tts.SpeechEngineException {
    <init>(int, byte[]);
}
-keep interface com.loravoice.tts.AudioChunkListener {
    boolean onChunk(float[]);
}
