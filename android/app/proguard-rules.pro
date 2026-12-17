# LoRa Voice ProGuard rules

# ONNX Runtime uses reflection for JNI
-keep class ai.onnxruntime.** { *; }
-keepclassmembers class ai.onnxruntime.** { *; }

# llama.cpp JNI bridge
-keep class com.loravoice.tts.NativeLlama { *; }
-keepclassmembers class com.loravoice.tts.NativeLlama {
    native <methods>;
}

# Meshtastic protobuf fields accessed via reflection
-keep class com.loravoice.transport.MeshtasticProtocol { *; }

# Protocol packet classes used with Gson in tests
-keep class com.loravoice.protocol.** { *; }
