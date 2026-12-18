// JNI binding of the C ABI in loravoice_tts.h for com.loravoice.tts.NativeTts.
//
// Text crosses the boundary as UTF-8 byte arrays. JNI's own string functions use
// "modified UTF-8", which encodes characters outside the BMP and U+0000 differently.

#include "loravoice_tts.h"

#include <jni.h>

#include <cstring>
#include <new>
#include <string>

#if defined(__ANDROID__)
#include <android/log.h>
#else
#include <cstdio>
#endif

#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace {

constexpr const char * kBindingClass = "com/loravoice/tts/NativeTts";
constexpr const char * kExceptionClass = "com/loravoice/tts/SpeechEngineException";
constexpr const char * kSinkClass = "com/loravoice/tts/AudioChunkListener";

// Set once in JNI_OnLoad. The classes are never unloaded while the library is in use.
jclass exception_class = nullptr;
jmethodID exception_constructor = nullptr;
jmethodID on_chunk = nullptr;

void log_line(const char * line, void *) {
#if defined(__ANDROID__)
    __android_log_write(ANDROID_LOG_DEBUG, "LoRaVoiceEngine", line);
#else
    std::fprintf(stderr, "%s\n", line);
#endif
}

// Copies a byte array into a string. Returns false with an exception pending on failure.
bool to_string(JNIEnv * env, jbyteArray bytes, std::string & out) {
    const jsize length = env->GetArrayLength(bytes);
    out.resize(static_cast<size_t>(length));
    env->GetByteArrayRegion(bytes, 0, length, reinterpret_cast<jbyte *>(out.data()));
    return !env->ExceptionCheck();
}

void throw_status(JNIEnv * env, int status, const char * message) {
    // An exception from the listener explains the failure better than the status it caused.
    if (env->ExceptionCheck()) return;
    const jsize length = static_cast<jsize>(std::strlen(message));
    jbyteArray bytes = env->NewByteArray(length);
    if (!bytes) return;
    env->SetByteArrayRegion(bytes, 0, length, reinterpret_cast<const jbyte *>(message));
    auto exception = static_cast<jthrowable>(
        env->NewObject(exception_class, exception_constructor, static_cast<jint>(status), bytes));
    if (exception) env->Throw(exception);
    env->DeleteLocalRef(bytes);
}

// No C++ exception may reach the virtual machine.
template <typename Fn>
auto guarded(JNIEnv * env, Fn && fn) -> decltype(fn()) {
    try {
        return fn();
    } catch (const std::bad_alloc &) {
        throw_status(env, LV_ERR_ENGINE, "out of memory");
    } catch (...) {
        throw_status(env, LV_ERR_ENGINE, "unknown error");
    }
    return decltype(fn())();
}

struct Listener {
    JNIEnv * env;
    jobject object;
};

// The engine calls this on the thread that called lv_tts_synthesize, so its JNIEnv is valid here.
int deliver_chunk(const float * samples, size_t count, void * user_data) {
    const auto * listener = static_cast<const Listener *>(user_data);
    JNIEnv * env = listener->env;
    jfloatArray chunk = env->NewFloatArray(static_cast<jsize>(count));
    if (!chunk) return 1;
    env->SetFloatArrayRegion(chunk, 0, static_cast<jsize>(count), samples);
    const jboolean more = env->CallBooleanMethod(listener->object, on_chunk, chunk);
    env->DeleteLocalRef(chunk);
    return env->ExceptionCheck() || !more;
}

jint abi_version(JNIEnv *, jclass) { return lv_tts_abi_version(); }

jboolean is_cpu_supported(JNIEnv *, jclass) {
#if defined(__ANDROID__)
    // ggml is compiled for these instructions. Running it without them ends in SIGILL.
    constexpr unsigned long required = HWCAP_FPHP | HWCAP_ASIMDHP | HWCAP_ASIMDDP;
    return (getauxval(AT_HWCAP) & required) == required;
#else
    return JNI_TRUE;
#endif
}

void set_logging(JNIEnv *, jclass, jboolean enabled) {
    lv_tts_set_log_callback(enabled ? log_line : nullptr, nullptr);
}

jlong open_engine(JNIEnv * env, jclass, jbyteArray backbone, jbyteArray decoder, jint threads) {
    return guarded(env, [&]() -> jlong {
        std::string backbone_path, decoder_path;
        if (!to_string(env, backbone, backbone_path) || !to_string(env, decoder, decoder_path)) return 0;
        lv_tts * engine = nullptr;
        const lv_status status = lv_tts_open(backbone_path.c_str(), decoder_path.c_str(), threads, &engine);
        if (status != LV_OK) throw_status(env, status, lv_tts_last_error());
        return static_cast<jlong>(reinterpret_cast<intptr_t>(engine));
    });
}

void close_engine(JNIEnv *, jclass, jlong engine) {
    lv_tts_close(reinterpret_cast<lv_tts *>(static_cast<intptr_t>(engine)));
}

jfloatArray embed_speaker(JNIEnv * env, jclass, jbyteArray encoder, jfloatArray samples, jint sample_rate) {
    return guarded(env, [&]() -> jfloatArray {
        std::string encoder_path;
        if (!to_string(env, encoder, encoder_path)) return nullptr;
        const jsize count = env->GetArrayLength(samples);
        // May be a copy or the array itself. Either way it is released without writing back.
        jfloat * recording = env->GetFloatArrayElements(samples, nullptr);
        if (!recording) return nullptr;
        float embedding[LV_SPEAKER_DIM];
        const lv_status status = lv_tts_embed_speaker(encoder_path.c_str(), recording, static_cast<size_t>(count),
                                                      sample_rate, embedding);
        env->ReleaseFloatArrayElements(samples, recording, JNI_ABORT);
        if (status != LV_OK) {
            throw_status(env, status, lv_tts_last_error());
            return nullptr;
        }
        jfloatArray result = env->NewFloatArray(LV_SPEAKER_DIM);
        if (result) env->SetFloatArrayRegion(result, 0, LV_SPEAKER_DIM, embedding);
        return result;
    });
}

void synthesize(JNIEnv * env, jclass, jlong engine, jbyteArray text, jfloatArray embedding, jint seed,
                jint max_seconds, jobject listener) {
    guarded(env, [&]() -> int {
        std::string utf8;
        if (!to_string(env, text, utf8)) return 0;
        float voice[LV_SPEAKER_DIM];
        if (embedding) {
            if (env->GetArrayLength(embedding) != LV_SPEAKER_DIM) {
                throw_status(env, LV_ERR_ARGUMENT, "the voice has a different embedding size");
                return 0;
            }
            env->GetFloatArrayRegion(embedding, 0, LV_SPEAKER_DIM, voice);
        }
        const lv_synthesis_params params = {static_cast<uint32_t>(seed), max_seconds};
        Listener target = {env, listener};
        const lv_status status =
            lv_tts_synthesize(reinterpret_cast<lv_tts *>(static_cast<intptr_t>(engine)), utf8.c_str(),
                              embedding ? voice : nullptr, &params, deliver_chunk, &target);
        if (status != LV_OK) throw_status(env, status, lv_tts_last_error());
        return 0;
    });
}

// The virtual machine compares these signatures with the Kotlin declarations when the library is loaded.
const JNINativeMethod methods[] = {
    {const_cast<char *>("abiVersion"), const_cast<char *>("()I"), reinterpret_cast<void *>(abi_version)},
    {const_cast<char *>("isCpuSupported"), const_cast<char *>("()Z"), reinterpret_cast<void *>(is_cpu_supported)},
    {const_cast<char *>("setLogging"), const_cast<char *>("(Z)V"), reinterpret_cast<void *>(set_logging)},
    {const_cast<char *>("open"), const_cast<char *>("([B[BI)J"), reinterpret_cast<void *>(open_engine)},
    {const_cast<char *>("close"), const_cast<char *>("(J)V"), reinterpret_cast<void *>(close_engine)},
    {const_cast<char *>("embedSpeaker"), const_cast<char *>("([B[FI)[F"), reinterpret_cast<void *>(embed_speaker)},
    {const_cast<char *>("synthesize"),
     const_cast<char *>("(J[B[FIILcom/loravoice/tts/AudioChunkListener;)V"), reinterpret_cast<void *>(synthesize)},
};

}  // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM * vm, void *) {
    JNIEnv * env = nullptr;
    if (vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) != JNI_OK) return JNI_ERR;

    jclass exception = env->FindClass(kExceptionClass);
    if (!exception) return JNI_ERR;
    exception_class = static_cast<jclass>(env->NewGlobalRef(exception));
    exception_constructor = env->GetMethodID(exception, "<init>", "(I[B)V");
    if (!exception_class || !exception_constructor) return JNI_ERR;

    jclass sink = env->FindClass(kSinkClass);
    if (!sink) return JNI_ERR;
    on_chunk = env->GetMethodID(sink, "onChunk", "([F)Z");
    if (!on_chunk) return JNI_ERR;

    jclass binding = env->FindClass(kBindingClass);
    if (!binding) return JNI_ERR;
    const jint count = static_cast<jint>(sizeof(methods) / sizeof(methods[0]));
    if (env->RegisterNatives(binding, methods, count) != JNI_OK) return JNI_ERR;
    return JNI_VERSION_1_6;
}
