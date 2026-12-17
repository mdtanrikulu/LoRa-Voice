#include <jni.h>
#include <android/log.h>
#include <llama.h>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <random>

#define TAG "LlamaJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

struct LlamaContext {
    llama_model* model;
    llama_context* ctx;
    const llama_vocab* vocab;
    int n_threads;
};

// Helper: fill batch slot manually (replaces removed llama_batch_add)
static void batch_add(
    llama_batch& batch, llama_token token, llama_pos pos,
    llama_seq_id seq_id, bool logits
) {
    int i = batch.n_tokens;
    batch.token[i]     = token;
    batch.pos[i]       = pos;
    batch.n_seq_id[i]  = 1;
    batch.seq_id[i][0] = seq_id;
    batch.logits[i]    = logits ? 1 : 0;
    batch.n_tokens++;
}

// Helper: reset batch token count (replaces removed llama_batch_clear)
static void batch_clear(llama_batch& batch) {
    batch.n_tokens = 0;
}

/**
 * Top-p (nucleus) sampling from logits.
 */
static llama_token sample_top_p(
    float* logits, int n_vocab, float temperature, float top_p,
    std::mt19937& rng
) {
    if (temperature > 0.0f) {
        for (int i = 0; i < n_vocab; i++) {
            logits[i] /= temperature;
        }
    }

    float max_logit = *std::max_element(logits, logits + n_vocab);
    float sum = 0.0f;
    std::vector<float> probs(n_vocab);
    for (int i = 0; i < n_vocab; i++) {
        probs[i] = std::exp(logits[i] - max_logit);
        sum += probs[i];
    }
    for (int i = 0; i < n_vocab; i++) {
        probs[i] /= sum;
    }

    std::vector<std::pair<float, int>> sorted(n_vocab);
    for (int i = 0; i < n_vocab; i++) {
        sorted[i] = {probs[i], i};
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    float cumulative = 0.0f;
    int cutoff = n_vocab;
    for (int i = 0; i < n_vocab; i++) {
        cumulative += sorted[i].first;
        if (cumulative >= top_p) {
            cutoff = i + 1;
            break;
        }
    }

    float renorm_sum = 0.0f;
    for (int i = 0; i < cutoff; i++) {
        renorm_sum += sorted[i].first;
    }

    std::uniform_real_distribution<float> dist(0.0f, renorm_sum);
    float r = dist(rng);
    float acc = 0.0f;
    for (int i = 0; i < cutoff; i++) {
        acc += sorted[i].first;
        if (acc >= r) {
            return sorted[i].second;
        }
    }
    return sorted[0].second;
}

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_loravoice_tts_NativeLlama_nativeLoad(
    JNIEnv* env, jobject, jstring modelPath, jint numThreads
) {
    const char* path = env->GetStringUTFChars(modelPath, nullptr);

    llama_model_params model_params = llama_model_default_params();
    llama_model* model = llama_model_load_from_file(path, model_params);
    env->ReleaseStringUTFChars(modelPath, path);

    if (!model) {
        LOGE("Failed to load model");
        return 0;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 4096;
    ctx_params.n_threads = numThreads;
    ctx_params.n_threads_batch = numThreads;

    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        LOGE("Failed to create context");
        llama_model_free(model);
        return 0;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);

    auto* wrapper = new LlamaContext{model, ctx, vocab, numThreads};
    LOGI("Model loaded, n_ctx=%d, threads=%d",
         llama_n_ctx(ctx), numThreads);

    return reinterpret_cast<jlong>(wrapper);
}

JNIEXPORT void JNICALL
Java_com_loravoice_tts_NativeLlama_nativeFree(
    JNIEnv*, jobject, jlong handle
) {
    auto* wrapper = reinterpret_cast<LlamaContext*>(handle);
    if (wrapper) {
        if (wrapper->ctx) llama_free(wrapper->ctx);
        if (wrapper->model) llama_model_free(wrapper->model);
        delete wrapper;
        LOGI("Context freed");
    }
}

JNIEXPORT jintArray JNICALL
Java_com_loravoice_tts_NativeLlama_nativeGenerate(
    JNIEnv* env, jobject,
    jlong handle,
    jintArray textTokens,
    jintArray promptVqTokens,
    jint promptCodebooks,
    jint promptFrames,
    jint maxNewTokens,
    jfloat temperature,
    jfloat topP
) {
    auto* wrapper = reinterpret_cast<LlamaContext*>(handle);
    if (!wrapper || !wrapper->ctx || !wrapper->model) {
        LOGE("Invalid context");
        return env->NewIntArray(0);
    }

    jint* text = env->GetIntArrayElements(textTokens, nullptr);
    jint* vq = env->GetIntArrayElements(promptVqTokens, nullptr);
    int textLen = env->GetArrayLength(textTokens);
    int vqLen = env->GetArrayLength(promptVqTokens);

    // build prompt: text tokens followed by VQ prompt tokens
    std::vector<llama_token> prompt;
    prompt.reserve(textLen + vqLen);
    for (int i = 0; i < textLen; i++) {
        prompt.push_back(static_cast<llama_token>(text[i]));
    }
    for (int i = 0; i < vqLen; i++) {
        prompt.push_back(static_cast<llama_token>(vq[i]));
    }

    env->ReleaseIntArrayElements(textTokens, text, JNI_ABORT);
    env->ReleaseIntArrayElements(promptVqTokens, vq, JNI_ABORT);

    // clear memory (KV cache)
    llama_memory_t mem = llama_get_memory(wrapper->ctx);
    llama_memory_clear(mem, true);

    // process prompt in batch
    llama_batch batch = llama_batch_init(prompt.size(), 0, 1);
    for (size_t i = 0; i < prompt.size(); i++) {
        batch_add(batch, prompt[i], i, 0, i == prompt.size() - 1);
    }

    if (llama_decode(wrapper->ctx, batch) != 0) {
        LOGE("Prompt decode failed");
        llama_batch_free(batch);
        return env->NewIntArray(0);
    }

    int n_vocab = llama_vocab_n_tokens(wrapper->vocab);
    std::vector<int> generated;
    generated.reserve(maxNewTokens);

    std::mt19937 rng(42);

    for (int step = 0; step < maxNewTokens; step++) {
        float* logits = llama_get_logits_ith(wrapper->ctx, -1);

        llama_token next = sample_top_p(logits, n_vocab, temperature, topP, rng);

        if (llama_vocab_is_eog(wrapper->vocab, next)) {
            break;
        }

        generated.push_back(next);

        // prepare next decode step
        batch_clear(batch);
        batch_add(batch, next, prompt.size() + step, 0, true);

        if (llama_decode(wrapper->ctx, batch) != 0) {
            LOGE("Decode failed at step %d", step);
            break;
        }
    }

    llama_batch_free(batch);

    LOGI("Generated %zu tokens", generated.size());

    jintArray result = env->NewIntArray(generated.size());
    if (result) {
        env->SetIntArrayRegion(result, 0, generated.size(),
                               reinterpret_cast<jint*>(generated.data()));
    }
    return result;
}

} // extern "C"
