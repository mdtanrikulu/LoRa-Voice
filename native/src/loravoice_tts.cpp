#include "loravoice_tts.h"

#include "log_state.h"

#include "spk-encoder.h"
#include "zac.h"
#include "zonos3.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kMaxSeconds = 120;
constexpr int kDefaultSeconds = 60;
constexpr int kMinEmbedSeconds = 1;

// Frames decoded per audio chunk. The first chunk is short so playback starts
// early; later ones are longer because the decoder is more efficient on them.
constexpr int kFirstChunkFrames = 8;
constexpr int kChunkFrames = 30;

thread_local std::string last_error;

lv_status fail(lv_status status, const std::string & message) {
    last_error = message;
    return status;
}

// A failure inside the engine, with the reason it logged.
lv_status engine_fail(lv_status status, const std::string & message) {
    const std::string reason = loravoice::last_log_line();
    return fail(status, reason.empty() ? message : message + " (" + reason + ")");
}

// No C++ exception may cross the C ABI.
template <typename Fn>
lv_status guarded(Fn && fn) {
    loravoice::install_log_handler();
    loravoice::clear_last_log_line();
    try {
        return fn();
    } catch (const std::bad_alloc &) {
        return fail(LV_ERR_ENGINE, "out of memory");
    } catch (const std::exception & e) {
        return fail(LV_ERR_ENGINE, e.what());
    } catch (...) {
        return fail(LV_ERR_ENGINE, "unknown error");
    }
}

int default_threads() {
    // ggml's threads wait for each other in a busy loop, so one thread without a
    // core of its own stalls all of them. Leave a core to the rest of the system,
    // and do not reach for the slow cores of phones.
    const int cores = static_cast<int>(std::thread::hardware_concurrency());
    return std::clamp(cores - 1, 1, 4);
}

bool all_finite(const float * values, size_t count) {
    return std::all_of(values, values + count, [](float v) { return std::isfinite(v); });
}

// Turns generated code rows into audio while generation is still running.
//
// Codebook c of frame t sits in row t + c, so frame t is complete once row
// t + n_codebooks - 1 exists. A stop token in codebook c of row r ends the
// speech at frame r - c, which is never earlier than the newest complete frame;
// decoding complete frames therefore never emits audio past the end.
class StreamingDecoder {
public:
    StreamingDecoder(const zac_model & decoder, const zonos3_model & model, const zonos3_prompt & prompt,
                     lv_audio_callback callback, void * user_data)
        : decoder_(decoder), n_codebooks_(static_cast<int>(model.hp.n_codebooks)),
          stop_id_(static_cast<int32_t>(model.hp.eoa_id)), rows_(zonos3_prefill_codes(model, prompt)),
          skip_(static_cast<size_t>(prompt.prefill_frames) * zac_samples_per_frame(decoder)),
          gain_(zac_output_gain(decoder, -1.0)), callback_(callback), user_data_(user_data) {}

    bool push_row(const int32_t * codes) {
        const int row = row_count();
        rows_.insert(rows_.end(), codes, codes + n_codebooks_);
        if (end_frame_ < 0) {
            for (int c = n_codebooks_ - 1; c >= 0; --c) {
                if (codes[c] == stop_id_) {
                    end_frame_ = std::max(0, row - c);
                    break;
                }
            }
        }
        const int chunk = emitted_any_ ? kChunkFrames : kFirstChunkFrames;
        return ready_frames() - stream_.n_done < chunk || decode_to(ready_frames());
    }

    bool finish() {
        if (!decode_to(ready_frames())) return false;
        std::vector<float> audio;
        if (stream_.n_done > 0 && !zac_stream_flush(decoder_, stream_, audio)) {
            failed_ = true;
            return false;
        }
        return emit(audio);
    }

    bool cancelled() const { return cancelled_; }
    bool failed() const { return failed_; }

private:
    int row_count() const { return static_cast<int>(rows_.size()) / n_codebooks_; }

    int ready_frames() const {
        const int complete = std::max(0, row_count() - (n_codebooks_ - 1));
        return end_frame_ < 0 ? complete : std::min(complete, end_frame_);
    }

    bool decode_to(int frame) {
        if (frame <= stream_.n_done) return true;
        std::vector<float> audio;
        if (!zac_stream_decode(decoder_, stream_, rows_.data(), row_count(), frame, audio)) {
            failed_ = true;
            return false;
        }
        return emit(audio);
    }

    bool emit(std::vector<float> & audio) {
        const size_t dropped = std::min(skip_, audio.size());
        skip_ -= dropped;
        const size_t count = audio.size() - dropped;
        if (count == 0) return true;
        float * samples = audio.data() + dropped;
        for (size_t i = 0; i < count; ++i) samples[i] *= gain_;
        zonos3_soft_limit(samples, count);
        emitted_any_ = true;
        if (callback_(samples, count, user_data_) != 0) {
            cancelled_ = true;
            return false;
        }
        return true;
    }

    const zac_model & decoder_;
    const int n_codebooks_;
    const int32_t stop_id_;
    std::vector<int32_t> rows_;
    size_t skip_;
    const float gain_;
    const lv_audio_callback callback_;
    void * const user_data_;
    zac_stream stream_;
    int end_frame_ = -1;
    bool emitted_any_ = false;
    bool cancelled_ = false;
    bool failed_ = false;
};

}  // namespace

struct lv_tts {
    zonos3_model backbone;
    zac_model decoder;
    std::mutex mutex;

    ~lv_tts() {
        zac_free(decoder);
        zonos3_model_free(backbone);
    }
};

extern "C" {

int lv_tts_abi_version(void) { return LV_TTS_ABI_VERSION; }

const char * lv_tts_last_error(void) { return last_error.c_str(); }

lv_synthesis_params lv_tts_default_params(void) { return {0, kDefaultSeconds}; }

lv_status lv_tts_open(const char * backbone_path, const char * decoder_path, int32_t threads, lv_tts ** out) {
    if (!backbone_path || !decoder_path || !out) return fail(LV_ERR_ARGUMENT, "paths and out are required");
    *out = nullptr;
    return guarded([&]() -> lv_status {
        auto engine = std::make_unique<lv_tts>();
        if (!zonos3_model_load(engine->backbone, backbone_path, false))
            return engine_fail(LV_ERR_MODEL, std::string("cannot load backbone: ") + backbone_path);
        if (engine->backbone.hp.speaker_dim != LV_SPEAKER_DIM)
            return fail(LV_ERR_MODEL, "backbone expects a different speaker embedding size");
        if (!zac_load(engine->decoder, decoder_path, false))
            return engine_fail(LV_ERR_MODEL, std::string("cannot load decoder: ") + decoder_path);
        if (engine->decoder.sample_rate != LV_SAMPLE_RATE)
            return fail(LV_ERR_MODEL, "decoder has an unexpected sample rate");
        const int n = threads > 0 ? threads : default_threads();
        ggml_backend_cpu_set_n_threads(engine->backbone.backend, n);
        ggml_backend_cpu_set_n_threads(engine->decoder.backend, n);
        *out = engine.release();
        return LV_OK;
    });
}

void lv_tts_close(lv_tts * engine) { delete engine; }

lv_status lv_tts_embed_speaker(const char * encoder_path, const float * samples, size_t count,
                               int32_t sample_rate, float out_embedding[LV_SPEAKER_DIM]) {
    if (!encoder_path || !samples || !out_embedding) return fail(LV_ERR_ARGUMENT, "encoder, samples and output are required");
    if (sample_rate != 16000 && sample_rate != 44100) return fail(LV_ERR_ARGUMENT, "sample rate must be 16000 or 44100");
    if (count < static_cast<size_t>(sample_rate) * kMinEmbedSeconds) return fail(LV_ERR_ARGUMENT, "recording is too short");
    if (!all_finite(samples, count)) return fail(LV_ERR_ARGUMENT, "recording contains non-finite samples");
    return guarded([&]() -> lv_status {
        spk_model encoder;
        std::vector<float> embedding;
        const bool loaded = spk_load(encoder, encoder_path, false);
        if (loaded) ggml_backend_cpu_set_n_threads(encoder.backend_cpu, default_threads());
        const bool embedded = loaded && spk_embed(encoder, samples, static_cast<int64_t>(count), sample_rate, embedding);
        spk_free(encoder);
        if (!loaded) return engine_fail(LV_ERR_MODEL, std::string("cannot load speaker encoder: ") + encoder_path);
        if (!embedded || embedding.size() != LV_SPEAKER_DIM) return engine_fail(LV_ERR_ENGINE, "speaker encoding failed");
        std::copy(embedding.begin(), embedding.end(), out_embedding);
        return LV_OK;
    });
}

lv_status lv_tts_synthesize(lv_tts * engine, const char * text, const float * embedding,
                            const lv_synthesis_params * params, lv_audio_callback callback, void * user_data) {
    if (!engine || !text || !callback) return fail(LV_ERR_ARGUMENT, "engine, text and callback are required");
    if (!*text) return fail(LV_ERR_ARGUMENT, "text is empty");
    // Extreme values overflow to NaN inside the engine, whose sampler then reads out of bounds.
    if (embedding && !std::all_of(embedding, embedding + LV_SPEAKER_DIM,
                                  [](float v) { return std::fabs(v) <= LV_MAX_EMBEDDING_VALUE; })) {
        return fail(LV_ERR_ARGUMENT, "embedding contains values that are not finite or too large");
    }
    const lv_synthesis_params p = params ? *params : lv_tts_default_params();
    if (p.max_seconds < 1 || p.max_seconds > kMaxSeconds) return fail(LV_ERR_ARGUMENT, "max_seconds must be 1..120");

    return guarded([&]() -> lv_status {
        std::lock_guard<std::mutex> lock(engine->mutex);

        zonos3_prompt_options options;
        options.speaker_embedding = embedding;
        zonos3_prompt prompt;
        std::string error;
        if (!zonos3_build_prompt(engine->backbone, text, options, prompt, &error)) return fail(LV_ERR_ARGUMENT, error);

        // The delay pattern needs n_codebooks - 1 extra rows to complete the last frame.
        const int max_rows = static_cast<int>(p.max_seconds * ZONOS3_FRAME_RATE) +
                             static_cast<int>(engine->backbone.hp.n_codebooks) - 1;
        zonos3_sampling sampling;
        sampling.seed = p.seed;

        StreamingDecoder stream(engine->decoder, engine->backbone, prompt, callback, user_data);
        std::vector<int32_t> codes;
        int eos_frame = -1;
        const int generated = zonos3_generate(
            engine->backbone, prompt, max_rows, sampling, 1.0f, codes, eos_frame, true, nullptr,
            [&](int, const int32_t * row, int) { return stream.push_row(row); });

        if (stream.cancelled()) return fail(LV_ERR_CANCELLED, "cancelled");
        if (stream.failed()) return engine_fail(LV_ERR_ENGINE, "audio decoding failed");
        if (generated < 0) return engine_fail(LV_ERR_ENGINE, "speech generation failed");
        if (!stream.finish()) {
            return stream.cancelled() ? fail(LV_ERR_CANCELLED, "cancelled")
                                      : engine_fail(LV_ERR_ENGINE, "audio decoding failed");
        }
        return LV_OK;
    });
}

}  // extern "C"
