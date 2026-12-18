/*
 * LoRa-Voice speech synthesis: a small C ABI over the ZONOS3-Mini engine.
 *
 * The same library backs the Python package (ctypes) and the Android app (JNI).
 *
 * Threading: an engine serialises its own calls, so it may be shared between
 * threads. lv_tts_close() must not race any other call on the same engine.
 *
 * Strings are UTF-8. Audio is mono 32-bit float in [-1, 1].
 */
#ifndef LORAVOICE_TTS_H
#define LORAVOICE_TTS_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  define LV_API __declspec(dllexport)
#else
#  define LV_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Bumped on any incompatible change to this header. */
#define LV_TTS_ABI_VERSION 1

/* Number of float values in a speaker embedding. */
#define LV_SPEAKER_DIM 192

/* Largest magnitude accepted in an embedding. Real ones stay near 1. */
#define LV_MAX_EMBEDDING_VALUE 1000.0f

/* Sample rate of synthesised audio, in Hz. */
#define LV_SAMPLE_RATE 44100

typedef enum lv_status {
    LV_OK = 0,
    LV_ERR_ARGUMENT = 1,    /* a parameter is missing or out of range */
    LV_ERR_MODEL = 2,       /* a model file is missing, corrupt or incompatible */
    LV_ERR_ENGINE = 3,      /* inference failed */
    LV_ERR_CANCELLED = 4    /* the audio callback asked to stop */
} lv_status;

typedef struct lv_tts lv_tts;

typedef struct lv_synthesis_params {
    uint32_t seed;        /* same seed, text, voice and build: same audio */
    int32_t  max_seconds; /* upper bound on generated audio, 1..120 */
} lv_synthesis_params;

/*
 * Receives audio as it is generated. `samples` is only valid during the call.
 * Return 0 to continue, anything else to cancel.
 */
typedef int (*lv_audio_callback)(const float * samples, size_t count, void * user_data);

/* Receives one line of engine diagnostics, without the newline. May be called from any thread. */
typedef void (*lv_log_callback)(const char * line, void * user_data);

LV_API int lv_tts_abi_version(void);

/*
 * Choose where diagnostics go. They are discarded by default. The callback must
 * not call back into this library. NULL turns logging off again.
 */
LV_API void lv_tts_set_log_callback(lv_log_callback callback, void * user_data);

/* Message for the last failure on the calling thread; never NULL. */
LV_API const char * lv_tts_last_error(void);

/* Default parameters: seed 0, at most 60 seconds. */
LV_API lv_synthesis_params lv_tts_default_params(void);

/*
 * Load the backbone and decoder. `threads` <= 0 selects a default.
 * On success stores the engine in *out; free it with lv_tts_close().
 */
LV_API lv_status lv_tts_open(const char * backbone_path, const char * decoder_path,
                             int32_t threads, lv_tts ** out);

/* Free an engine. NULL is ignored. */
LV_API void lv_tts_close(lv_tts * engine);

/*
 * Compute the speaker embedding of a recording. Needs no engine: the encoder is
 * loaded for the call and released afterwards, because a device embeds its own
 * voice rarely. `sample_rate` must be 16000 or 44100; at least one second of
 * audio is required and only the first 60 seconds are used.
 */
LV_API lv_status lv_tts_embed_speaker(const char * encoder_path, const float * samples, size_t count,
                                      int32_t sample_rate, float out_embedding[LV_SPEAKER_DIM]);

/*
 * Speak `text` in the voice of `embedding`. `embedding` may be NULL, in which
 * case the voice is arbitrary; its values must be within +-LV_MAX_EMBEDDING_VALUE.
 * `params` may be NULL for the defaults.
 */
LV_API lv_status lv_tts_synthesize(lv_tts * engine, const char * text,
                                   const float * embedding, const lv_synthesis_params * params,
                                   lv_audio_callback callback, void * user_data);

#ifdef __cplusplus
}
#endif

#endif /* LORAVOICE_TTS_H */
