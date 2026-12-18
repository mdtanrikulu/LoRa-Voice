/* ABI checks that need no model files. Compiled as C to prove the header is C. */
#include "loravoice_tts.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(condition)                                                   \
    do {                                                                   \
        if (!(condition)) {                                                \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            ++failures;                                                    \
        }                                                                  \
    } while (0)

static int ignore_audio(const float * samples, size_t count, void * user_data) {
    (void) samples; (void) count; (void) user_data;
    return 0;
}

int main(void) {
    static float audio[44100];
    float embedding[LV_SPEAKER_DIM];
    lv_tts * engine = (lv_tts *) 1;

    CHECK(lv_tts_abi_version() == LV_TTS_ABI_VERSION);
    CHECK(lv_tts_default_params().max_seconds == 60);
    CHECK(lv_tts_last_error() != NULL);

    CHECK(lv_tts_open(NULL, "x", 0, &engine) == LV_ERR_ARGUMENT);
    CHECK(lv_tts_open("/nonexistent", "/nonexistent", 0, &engine) == LV_ERR_MODEL);
    CHECK(engine == NULL);
    CHECK(strlen(lv_tts_last_error()) > 0);

    CHECK(lv_tts_embed_speaker("x", audio, 44100, 8000, embedding) == LV_ERR_ARGUMENT);
    CHECK(lv_tts_embed_speaker("x", audio, 10, 44100, embedding) == LV_ERR_ARGUMENT);
    CHECK(lv_tts_embed_speaker("/nonexistent", audio, 44100, 44100, embedding) == LV_ERR_MODEL);
    audio[7] = NAN;
    CHECK(lv_tts_embed_speaker("x", audio, 44100, 44100, embedding) == LV_ERR_ARGUMENT);

    CHECK(lv_tts_synthesize(NULL, "hi", NULL, NULL, ignore_audio, NULL) == LV_ERR_ARGUMENT);
    lv_tts_close(NULL);

    if (failures == 0) puts("ok");
    return failures != 0;
}
