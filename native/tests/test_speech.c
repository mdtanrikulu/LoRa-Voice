/* End-to-end checks with the real models. Exits with 77 (skipped) without them. */
#include "loravoice_tts.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_SAMPLES (LV_SAMPLE_RATE * 30)

static int failures = 0;

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "%s:%d: %s [%s]\n", __FILE__, __LINE__, #condition, \
                    lv_tts_last_error());                                      \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

typedef struct capture {
    float * samples;
    size_t count;
    int chunks;
    int cancel_after; /* chunks, or 0 to run to the end */
} capture;

static int collect(const float * samples, size_t count, void * user_data) {
    capture * c = user_data;
    if (c->count + count > MAX_SAMPLES) return 1;
    memcpy(c->samples + c->count, samples, count * sizeof *samples);
    c->count += count;
    c->chunks++;
    return c->cancel_after != 0 && c->chunks >= c->cancel_after;
}

static void count_lines(const char * line, void * user_data) {
    (void) line;
    ++*(int *) user_data;
}

static float cosine(const float * a, const float * b) {
    double dot = 0, aa = 0, bb = 0;
    for (int i = 0; i < LV_SPEAKER_DIM; ++i) {
        dot += (double) a[i] * b[i];
        aa += (double) a[i] * a[i];
        bb += (double) b[i] * b[i];
    }
    return (float) (dot / sqrt(aa * bb));
}

int main(void) {
    const char * dir = getenv("LORAVOICE_MODELS_DIR");
    if (!dir || !*dir) {
        puts("LORAVOICE_MODELS_DIR is not set; skipping");
        return 77;
    }
    char backbone[4096], decoder[4096], encoder[4096];
    snprintf(backbone, sizeof backbone, "%s/backbone-ptq-out8.gguf", dir);
    snprintf(decoder, sizeof decoder, "%s/zac-keep2-q8.gguf", dir);
    snprintf(encoder, sizeof encoder, "%s/spk-encoder.gguf", dir);

    int lines = 0;
    lv_tts_set_log_callback(count_lines, &lines);
    lv_tts * engine = NULL;
    CHECK(lv_tts_open(backbone, decoder, 0, &engine) == LV_OK);
    if (!engine) return 1;
    CHECK(lines > 0);
    lv_tts_set_log_callback(NULL, NULL);

    const char * text = "The radio check was fine. Meet me by the old bridge, and bring the spare battery.";
    capture first = {calloc(MAX_SAMPLES, sizeof(float)), 0, 0, 0};
    capture second = {calloc(MAX_SAMPLES, sizeof(float)), 0, 0, 0};
    capture cancelled = {calloc(MAX_SAMPLES, sizeof(float)), 0, 0, 1};
    if (!first.samples || !second.samples || !cancelled.samples) return 1;

    /* Speak in an arbitrary voice, then ask for that voice again from its embedding. */
    CHECK(lv_tts_synthesize(engine, text, NULL, NULL, collect, &first) == LV_OK);
    CHECK(first.chunks > 1);
    CHECK(first.count > LV_SAMPLE_RATE * 2 && first.count < LV_SAMPLE_RATE * 15);
    float peak = 0;
    for (size_t i = 0; i < first.count; ++i) peak = fmaxf(peak, fabsf(first.samples[i]));
    CHECK(peak > 0.05f && peak <= 1.0f);

    float voice[LV_SPEAKER_DIM], again[LV_SPEAKER_DIM];
    CHECK(lv_tts_embed_speaker(encoder, first.samples, first.count, LV_SAMPLE_RATE, voice) == LV_OK);
    CHECK(lv_tts_synthesize(engine, text, voice, NULL, collect, &second) == LV_OK);
    CHECK(lv_tts_embed_speaker(encoder, second.samples, second.count, LV_SAMPLE_RATE, again) == LV_OK);
    const float similarity = cosine(voice, again);
    printf("similarity %.3f\n", similarity);
    CHECK(similarity > 0.5f); /* different speakers score about 0.1 */

    /* The same request gives the same audio. */
    const size_t count = second.count;
    memcpy(first.samples, second.samples, count * sizeof(float));
    second.count = 0;
    CHECK(lv_tts_synthesize(engine, text, voice, NULL, collect, &second) == LV_OK);
    CHECK(second.count == count && memcmp(first.samples, second.samples, count * sizeof(float)) == 0);

    /* Cancelling stops at once and leaves the engine usable. */
    CHECK(lv_tts_synthesize(engine, text, voice, NULL, collect, &cancelled) == LV_ERR_CANCELLED);
    CHECK(cancelled.chunks == 1);
    const lv_synthesis_params brief = {1, 1};
    cancelled.count = 0;
    cancelled.chunks = 0;
    cancelled.cancel_after = 0;
    CHECK(lv_tts_synthesize(engine, text, voice, &brief, collect, &cancelled) == LV_OK);
    CHECK(cancelled.count <= LV_SAMPLE_RATE);

    CHECK(lv_tts_synthesize(engine, "", voice, NULL, collect, &cancelled) == LV_ERR_ARGUMENT);

    /* Voices come from strangers. The worst ones the library accepts must be harmless. */
    const float extremes[][2] = {
        {LV_MAX_EMBEDDING_VALUE, -LV_MAX_EMBEDDING_VALUE},
        {LV_MAX_EMBEDDING_VALUE, LV_MAX_EMBEDDING_VALUE},
        {LV_MAX_EMBEDDING_VALUE, 0.0f},
        {1e-45f, -1e-45f},
    };
    for (size_t e = 0; e < sizeof extremes / sizeof *extremes; ++e) {
        float hostile[LV_SPEAKER_DIM];
        for (int i = 0; i < LV_SPEAKER_DIM; ++i) hostile[i] = extremes[e][i % 2];
        cancelled.count = 0;
        CHECK(lv_tts_synthesize(engine, "Yes.", hostile, &brief, collect, &cancelled) == LV_OK);
        for (size_t i = 0; i < cancelled.count; ++i) {
            if (!isfinite(cancelled.samples[i])) {
                CHECK(!"audio is finite");
                break;
            }
        }
    }
    const float refused[] = {LV_MAX_EMBEDDING_VALUE * 1.001f, -1e38f, INFINITY, NAN};
    for (size_t r = 0; r < sizeof refused / sizeof *refused; ++r) {
        float hostile[LV_SPEAKER_DIM] = {0};
        hostile[LV_SPEAKER_DIM - 1] = refused[r];
        CHECK(lv_tts_synthesize(engine, "Yes.", hostile, &brief, collect, &cancelled) == LV_ERR_ARGUMENT);
    }

    lv_tts_close(engine);
    free(first.samples);
    free(second.samples);
    free(cancelled.samples);
    if (failures == 0) puts("ok");
    return failures != 0;
}
