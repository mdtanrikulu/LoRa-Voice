// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef LORAVOICE_TRIAL_ENGINE_H
#define LORAVOICE_TRIAL_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * What the C++ part found. A flag is 1 for yes, 0 for no and -1 for unknown.
 *
 * The three dot products are of the same whole numbers, so that they are equal
 * to the last bit however they are added up.
 */
typedef struct {
    /** The value of __cplusplus, such as 201703. */
    int32_t cxx_standard;

    float dot_plain;
    /** With NEON, or the plain loop again where there is no NEON. */
    float dot_vector;
    /** With Accelerate of Apple, or 0 where there is none. */
    float dot_accelerate;
    float dot_expected;
    int32_t uses_neon;
    int32_t uses_accelerate;

    int32_t threads_asked;
    int32_t threads_ran;
    int64_t thread_sum;
    int64_t thread_sum_expected;

    /** The instructions that the speech engine needs. */
    int32_t has_dotprod;
    int32_t has_fp16;
} trial_engine_result;

/** Runs the checks with the given number of threads, 1 to 16. */
trial_engine_result trial_engine_run(int32_t threads);

/**
 * Writes the model of the device, such as "iPhone14,5", with its final zero.
 * Returns its length, or 0 if it is unknown or does not fit.
 */
int32_t trial_engine_machine(char *out, int32_t size);

#ifdef __cplusplus
}
#endif

#endif
