// SPDX-License-Identifier: GPL-3.0-or-later
//
// A little of everything that the speech engine asks of a compiler: the C++
// standard library, threads, NEON, Accelerate, and a question to the system.

#include "trial_engine.h"

#include <atomic>
#include <cstddef>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

constexpr std::size_t kValues = 4096;
constexpr int64_t kSteps = 100000;

float dotPlain(const std::vector<float> &a, const std::vector<float> &b) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float dotVector(const std::vector<float> &a, const std::vector<float> &b) {
#if defined(__aarch64__)
    const float *left = a.data();
    const float *right = b.data();
    const std::size_t count = a.size();
    const std::size_t whole = count - count % 4;
    float32x4_t sum = vdupq_n_f32(0.0f);
    for (std::size_t i = 0; i < whole; i += 4) {
        sum = vfmaq_f32(sum, vld1q_f32(left + i), vld1q_f32(right + i));
    }
    float total = vaddvq_f32(sum);
    for (std::size_t i = whole; i < count; ++i) {
        total += left[i] * right[i];
    }
    return total;
#else
    return dotPlain(a, b);
#endif
}

float dotAccelerate(const std::vector<float> &a, const std::vector<float> &b) {
#if defined(__APPLE__)
    float sum = 0.0f;
    vDSP_dotpr(a.data(), 1, b.data(), 1, &sum, static_cast<vDSP_Length>(a.size()));
    return sum;
#else
    (void)a;
    (void)b;
    return 0.0f;
#endif
}

int64_t sumInThreads(int32_t threads, int32_t &ran) {
    std::atomic<int64_t> total{0};
    std::atomic<int32_t> started{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int32_t thread = 0; thread < threads; ++thread) {
        workers.emplace_back([thread, &total, &started] {
            started.fetch_add(1);
            int64_t part = 0;
            for (int64_t step = 1; step <= kSteps; ++step) {
                part += step * (thread + 1);
            }
            total.fetch_add(part);
        });
    }
    for (std::thread &worker : workers) {
        worker.join();
    }
    ran = started.load();
    return total.load();
}

int32_t flagOf(const char *name) {
#if defined(__APPLE__)
    int32_t value = 0;
    size_t size = sizeof(value);
    if (sysctlbyname(name, &value, &size, nullptr, 0) != 0) {
        return -1;
    }
    return value != 0 ? 1 : 0;
#else
    (void)name;
    return -1;
#endif
}

}  // namespace

trial_engine_result trial_engine_run(int32_t threads) {
    if (threads < 1) {
        threads = 1;
    }
    if (threads > 16) {
        threads = 16;
    }

    trial_engine_result result = {};
    result.cxx_standard = static_cast<int32_t>(__cplusplus);

    std::vector<float> a(kValues);
    std::vector<float> b(kValues);
    int64_t expected = 0;
    for (std::size_t i = 0; i < kValues; ++i) {
        const int32_t left = static_cast<int32_t>(i % 7) + 1;
        const int32_t right = static_cast<int32_t>(i % 5) + 1;
        a[i] = static_cast<float>(left);
        b[i] = static_cast<float>(right);
        expected += left * right;
    }
    result.dot_plain = dotPlain(a, b);
    result.dot_vector = dotVector(a, b);
    result.dot_accelerate = dotAccelerate(a, b);
    result.dot_expected = static_cast<float>(expected);
#if defined(__aarch64__)
    result.uses_neon = 1;
#endif
#if defined(__APPLE__)
    result.uses_accelerate = 1;
#endif

    result.threads_asked = threads;
    result.thread_sum = sumInThreads(threads, result.threads_ran);
    result.thread_sum_expected =
        (kSteps * (kSteps + 1) / 2) * (static_cast<int64_t>(threads) * (threads + 1) / 2);

    result.has_dotprod = flagOf("hw.optional.arm.FEAT_DotProd");
    result.has_fp16 = flagOf("hw.optional.arm.FEAT_FP16");
    return result;
}

int32_t trial_engine_machine(char *out, int32_t size) {
    if (out == nullptr || size < 1) {
        return 0;
    }
    out[0] = '\0';
#if defined(__APPLE__)
    size_t length = static_cast<size_t>(size);
    if (sysctlbyname("hw.machine", out, &length, nullptr, 0) != 0) {
        out[0] = '\0';
        return 0;
    }
    out[size - 1] = '\0';
    return static_cast<int32_t>(std::strlen(out));
#else
    return 0;
#endif
}
