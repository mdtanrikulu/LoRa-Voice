#include "engine_log.h"

#include "loravoice_tts.h"
#include "log_state.h"

#include "ggml.h"

#include <mutex>
#include <string>
#include <vector>

namespace {

std::mutex log_mutex;
lv_log_callback log_callback = nullptr;
void * log_user_data = nullptr;

// The engine and ggml both build lines from several calls.
thread_local std::string pending;
thread_local std::string last_line;

void append(const char * text) {
    pending += text;
    size_t end;
    while ((end = pending.find('\n')) != std::string::npos) {
        std::string line = pending.substr(0, end);
        pending.erase(0, end + 1);
        if (line.empty()) continue;
        {
            std::lock_guard<std::mutex> lock(log_mutex);
            if (log_callback) log_callback(line.c_str(), log_user_data);
        }
        last_line = std::move(line);
    }
}

void ggml_log(ggml_log_level, const char * text, void *) { append(text); }

}  // namespace

int lv_engine_fprintf(std::FILE * stream, const char * format, ...) {
    va_list args;
    va_start(args, format);
    int written;
    if (stream != stderr) {
        written = std::vfprintf(stream, format, args);
    } else {
        va_list measure;
        va_copy(measure, args);
        written = std::vsnprintf(nullptr, 0, format, measure);
        va_end(measure);
        if (written >= 0) {
            std::vector<char> buffer(static_cast<size_t>(written) + 1);
            std::vsnprintf(buffer.data(), buffer.size(), format, args);
            append(buffer.data());
        }
    }
    va_end(args);
    return written;
}

namespace loravoice {

void install_log_handler() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_log_set(ggml_log, nullptr); });
}

void clear_last_log_line() { last_line.clear(); }

std::string last_log_line() { return last_line; }

}  // namespace loravoice

extern "C" void lv_tts_set_log_callback(lv_log_callback callback, void * user_data) {
    std::lock_guard<std::mutex> lock(log_mutex);
    log_callback = callback;
    log_user_data = user_data;
}
