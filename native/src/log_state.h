#pragma once

#include <string>

namespace loravoice {

// Route ggml's own logging through the same callback. Safe to call repeatedly.
void install_log_handler();

// The last line the engine logged on this thread, used to explain failures.
void clear_last_log_line();
std::string last_log_line();

}  // namespace loravoice
