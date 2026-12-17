// Redirects the engine's diagnostics, which it writes with fprintf(stderr, ...).
//
// CMake force-includes this header into the engine's own sources, so a library
// user decides where messages go instead of finding them on stderr (or, on
// Android, losing them).
#pragma once

#include <cstdarg>
#include <cstdio>

#if defined(__GNUC__)
#  define LV_PRINTF_LIKE(format_index, args_index) __attribute__((format(printf, format_index, args_index)))
#else
#  define LV_PRINTF_LIKE(format_index, args_index)
#endif

int lv_engine_fprintf(std::FILE * stream, const char * format, ...) LV_PRINTF_LIKE(2, 3);

#ifdef LV_REDIRECT_ENGINE_LOG
#  define fprintf lv_engine_fprintf
#endif
