// Written by native/tools/swift_sources.py. Do not edit.
//
// Stops the build with a sentence when the sources of the engine are not there, or are of
// another commit than the one that CMakeLists.txt names.
#pragma once

#if !__has_include("../engine/generated/lv-engine-commit.h")
#error "The sources of the speech engine are missing. Run: python3 native/tools/fetch_engine.py"
#else
#include "../engine/generated/lv-engine-commit.h"
#if LV_ENGINE_COMMIT_START != 0x77a3bafd
#undef LV_ENGINE_COMMIT
#error "The sources of the speech engine are of another version. Run: python3 native/tools/fetch_engine.py"
#endif
#endif
