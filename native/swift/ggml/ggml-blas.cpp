// Written by native/tools/swift_sources.py. Do not edit.
#include "../engine.h"

#if defined(LV_ENGINE_COMMIT) && defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#define ACCELERATE_LAPACK_ILP64
#define GGML_BLAS_USE_ACCELERATE
#include "../../engine/zonos3/servers/ggml/ggml/src/ggml-blas/ggml-blas.cpp"
#endif
