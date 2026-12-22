#!/usr/bin/env python3
"""Writes the source files of the Swift package in native/, one for every file of the engine.

The Swift package manager compiles only what lies inside a package, and the engine is fetched,
not kept. So the package has a file of its own for every source file of the engine that
CMake compiles, and that file includes the real one. This writes those files into native/swift.

    python3 native/tools/swift_sources.py           # write them
    python3 native/tools/swift_sources.py --check   # only tell whether they are current

Run it after the commit of the engine changed, with the lists below brought in line with
servers/ggml/CMakeLists.txt and ggml/src/CMakeLists.txt of the new commit.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fetch_engine import NATIVE, pinned_commit

SWIFT = NATIVE / "swift"
# From a file in native/swift/<target>/.
ENGINE = "../../engine/zonos3/servers/ggml"

GGML = [
    # ggml-base
    "ggml.c",
    "ggml.cpp",
    "ggml-alloc.c",
    "ggml-backend.cpp",
    "ggml-backend-meta.cpp",
    "ggml-opt.cpp",
    "ggml-threading.cpp",
    "ggml-quants.c",
    "gguf.cpp",
    # ggml
    "ggml-backend-dl.cpp",
    "ggml-backend-reg.cpp",
]

GGML_CPU = [
    "ggml-cpu.c",
    "ggml-cpu.cpp",
    "repack.cpp",
    "hbm.cpp",
    "quants.c",
    "traits.cpp",
    "amx/amx.cpp",
    "amx/mmq.cpp",
    "tiled/tiled.cpp",
    "tiled/tiled-kernel.cpp",
    "binary-ops.cpp",
    "unary-ops.cpp",
    "vec.cpp",
    "ops.cpp",
    "arch/arm/quants.c",
    "arch/arm/repack.cpp",
    "arch/x86/quants.c",
    "arch/x86/repack.cpp",
]

LMDB = ["mdb.c", "midl.c"]

# zonos3-text, which keeps its own output.
ZONOS3_PLAIN = ["zonos3-text.cpp"]

# zonos3 and zonos3-audio, whose diagnostics go where lv_tts_set_log_callback() says.
ZONOS3 = [
    "zonos3.cpp",
    "zonos3-graph.cpp",
    "zonos3-sampler.cpp",
    "zonos3-prompt.cpp",
    "zonos3-tokenizer.cpp",
    "zonos3-steer.cpp",
    "zonos3-languages.cpp",
    "zonos3-generation.cpp",
    "zonos3-phonemes.cpp",
    "zonos3-laci.cpp",
    "zonos3-span-follow.cpp",
    "zonos3-short-text.cpp",
    "zonos3-accent.cpp",
    "zonos3-edit.cpp",
    "zac.cpp",
    "zac-encoder.cpp",
    "ssl-encoder.cpp",
    "spk-encoder.cpp",
    "audio-decode.cpp",
    "wav.cpp",
]

# The condition under which a file is compiled at all. CMake chooses these files by processor and system.
ONLY = {
    "arch/arm/": "defined(__aarch64__)",
    "arch/x86/": "defined(__x86_64__)",
    "ggml-blas/": "defined(__APPLE__)",
}

HEAD = "// Written by native/tools/swift_sources.py. Do not edit.\n"


def source(include: str, before: list[str] | None = None) -> str:
    """A file that compiles one file of the engine, or of this library."""
    condition = next((value for key, value in ONLY.items() if key in include), None)
    lines = [HEAD.rstrip("\n"), '#include "../engine.h"', ""]
    lines.append(f"#if defined(LV_ENGINE_COMMIT) && {condition}" if condition else "#ifdef LV_ENGINE_COMMIT")
    lines += before or []
    lines += [f'#include "{include}"', "#endif", ""]
    return "\n".join(lines)


def name(path: str) -> str:
    return path.replace("/", "-")


def files() -> dict[str, str]:
    """Every file of native/swift that this writes, with its content."""
    commit = pinned_commit()
    result = {
        "engine.h": (
            HEAD + "//\n"
            "// Stops the build with a sentence when the sources of the engine are not there, or are of\n"
            "// another commit than the one that CMakeLists.txt names.\n"
            "#pragma once\n\n"
            '#if !__has_include("../engine/generated/lv-engine-commit.h")\n'
            '#error "The sources of the speech engine are missing. Run: python3 native/tools/fetch_engine.py"\n'
            "#else\n"
            '#include "../engine/generated/lv-engine-commit.h"\n'
            f"#if LV_ENGINE_COMMIT_START != 0x{commit[:8]}\n"
            "#undef LV_ENGINE_COMMIT\n"
            '#error "The sources of the speech engine are of another version. '
            'Run: python3 native/tools/fetch_engine.py"\n'
            "#endif\n"
            "#endif\n"
        )
    }
    for path in GGML:
        result[f"ggml/{name(path)}"] = source(f"{ENGINE}/ggml/src/{path}")
    # The backend that hands large products of matrices to Accelerate, which ggml builds on Apple's systems.
    result["ggml/ggml-blas.cpp"] = source(
        f"{ENGINE}/ggml/src/ggml-blas/ggml-blas.cpp",
        ["#define ACCELERATE_NEW_LAPACK", "#define ACCELERATE_LAPACK_ILP64", "#define GGML_BLAS_USE_ACCELERATE"],
    )
    for path in GGML_CPU:
        result[f"ggml-cpu/{name(path)}"] = source(f"{ENGINE}/ggml/src/ggml-cpu/{path}")
    for path in LMDB:
        # CMake compiles these without warnings: they are not the engine's own.
        result[f"lmdb/{path}"] = source(
            f"{ENGINE}/vendor/lmdb/{path}", ['#pragma clang diagnostic ignored "-Weverything"']
        )
    for path in ZONOS3_PLAIN:
        result[f"zonos3/{path}"] = source(f"{ENGINE}/src/{path}")
    for path in ZONOS3:
        # CMake includes this header from the command line.
        result[f"zonos3/{path}"] = source(f"{ENGINE}/src/{path}", ['#include "../../src/engine_log.h"'])
    for target in ("ggml", "ggml-cpu", "lmdb", "zonos3"):
        # The Swift package manager wants a directory of headers for every target in C.
        result[f"{target}/include/{target}-none.h"] = (
            HEAD + "//\n"
            "// Nothing includes this. The headers of this target are those of the engine, which the targets that\n"
            "// need them find by themselves.\n"
        )
    for path in ("loravoice_tts.cpp", "engine_log.cpp"):
        result[f"LoRaVoiceTTS/{path}"] = source(f"../../src/{path}")
    result["LoRaVoiceTTS/include/LoRaVoiceTTS.h"] = (
        HEAD + "//\n"
        "// The header of the library, where the Swift package manager looks for it.\n"
        '#include "../../../include/loravoice_tts.h"\n'
    )
    return result


def main() -> None:
    wanted = files()
    generated = {"engine.h"} | {path for path in wanted if "/" in path}
    present = {
        str(path.relative_to(SWIFT))
        for path in SWIFT.rglob("*")
        if path.is_file() and path.suffix in {".c", ".cpp", ".h"}
    }
    stale = sorted(path for path in wanted if path not in present or (SWIFT / path).read_text() != wanted[path])
    surplus = sorted(present - generated)
    if "--check" in sys.argv[1:]:
        if stale or surplus:
            sys.exit(f"native/swift is not current: {', '.join(stale + surplus)}")
        print(f"native/swift is current ({len(wanted)} files)")
        return
    for path in surplus:
        (SWIFT / path).unlink()
    for path, content in wanted.items():
        target = SWIFT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    print(f"wrote {len(wanted)} files to native/swift")


if __name__ == "__main__":
    main()
