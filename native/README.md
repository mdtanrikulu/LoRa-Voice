# Native speech library

`libloravoice_tts` is a small C library that turns text into speech in a given
voice, and a recording into the 192 numbers that describe its voice. It wraps the
[ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) engine and runs on the CPU.
The Python package loads it with `ctypes`, the Android app through JNI, and the
iPhone app as a [Swift package](#swift-package), so all of them share one
implementation.

The whole interface is [`include/loravoice_tts.h`](include/loravoice_tts.h).

## Build

Requirements: CMake 3.22, a C++17 compiler, Git, and network access the first
time, when CMake fetches the engine at the commit pinned in
[`CMakeLists.txt`](CMakeLists.txt).

```bash
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

| Option | Default | Meaning |
|---|---|---|
| `ZONOS3_SOURCE_DIR` | empty | use an existing engine checkout instead of fetching one |
| `GGML_NATIVE` | `ON` | optimise for the CPU of the build machine; turn it off to distribute the library |
| `GGML_CPU_ARM_ARCH` | empty | ARM target, for example `armv8.2-a+dotprod+fp16` |
| `LORAVOICE_BUILD_TESTS` | `ON` at top level | build the tests |
| `LORAVOICE_BUILD_TOOLS` | `OFF` | build `shrink_model`, see [Models](#models) |

The engine's build files mention Rust. It is not needed: only the engine's HTTP
server uses it, and that is not built.

**GCC 12 on ARM** detects CPU features incorrectly and stops with
`inlining failed in call to 'always_inline'`. Name the target instead:

```bash
cmake -S native -B build -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16
```

To install the library and its header, run `cmake --install build --prefix /usr/local`.

## Swift package

Xcode does not run CMake, so the same sources are described once more in
[`Package.swift`](Package.swift), for the iPhone app
([decision 11](../docs/decisions/0011-engine-as-swift-package.md)). Its product
`LoRaVoiceSpeech` is the library for Swift: `SpeechEngine` loads the models, speaks and
makes a voice of a recording, and `Worker` is a thread with a stack that is large
enough for it.

The sources of the engine are fetched once, into `native/engine`, which git ignores:

```bash
python3 native/tools/fetch_engine.py           # from GitHub, at the commit in CMakeLists.txt; 36 MB on disk
python3 native/tools/fetch_engine.py --check   # only says whether they are there and of that commit
python3 native/tools/fetch_engine.py --from /path/to/ZONOS3-Mini   # copy them from a checkout instead
```

Without them the build stops and names this command. The package also builds without
Xcode, on a Mac or on Linux:

```bash
cd native
swift build
LORAVOICE_MODELS_DIR=/path/to/models swift test    # without the models, the tests that speak are skipped
```

| File | |
|---|---|
| `Package.swift` | the targets, with the settings of the engine's CMake files: `ggml`, `ggml-cpu`, `lmdb`, `zonos3`, the C library `LoRaVoiceTTS` and `LoRaVoiceSpeech` |
| `swift/LoRaVoiceSpeech/` | the library for Swift, and the check for a processor that the engine can run on |
| `swift/Tests/` | its tests, those of the Android binding |
| `swift/ggml/`, `swift/ggml-cpu/`, `swift/lmdb/`, `swift/zonos3/`, `swift/LoRaVoiceTTS/` | a file of one line for each source file of the engine and of `src/`, because a Swift package compiles only what is in its own directories. Written by `tools/swift_sources.py`; do not edit them |
| `tools/swift_sources.py` | lists what the engine's CMake files compile and writes the files above; `--check` says whether they are up to date |
| `tools/fetch_engine.py` | fetches the engine, applies its patches and writes the headers that its CMake would generate |

After changing the pinned commit in `CMakeLists.txt`: compare the lists in
`swift_sources.py` and the settings in `Package.swift` with the engine's CMake files, then run
`fetch_engine.py` and `swift_sources.py`.

The engine is compiled with optimisation also when the app is built for debugging,
for processors with dot-product and half-precision instructions, and with Apple's
Accelerate, whose interface sets the oldest systems to iOS 16.4 and macOS 13.3.
`SpeechEngine.isSupported` says whether the processor has the instructions; an iPhone
has them from the iPhone 11 on. It runs on the processor alone.

The package was built and tested on Debian 12 on ARM with Swift 6.4.4, where its
tests speak with the real models. Xcode has built it as a part of the iPhone app,
which was run from Xcode on a Mac. **It has not run on an iPhone**: how fast it speaks
there, and that the check of the processor is right there, is not confirmed.

Nothing in the package is compiled with hidden symbols. Xcode joins the files of each
target into one, and what one target hides is then missing in the others when the app
is linked. A build on Linux does not show this.

## Models

The library needs the files listed in [`../core/models.json`](../core/models.json).
The speech test runs when they are available and is skipped otherwise:

```bash
LORAVOICE_MODELS_DIR=/path/to/models ctest --test-dir build --output-on-failure
```

Two of these files are smaller versions of the ones Zyphra publishes: 822 MB instead of
1 115 MB. The audio codes stay the same, and so does the voice as far as we could measure;
the [evaluation](../docs/evaluation.md) has the numbers. To make them yourself, download
the originals, which `models.json` names under `made_from`, and run

```bash
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DLORAVOICE_BUILD_TOOLS=ON
cmake --build build --parallel
build/shrink_model backbone backbone-ptq.gguf backbone-ptq-out8.gguf
build/shrink_model decoder zac-keep2.gguf zac-keep2-q8.gguf
sha256sum *-out8.gguf *-q8.gguf     # the same as in models.json
```

The library reads the original files too.

## Example

```c
#include <loravoice_tts.h>
#include <stdio.h>

static int write_audio(const float * samples, size_t count, void * file) {
    return fwrite(samples, sizeof *samples, count, file) != count; /* non-zero cancels */
}

int main(void) {
    lv_tts * tts;
    if (lv_tts_open("backbone-ptq-out8.gguf", "zac-keep2-q8.gguf", 0, &tts) != LV_OK) {
        fprintf(stderr, "%s\n", lv_tts_last_error());
        return 1;
    }
    /* NULL voice: an arbitrary one. Pass 192 floats to choose a speaker. */
    lv_status status = lv_tts_synthesize(tts, "Hello there.", NULL, NULL, write_audio, stdout);
    lv_tts_close(tts);
    return status != LV_OK;
}
```

```bash
./example | ffplay -f f32le -ar 44100 -i -
```

## Behaviour worth knowing

- Audio arrives in chunks while generation is still running: about half a second
  first, then two seconds at a time.
- Text goes to the engine unchanged. The engine gives some character sequences a
  special meaning, so callers must clean text that comes from others.
- Embeddings with values beyond ±1000 are refused. Real ones stay near 1; extreme ones
  make the engine compute with NaN and read outside its buffers.
- The default number of threads leaves one core free. Threads without a core of their
  own make the engine many times slower, so use fewer on a busy machine.
- Numbers and abbreviations are not spelled out. That is up to the caller, who
  knows the language.
- The engine logs nothing unless `lv_tts_set_log_callback` is set.
- The same seed, text and voice give the same audio on the same build. Different
  CPUs or compilers may differ.
