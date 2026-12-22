// swift-tools-version: 5.9
import PackageDescription

// The library of CMakeLists.txt once more, for Xcode, which does not run CMake: the engine, the C library around
// it, and that library for Swift. The sources of the engine are not kept here. native/tools/fetch_engine.py
// fetches them into native/engine, and every file in swift/ggml, swift/ggml-cpu, swift/lmdb and swift/zonos3
// includes one of them. What is compiled, and with which settings, follows the engine's CMakeLists.txt; see
// native/tools/swift_sources.py.

/// From the directory of a target to the engine.
let engine = "../../engine/zonos3/servers/ggml"
let generated = "../../engine/generated"

let apple: [Platform] = [.iOS, .macOS]

/// The engine is far too slow without optimisation, so it is compiled with it in every configuration, also
/// when Xcode builds the app for debugging.
let fast: [CSetting] = [.unsafeFlags(["-O3"]), .define("NDEBUG")]
let fastCXX: [CXXSetting] = [.unsafeFlags(["-O3"]), .define("NDEBUG")]

/// What ggml's CMakeLists.txt defines for every file of ggml.
let ggmlC: [CSetting] = fast + [
    .define("GGML_SCHED_MAX_COPIES", to: "4"),
    .define("_XOPEN_SOURCE", to: "600"),
    .define("_GNU_SOURCE", .when(platforms: [.linux, .android])),
    .define("_DARWIN_C_SOURCE", .when(platforms: apple)),
    .headerSearchPath("\(engine)/ggml/include"),
    .headerSearchPath("\(engine)/ggml/src"),
    .headerSearchPath(generated),
]
let ggmlCXX: [CXXSetting] = fastCXX + [
    .define("GGML_SCHED_MAX_COPIES", to: "4"),
    .define("_XOPEN_SOURCE", to: "600"),
    .define("_GNU_SOURCE", .when(platforms: [.linux, .android])),
    .define("_DARWIN_C_SOURCE", .when(platforms: apple)),
    .headerSearchPath("\(engine)/ggml/include"),
    .headerSearchPath("\(engine)/ggml/src"),
    .headerSearchPath(generated),
]

/// Dot-product and half-precision instructions roughly double the speed of the engine, as on Android, and
/// `LoRaVoiceSpeech` refuses to load the engine on a processor without them. They are named this way, and not
/// with -march, because a compiler for another processor ignores these and stops at that.
let instructions = ["-Xclang", "-target-feature", "-Xclang", "+dotprod", "-Xclang", "-target-feature", "-Xclang", "+fullfp16"]

let accelerate: [LinkerSetting] = [.linkedFramework("Accelerate", .when(platforms: apple))]

let package = Package(
    name: "LoRaVoiceEngine",
    // The interface of Accelerate that the engine is written for, ACCELERATE_NEW_LAPACK, is in iOS from 16.4
    // and in macOS from 13.3.
    platforms: [.iOS("16.4"), .macOS("13.3")],
    products: [
        .library(name: "LoRaVoiceSpeech", targets: ["LoRaVoiceSpeech"]),
    ],
    targets: [
        .target(
            name: "ggml",
            path: "swift/ggml",
            cSettings: ggmlC + [
                .define("GGML_USE_CPU"),
                .define("GGML_USE_BLAS", .when(platforms: apple)),
            ],
            cxxSettings: ggmlCXX + [
                .define("GGML_USE_CPU"),
                .define("GGML_USE_BLAS", .when(platforms: apple)),
            ],
            linkerSettings: accelerate
        ),
        .target(
            name: "ggml-cpu",
            dependencies: ["ggml"],
            path: "swift/ggml-cpu",
            cSettings: ggmlC + [
                .define("GGML_USE_CPU_REPACK"),
                .define("GGML_USE_ACCELERATE", .when(platforms: apple)),
                .define("ACCELERATE_NEW_LAPACK", .when(platforms: apple)),
                .define("ACCELERATE_LAPACK_ILP64", .when(platforms: apple)),
                .headerSearchPath("\(engine)/ggml/src/ggml-cpu"),
                .unsafeFlags(instructions),
            ],
            cxxSettings: ggmlCXX + [
                .define("GGML_USE_CPU_REPACK"),
                .define("GGML_USE_ACCELERATE", .when(platforms: apple)),
                .define("ACCELERATE_NEW_LAPACK", .when(platforms: apple)),
                .define("ACCELERATE_LAPACK_ILP64", .when(platforms: apple)),
                .headerSearchPath("\(engine)/ggml/src/ggml-cpu"),
                .unsafeFlags(instructions),
            ],
            linkerSettings: accelerate
        ),
        .target(
            name: "lmdb",
            path: "swift/lmdb",
            cSettings: fast + [.headerSearchPath("\(engine)/vendor/lmdb")]
        ),
        .target(
            name: "zonos3",
            dependencies: ["ggml", "ggml-cpu", "lmdb"],
            path: "swift/zonos3",
            cxxSettings: fastCXX + [
                .define("GGML_USE_CPU"),
                .define("LV_REDIRECT_ENGINE_LOG"),
                .headerSearchPath("\(engine)/src"),
                .headerSearchPath("\(engine)/ggml/include"),
                .headerSearchPath("\(engine)/vendor"),
                .headerSearchPath("\(engine)/vendor/lmdb"),
                .headerSearchPath(generated),
            ],
            linkerSettings: accelerate
        ),
        .target(
            name: "LoRaVoiceTTS",
            dependencies: ["zonos3"],
            path: "swift/LoRaVoiceTTS",
            cxxSettings: fastCXX + [
                .define("GGML_USE_CPU"),
                .headerSearchPath("../../include"),
                .headerSearchPath("\(engine)/src"),
                .headerSearchPath("\(engine)/ggml/include"),
                .headerSearchPath("\(engine)/vendor/lmdb"),
                // Nothing is hidden here, unlike in the library that CMake builds: the engine writes its
                // messages through a function of this target, and Xcode joins the files of a target into one,
                // from which nothing that is hidden can be used by another.
            ]
        ),
        .target(
            name: "LoRaVoiceSpeech",
            dependencies: ["LoRaVoiceTTS"],
            path: "swift/LoRaVoiceSpeech"
        ),
        .testTarget(
            name: "LoRaVoiceSpeechTests",
            dependencies: ["LoRaVoiceSpeech"],
            path: "swift/Tests"
        ),
    ],
    cLanguageStandard: .gnu11,
    cxxLanguageStandard: .cxx17
)
