# 11. Build the speech engine for iPhone as a Swift package

**Context.** [Decision 4](0004-one-native-library.md) gives every platform the same
library around the engine, built with CMake. The iPhone app is built with Xcode
([decision 10](0010-iphone-app-in-swift.md)), which does not run CMake and takes what
it links from Swift packages or from frameworks that somebody compiled before.

**Options.** Compile the library with CMake outside Xcode into a framework and give
that to the project: one more program to install and one more step before every
build, or a binary to publish with every change of the engine. Describe the same
sources to Xcode as a Swift package, which builds them along with the app. Or use the
speech synthesis of iOS, which cannot speak in the voice of a sender.

**Decision.** A Swift package, `native/Package.swift`. It compiles the same sources
as `CMakeLists.txt`: the engine at the commit that is pinned there, the C library of
decision 4 around it, and a small library in Swift on top, `LoRaVoiceSpeech`. The
sources of the engine are not in the repository. `native/tools/fetch_engine.py`
fetches them into `native/engine`, which git ignores, and applies the engine's own
patches, as its CMake does. A Swift package compiles only files of its own
directories, so `native/swift/` holds a file of one line for each file of the engine,
written by `native/tools/swift_sources.py`.

**Consequences.** What is compiled, and with which settings, is written down twice: in
the engine's CMake files and in `Package.swift` with `swift_sources.py`. A new commit
of the engine means going through both, and the build stops with a sentence that says
so if the sources in `native/engine` are missing or of another commit. Whoever builds
the app runs the script once. The engine is compiled with optimisation in every
configuration, since it is many times too slow without, and for processors with
dot-product and half-precision instructions, as on Android. An iPhone without them,
which is one older than the iPhone 11, shows messages as text. It runs on the
processor alone, as on Android. The interface of Apple's Accelerate that the engine
uses sets the oldest iOS to 16.4. The package builds on Linux too, where its tests
speak with the real models; what Xcode makes of it shows only on a Mac. The first
build there showed one thing: Xcode joins the files of a target into one, so that a
symbol hidden in one target is missing in another. Nothing is hidden since.
