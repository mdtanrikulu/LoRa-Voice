# 4. Share one native library between platforms

**Context.** The synthesiser's engine is C++ with an internal API that changes
between versions. Python and Android both need it.

**Options.** Run the engine's HTTP server as a separate process, convert the model
to ONNX, or wrap the engine in a library.

**Decision.** One library with a small, versioned C interface in `native/`, used
through `ctypes` and JNI. The engine is fetched at a pinned commit.

**Consequences.** Streaming, cancellation and error handling exist once and are
tested once. Python users must compile the library or get a prebuilt one. Updating
the engine means changing the pinned commit and the model files together.
