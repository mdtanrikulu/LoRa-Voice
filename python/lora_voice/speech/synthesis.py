"""Speech synthesis through the native library, see ``native/include/loravoice_tts.h``."""

from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import logging
import os
import queue
import sys
import threading
from collections.abc import Callable, Generator, Iterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from ..audio import Recording, Samples
from ..errors import (
    ModelError,
    NativeLibraryError,
    SynthesisCancelledError,
    SynthesisError,
)

logger = logging.getLogger(__name__)

LIBRARY_VARIABLE: Final = "LORAVOICE_TTS_LIBRARY"
ABI_VERSION: Final = 1
SAMPLE_RATE: Final = 44_100
SPEAKER_DIMENSION: Final = 192
MAX_SECONDS: Final = 120
"""Upper bound on the audio of one message, and the most the library allows.

200 bytes of prose take about 15 seconds, but 200 digits that are read out one by one
take more than a minute.
"""

_OK, _ERR_ARGUMENT, _ERR_MODEL, _ERR_ENGINE, _ERR_CANCELLED = range(5)

_float_p = ctypes.POINTER(ctypes.c_float)
_AudioCallback = ctypes.CFUNCTYPE(ctypes.c_int, _float_p, ctypes.c_size_t, ctypes.c_void_p)
_LogCallback = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_void_p)


class Voice(Protocol):
    """Anything that can speak text, such as :class:`SpeechEngine`."""

    sample_rate: int

    def stream(
        self,
        text: str,
        embedding: Sequence[float],
        *,
        cancel: threading.Event | None = None,
    ) -> Generator[Samples, None, None]:
        """Yield audio as it is generated.

        Setting ``cancel`` from any thread ends this early with
        :class:`~lora_voice.errors.SynthesisCancelledError`.
        """
        ...


class _SynthesisParams(ctypes.Structure):
    _fields_ = (("seed", ctypes.c_uint32), ("max_seconds", ctypes.c_int32))


def _log_line(line: bytes | None, _user_data: int | None) -> None:
    if line:
        logger.debug("engine: %s", line.decode("utf-8", "replace"))


# The library keeps a pointer to this, so it must never be collected.
_log_callback = _LogCallback(_log_line)


def _candidates() -> Iterator[str]:
    """Places to look for the library, in order."""
    if configured := os.environ.get(LIBRARY_VARIABLE):
        yield configured
        return
    name = {"win32": "loravoice_tts.dll", "darwin": "libloravoice_tts.dylib"}.get(
        sys.platform, "libloravoice_tts.so"
    )
    bundled = Path(__file__).resolve().parent.parent / name
    if bundled.exists():
        yield str(bundled)
    if found := ctypes.util.find_library("loravoice_tts"):
        yield found
    yield name


@lru_cache(maxsize=1)
def load_library() -> ctypes.CDLL:
    """Find and load the native library once per process.

    Looks at the file named by ``LORAVOICE_TTS_LIBRARY`` if that is set, else next
    to this package, else in the system's library directories.
    """
    failure: OSError | None = None
    for candidate in _candidates():
        try:
            library = ctypes.CDLL(candidate)
        except OSError as error:
            failure = error
            continue
        return _bind(library, candidate)
    raise NativeLibraryError(
        f"cannot load the native speech library: {failure}",
        f"Build it as described in native/README.md and set {LIBRARY_VARIABLE} to the file.",
    )


def _bind(library: ctypes.CDLL, path: str) -> ctypes.CDLL:
    """Declare the functions and check that they match this package."""
    try:
        library.lv_tts_abi_version.argtypes = ()
        library.lv_tts_abi_version.restype = ctypes.c_int
        version = library.lv_tts_abi_version()
        if version != ABI_VERSION:
            raise NativeLibraryError(
                f"{path} has ABI version {version}, this package needs {ABI_VERSION}",
                "Rebuild the library from the same release as this package.",
            )
        signatures: dict[str, tuple[Any, tuple[Any, ...]]] = {
            "lv_tts_last_error": (ctypes.c_char_p, ()),
            "lv_tts_set_log_callback": (None, (_LogCallback, ctypes.c_void_p)),
            "lv_tts_open": (
                ctypes.c_int,
                (
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_void_p),
                ),
            ),
            "lv_tts_close": (None, (ctypes.c_void_p,)),
            "lv_tts_embed_speaker": (
                ctypes.c_int,
                (ctypes.c_char_p, _float_p, ctypes.c_size_t, ctypes.c_int32, _float_p),
            ),
            "lv_tts_synthesize": (
                ctypes.c_int,
                (
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    _float_p,
                    ctypes.POINTER(_SynthesisParams),
                    _AudioCallback,
                    ctypes.c_void_p,
                ),
            ),
        }
        for name, (restype, argtypes) in signatures.items():
            function = getattr(library, name)
            function.restype = restype
            function.argtypes = argtypes
    except AttributeError as error:
        raise NativeLibraryError(
            f"{path} is not a compatible speech library: {error}",
            "Rebuild the library from the same release as this package.",
        ) from error

    library.lv_tts_set_log_callback(_log_callback, None)
    # The engine may log from its own threads, which must not enter an
    # interpreter that is shutting down.
    atexit.register(library.lv_tts_set_log_callback, _LogCallback(0), None)
    return library


def _check(library: ctypes.CDLL, status: int) -> None:
    """Raise the exception for a failed call. Must run on the calling thread."""
    if status == _OK:
        return
    message = (library.lv_tts_last_error() or b"").decode("utf-8", "replace")
    if status == _ERR_MODEL:
        raise ModelError(message, "Run 'lora-voice models verify'.")
    if status == _ERR_CANCELLED:
        raise SynthesisCancelledError(message)
    raise SynthesisError(message or f"the speech engine failed with status {status}")


def _embedding_array(embedding: Sequence[float]) -> ctypes.Array[ctypes.c_float]:
    if len(embedding) != SPEAKER_DIMENSION:
        raise ValueError(f"an embedding has {SPEAKER_DIMENSION} values, got {len(embedding)}")
    return (ctypes.c_float * SPEAKER_DIMENSION)(*embedding)


def embed_speaker(encoder: Path, recording: Recording) -> tuple[float, ...]:
    """Compute the embedding of a recording, ready for ``VoiceProfile.from_embedding``."""
    library = load_library()
    samples = np.ascontiguousarray(recording.samples, dtype=np.float32)
    output = (ctypes.c_float * SPEAKER_DIMENSION)()
    _check(
        library,
        library.lv_tts_embed_speaker(
            os.fsencode(encoder),
            samples.ctypes.data_as(_float_p),
            len(samples),
            recording.sample_rate,
            output,
        ),
    )
    return tuple(output)


class SpeechEngine:
    """A loaded voice model.

    Loading takes a moment and about 1.5 GB of memory, so keep one instance. It may
    be shared between threads; synthesis calls run one after the other.
    """

    sample_rate = SAMPLE_RATE

    def __init__(self, backbone: Path, decoder: Path, *, threads: int = 0) -> None:
        """Load the model. ``threads`` of 0 lets the engine choose."""
        self._library = load_library()
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._handle: ctypes.c_void_p | None = None
        handle = ctypes.c_void_p()
        _check(
            self._library,
            self._library.lv_tts_open(
                os.fsencode(backbone), os.fsencode(decoder), threads, ctypes.byref(handle)
            ),
        )
        self._handle = handle

    def synthesise(
        self,
        text: str,
        embedding: Sequence[float],
        on_audio: Callable[[Samples], None],
        *,
        seed: int = 0,
        max_seconds: int = MAX_SECONDS,
        cancel: threading.Event | None = None,
    ) -> None:
        """Speak ``text`` and pass the audio to ``on_audio`` while it is generated.

        Returns when everything has been generated. Setting ``cancel`` stops
        early with :class:`~lora_voice.errors.SynthesisCancelledError`. An exception
        from ``on_audio`` stops synthesis and is raised again here.
        """
        if "\0" in text:
            raise ValueError("text contains a null character")
        failure: BaseException | None = None

        def receive(samples: Any, count: int, _user_data: int | None) -> int:
            nonlocal failure
            if self._closing.is_set() or (cancel is not None and cancel.is_set()):
                return 1
            try:
                # The engine reuses the buffer after the call.
                on_audio(np.ctypeslib.as_array(samples, (count,)).copy())
            except BaseException as error:
                # An exception cannot travel through the native frames.
                failure = error
                return 1
            return 0

        callback = _AudioCallback(receive)
        voice = _embedding_array(embedding)
        params = _SynthesisParams(seed, max_seconds)
        with self._lock:
            if self._handle is None:
                raise SynthesisError("the speech engine is closed")
            status = self._library.lv_tts_synthesize(
                self._handle, text.encode(), voice, ctypes.byref(params), callback, None
            )
            if failure is not None:
                raise failure
            _check(self._library, status)

    def stream(
        self,
        text: str,
        embedding: Sequence[float],
        *,
        seed: int = 0,
        max_seconds: int = MAX_SECONDS,
        cancel: threading.Event | None = None,
    ) -> Generator[Samples, None, None]:
        """Like :meth:`synthesise`, but as an iterator.

        Generation runs ahead on its own thread, so slow consumers such as a sound
        card do not hold it up. Closing the iterator or setting ``cancel`` ends it,
        though only when the engine delivers its next piece of audio.
        """
        chunks: queue.SimpleQueue[Samples | BaseException | None] = queue.SimpleQueue()
        closed = threading.Event()

        def receive(samples: Samples) -> None:
            if cancel is not None and cancel.is_set():
                raise SynthesisCancelledError("cancelled")
            chunks.put(samples)

        def generate() -> None:
            try:
                self.synthesise(
                    text,
                    embedding,
                    receive,
                    seed=seed,
                    max_seconds=max_seconds,
                    cancel=closed,
                )
            except BaseException as error:
                chunks.put(error)
            else:
                chunks.put(None)

        thread = threading.Thread(target=generate, name="lora-voice-synthesis", daemon=True)
        thread.start()
        try:
            while (item := chunks.get()) is not None:
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            closed.set()
            thread.join()

    def close(self) -> None:
        """Cancel synthesis that is in progress and free the model."""
        self._closing.set()
        with self._lock:
            if self._handle is not None:
                self._library.lv_tts_close(self._handle)
                self._handle = None

    def __enter__(self) -> SpeechEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
