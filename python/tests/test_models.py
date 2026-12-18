"""The model manager against an HTTP server on this machine."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

import pytest
from conftest import load_core

from lora_voice import models
from lora_voice.errors import ModelError
from lora_voice.models import ModelFile, ModelStore, VoiceModel, default_model, registry

CONTENT = bytes(range(256)) * 10_000


class Server(ThreadingHTTPServer):
    """Serves CONTENT, with faults on request."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.ranges: list[str | None] = []
        self.cut_after: list[int] = []
        """Bytes to send before dropping the connection, one entry per request."""
        self.status: int | None = None
        self.supports_ranges = True
        self.content = CONTENT

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/model"


class Handler(BaseHTTPRequestHandler):
    server: Server

    def do_GET(self) -> None:
        server = self.server
        header = self.headers.get("Range")
        server.ranges.append(header)
        if server.status:
            self.send_error(server.status)
            return
        start = 0
        if header and server.supports_ranges:
            start = int(header.removeprefix("bytes=").removesuffix("-"))
            self.send_response(206)
            self.send_header(
                "Content-Range", f"bytes {start}-{len(server.content) - 1}/{len(server.content)}"
            )
        else:
            self.send_response(200)
        body = server.content[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[: server.cut_after.pop(0)] if server.cut_after else body)

    def log_message(self, *_: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[Server]:
    with Server() as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models.time, "sleep", lambda seconds: None)


@pytest.fixture
def store(server: Server, tmp_path: Path) -> ModelStore:
    file = ModelFile(
        "backbone", "model.gguf", server.url, len(CONTENT), hashlib.sha256(CONTENT).hexdigest()
    )
    model: VoiceModel = replace(default_model(), files=(file,))
    return ModelStore(tmp_path / "models", model)


def files(store: ModelStore) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in store.directory.iterdir()}


def test_bundled_registry_is_the_one_of_the_protocol() -> None:
    bundled = resources.files("lora_voice").joinpath("data/models.json").read_text("utf-8")
    assert json.loads(bundled) == load_core("models.json")


def test_registry() -> None:
    model = default_model()
    assert registry() == {1: model}
    assert model.neutral_voice.model_id == model.id
    assert {file.role for file in model.files} == {"backbone", "decoder", "speaker-encoder"}
    assert all(file.url.startswith("https://") for file in model.files)


def test_download_reports_progress_and_is_not_repeated(store: ModelStore, server: Server) -> None:
    seen: list[tuple[str, int, int]] = []
    assert [file.name for file in store.missing_files()] == ["model.gguf"]
    with pytest.raises(ModelError, match="is not installed"):
        store.path("backbone")
    store.download(lambda *progress: seen.append(progress))
    assert files(store) == {"model.gguf": CONTENT}
    assert seen[-1] == ("model.gguf", len(CONTENT), len(CONTENT))
    assert store.path("backbone").name == "model.gguf"
    assert store.damaged_files() == []
    store.download()
    assert len(server.ranges) == 1


def test_interrupted_download_continues(store: ModelStore, server: Server) -> None:
    server.cut_after = [1_000_000, 500_000]
    store.download()
    assert files(store) == {"model.gguf": CONTENT}
    assert server.ranges == [None, "bytes=1000000-", "bytes=1500000-"]


def test_partial_file_of_an_earlier_run_is_used(store: ModelStore, server: Server) -> None:
    store.directory.mkdir()
    (store.directory / "model.gguf.part").write_bytes(CONTENT[:12345])
    store.download()
    assert files(store) == {"model.gguf": CONTENT}
    assert server.ranges == ["bytes=12345-"]


def test_complete_partial_file_needs_no_request(store: ModelStore, server: Server) -> None:
    store.directory.mkdir()
    (store.directory / "model.gguf.part").write_bytes(CONTENT)
    store.download()
    assert files(store) == {"model.gguf": CONTENT}
    assert server.ranges == []


def test_server_without_ranges_sends_everything_again(store: ModelStore, server: Server) -> None:
    server.supports_ranges = False
    server.cut_after = [1_000_000]
    store.download()
    assert files(store) == {"model.gguf": CONTENT}


def test_partial_file_that_is_too_long_is_discarded(store: ModelStore) -> None:
    store.directory.mkdir()
    (store.directory / "model.gguf.part").write_bytes(CONTENT + b"more")
    store.download()
    assert files(store) == {"model.gguf": CONTENT}


def test_damaged_download_is_deleted_and_never_installed(store: ModelStore, server: Server) -> None:
    server.content = CONTENT[:-1] + b"X"
    with pytest.raises(ModelError, match="was damaged"):
        store.download()
    assert files(store) == {}


def test_lasting_failure_keeps_what_was_received(store: ModelStore, server: Server) -> None:
    server.cut_after = [1000, 0, 0, 0]
    with pytest.raises(ModelError, match=r"cannot download model\.gguf") as caught:
        store.download()
    assert caught.value.hint
    assert files(store) == {"model.gguf.part": CONTENT[:1000]}


def test_missing_page_is_not_tried_again(store: ModelStore, server: Server) -> None:
    server.status = 404
    with pytest.raises(ModelError, match="404"):
        store.download()
    assert len(server.ranges) == 1


def test_server_errors_are_tried_again(store: ModelStore, server: Server) -> None:
    server.status = 503
    with pytest.raises(ModelError, match="503"):
        store.download()
    assert len(server.ranges) == 4


def test_damaged_file_is_found_and_replaced(store: ModelStore) -> None:
    store.download()
    (store.directory / "model.gguf").write_bytes(CONTENT[:-1] + b"X")
    assert store.missing_files() == []
    assert [file.name for file in store.damaged_files()] == ["model.gguf"]
    store.download()
    assert files(store) == {"model.gguf": CONTENT}


def test_incomplete_file_is_explained(store: ModelStore) -> None:
    store.directory.mkdir()
    (store.directory / "model.gguf").write_bytes(b"x")
    with pytest.raises(ModelError, match="is incomplete") as caught:
        store.path("backbone")
    assert caught.value.hint == "Run 'lora-voice models download'."


def test_full_disk_is_noticed_before_the_download(
    store: ModelStore, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = type("Usage", (), {"free": 1000})
    monkeypatch.setattr(models.shutil, "disk_usage", lambda path: usage)
    with pytest.raises(ModelError, match="not enough space"):
        store.download()
    assert server.ranges == []


def test_unusable_directory_is_explained(store: ModelStore) -> None:
    store.directory.write_text("a file is in the way")
    with pytest.raises(ModelError, match="cannot store models"):
        store.download()
