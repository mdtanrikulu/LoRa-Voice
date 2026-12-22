#!/usr/bin/env python3
"""Fetches the sources of the speech engine for the Swift package in native/.

CMake fetches the engine by itself. The Swift package cannot, so this does what CMake does:
it takes ZONOS3-Mini at the commit that CMakeLists.txt names, with ggml, applies the engine's
patches to ggml and writes the headers that the engine's CMake writes while it configures.

    python3 native/tools/fetch_engine.py              # into native/engine, from GitHub
    python3 native/tools/fetch_engine.py --from DIR   # from a checkout that is already there
    python3 native/tools/fetch_engine.py --check      # only tell whether native/engine is current

Everything lands in native/engine, which git ignores. Run it again after the commit changed.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

NATIVE = Path(__file__).resolve().parent.parent
ENGINE = NATIVE / "engine"
REPOSITORY = "https://github.com/Zyphra/ZONOS3-Mini.git"

# What the package compiles or reads, relative to the engine's repository.
SERVER = "servers/ggml"
GGML = f"{SERVER}/ggml"
REGISTRIES = "model/src/zonos3/registries"
NEEDED = [f"{SERVER}/src", f"{SERVER}/vendor", f"{SERVER}/patches", GGML, REGISTRIES, "LICENSE", "NOTICE"]

# The JSON files that the engine carries inside itself: file, symbol, header.
EMBEDDED = [
    ("languages.json", "zonos3_languages_json", "zonos3-languages-json.h"),
    ("generation.json", "zonos3_generation_json", "zonos3-generation-json.h"),
    ("short_text.json", "zonos3_short_text_json", "zonos3-short-text-json.h"),
]


def pinned_commit() -> str:
    """The commit of the engine, which CMakeLists.txt names for every build."""
    text = (NATIVE / "CMakeLists.txt").read_text(encoding="utf-8")
    match = re.search(r"set\(ZONOS3_GIT_TAG ([0-9a-f]{40})\)", text)
    if not match:
        sys.exit("native/CMakeLists.txt does not name the commit of the engine")
    return match.group(1)


def git(*arguments: str, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *arguments], cwd=cwd, check=check, text=True, capture_output=True)


def run(*arguments: str, cwd: Path | None = None) -> None:
    """Runs git and shows what it says, since a download takes a while."""
    subprocess.run(["git", *arguments], cwd=cwd, check=True)


def stamp(commit: str) -> str:
    return (
        "// Written by native/tools/fetch_engine.py: the commit of the engine in this directory.\n"
        "#pragma once\n\n"
        f'#define LV_ENGINE_COMMIT "{commit}"\n'
        f"#define LV_ENGINE_COMMIT_START 0x{commit[:8]}\n"
    )


def is_current(commit: str) -> bool:
    header = ENGINE / "generated" / "lv-engine-commit.h"
    return header.is_file() and header.read_text(encoding="utf-8") == stamp(commit)


def download(commit: str, into: Path) -> None:
    """Takes the commit from GitHub, and of it only what is needed."""
    into.mkdir(parents=True)
    run("init", "--quiet", cwd=into)
    run("remote", "add", "origin", REPOSITORY, cwd=into)
    run("sparse-checkout", "set", "--no-cone", *[f"/{path}" for path in NEEDED], cwd=into)
    run("fetch", "--depth", "1", "--filter=blob:none", "origin", commit, cwd=into)
    run("checkout", "--quiet", "FETCH_HEAD", cwd=into)
    run("submodule", "update", "--init", "--depth", "1", GGML, cwd=into)


def copy(source: Path, commit: str, into: Path) -> None:
    """Takes what is needed from a checkout that is already on this computer."""
    head = git("rev-parse", "HEAD", cwd=source, check=False)
    if head.returncode != 0:
        sys.exit(f"{source} is not a checkout of the engine")
    if head.stdout.strip() != commit:
        sys.exit(f"{source} is at {head.stdout.strip()}, and the engine has to be at {commit}")
    for path in NEEDED:
        origin = source / path
        if not origin.exists():
            sys.exit(f"{origin} is missing")
        target = into / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if origin.is_dir():
            shutil.copytree(origin, target, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        else:
            shutil.copy2(origin, target)


def patch_ggml(checkout: Path) -> None:
    """Applies the engine's own changes to ggml, as its CMakeLists.txt does. Applied ones are left alone."""
    ggml = checkout / GGML
    for patch in sorted((checkout / SERVER / "patches").glob("*.patch")):
        # Without a repository of its own, git would look for one further up and find this project.
        if git("apply", "--reverse", "--check", str(patch), cwd=ggml, check=False).returncode == 0:
            continue
        applied = git("apply", str(patch), cwd=ggml, check=False)
        if applied.returncode != 0:
            sys.exit(f"the patch {patch.name} does not apply to ggml:\n{applied.stderr}")


def embedded(checkout: Path, name: str, symbol: str) -> str:
    """One JSON file as a header, from the engine's own template."""
    source = f"{REGISTRIES}/{name}"
    data = (checkout / source).read_bytes()
    template = (checkout / SERVER / "src" / "embed-json.h.in").read_text(encoding="utf-8")
    values = {
        "ZONOS3_EMBED_SOURCE": source,
        "ZONOS3_EMBED_SYMBOL": symbol,
        "ZONOS3_EMBED_BYTES": "".join(f"0x{byte:02x}," for byte in data),
        "ZONOS3_EMBED_LEN": str(len(data)),
    }
    return re.sub(r"@(\w+)@", lambda match: values[match.group(1)], template)


def ggml_version(checkout: Path) -> str:
    text = (checkout / GGML / "CMakeLists.txt").read_text(encoding="utf-8")
    parts = [re.search(rf"set\(GGML_VERSION_{part} (\d+)\)", text) for part in ("MAJOR", "MINOR", "PATCH")]
    if not all(parts):
        sys.exit("ggml does not tell its version where it used to")
    version = ".".join(part.group(1) for part in parts if part)
    template = (checkout / GGML / "src" / "ggml-version.h.in").read_text(encoding="utf-8")
    values = {"GGML_VERSION": version, "GGML_BUILD_COMMIT": "patched"}
    return re.sub(r"@(\w+)@", lambda match: values[match.group(1)], template)


def generate(checkout: Path, into: Path, commit: str) -> None:
    into.mkdir(parents=True)
    for name, symbol, header in EMBEDDED:
        (into / header).write_text(embedded(checkout, name, symbol), encoding="utf-8")
    (into / "ggml-version.h").write_text(ggml_version(checkout), encoding="utf-8")
    # Last of all, so that an engine with this file is a complete one.
    (into / "lv-engine-commit.h").write_text(stamp(commit), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--from", dest="source", type=Path, help="a checkout of the engine to copy from")
    parser.add_argument("--check", action="store_true", help="only tell whether native/engine is current")
    arguments = parser.parse_args()

    commit = pinned_commit()
    if arguments.check:
        if not is_current(commit):
            sys.exit(f"native/engine does not hold the engine at {commit}: run native/tools/fetch_engine.py")
        print(f"native/engine holds the engine at {commit}")
        return
    if is_current(commit):
        print(f"native/engine already holds the engine at {commit}")
        return

    # Built beside its place and moved there when complete, so that half an engine is never found.
    work = NATIVE / "engine.part"
    if work.exists():
        shutil.rmtree(work)
    checkout = work / "zonos3"
    try:
        if arguments.source:
            checkout.mkdir(parents=True)
            copy(arguments.source.resolve(), commit, checkout)
            if not (checkout / GGML / ".git").exists():
                # The patches are applied with git, which needs a repository to stay inside of.
                git("init", "--quiet", cwd=checkout / GGML)
        else:
            download(commit, checkout)
        patch_ggml(checkout)
        generate(checkout, work / "generated", commit)
    except subprocess.CalledProcessError as error:
        sys.exit(f"git failed: {' '.join(error.cmd)}")
    if ENGINE.exists():
        shutil.rmtree(ENGINE)
    work.rename(ENGINE)
    print(f"native/engine holds the engine at {commit}")


if __name__ == "__main__":
    main()
