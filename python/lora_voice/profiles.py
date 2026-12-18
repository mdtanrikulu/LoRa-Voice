"""The local user's own voice profile on disk.

Only the 208-byte packet is stored, never the recording it was made from.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from .errors import ProfileError
from .protocol import VoiceProfile, parse_packet


def load_profile(path: Path) -> VoiceProfile | None:
    """Read a profile, or return ``None`` if there is no such file."""
    try:
        packet = parse_packet(path.read_bytes())
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ProfileError(f"cannot read {path}: {error.strerror or error}") from error
    if not isinstance(packet, VoiceProfile):
        raise ProfileError(
            f"{path} is not a valid voice profile",
            "Delete it with 'lora-voice voice delete' and record your voice again.",
        )
    return packet


def save_profile(path: Path, profile: VoiceProfile) -> None:
    """Replace the profile. Only the current user can read the file."""
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # mkstemp creates the file with mode 0600 before anything is in it.
        descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as file:
                file.write(profile.encode())
            temporary.replace(path)
        except BaseException:
            temporary.unlink()
            raise
    except OSError as error:
        raise ProfileError(f"cannot write {path}: {error.strerror or error}") from error


def delete_profile(path: Path) -> bool:
    """Delete the profile. Returns whether there was one."""
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError as error:
        raise ProfileError(f"cannot delete {path}: {error.strerror or error}") from error
    return True
