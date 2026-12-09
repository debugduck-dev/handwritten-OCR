"""Helpers for the model checkpoint files, which are stored with Git LFS."""

from __future__ import annotations

from pathlib import Path

_LFS_PREFIX = b"version https://git-lfs"
LFS_HINT = "Run `git lfs install && git lfs pull` to download the model files."


def is_lfs_pointer(path: Path) -> bool:
    """True if `path` is a Git LFS pointer stub (the repo was cloned without Git LFS)."""
    try:
        with path.open("rb") as f:
            return f.read(len(_LFS_PREFIX)) == _LFS_PREFIX
    except OSError:
        return False


def check_not_lfs_pointer(path: Path) -> None:
    if is_lfs_pointer(path):
        raise RuntimeError(f"{path.name} is a Git LFS pointer, not the model. {LFS_HINT}")
