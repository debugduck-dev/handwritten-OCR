"""Bookkeeping for personal fine-tuned weights, shared by Stage 1 and Stage 2.

A fine-tune is saved as ``<name>.finetuned.pt`` next to the pretrained base checkpoint, with a
small sidecar ``<name>.finetuned.json`` (both git-ignored). The sidecar records the SHA-256 of the
base checkpoint the fine-tune started from, plus run counters and the last report.

The fine-tuned weights are served only while that hash matches the current base file. So after a
``git pull`` or a retrain replaces the base model, an old fine-tune is ignored automatically
instead of hiding the new model (or breaking it, if the architecture changed). Deleting the two
files reverts to the base model; the tracked metrics files are never touched by fine-tuning.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import torch

_sha_cache: dict[tuple[str, int, int], str] = {}
_sha_lock = threading.Lock()


def sidecar_path(finetuned_path: Path) -> Path:
    """``math_cnn.finetuned.pt`` -> ``math_cnn.finetuned.json``."""
    return finetuned_path.with_suffix(".json")


def file_sha256(path: Path, use_cache: bool = True) -> str:
    """SHA-256 of a file, cached by (path, size, mtime) so repeated checks don't re-read 16 MB.

    The cache can miss a file that was replaced by one of the same size within one clock tick
    (timestamps are coarse on Windows); pass ``use_cache=False`` where that matters.
    """
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if use_cache:
        with _sha_lock:
            cached = _sha_cache.get(key)
        if cached is not None:
            return cached
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    with _sha_lock:
        _sha_cache[key] = digest
    return digest


def file_stamp(path: Path) -> tuple[int, int] | None:
    """(size, mtime) of a file, or None if it is missing: a cheap way to notice that it was replaced."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


def read_finetune_state(finetuned_path: Path) -> dict | None:
    """The sidecar's contents, or None if it is missing or unreadable."""
    try:
        state = json.loads(sidecar_path(finetuned_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def finetune_matches_base(finetuned_path: Path, base_path: Path) -> bool:
    """True if the fine-tuned weights exist and were made from the current base checkpoint."""
    if not finetuned_path.exists() or not base_path.exists():
        return False
    state = read_finetune_state(finetuned_path)
    return bool(state) and state.get("base_sha256") == file_sha256(base_path)


def select_checkpoint(base_path: Path, finetuned_path: Path) -> Path:
    """The checkpoint to serve or continue from: the fine-tune if it belongs to this base, else the base."""
    return finetuned_path if finetune_matches_base(finetuned_path, base_path) else base_path


@dataclass(frozen=True)
class FinetuneSource:
    """The weights a fine-tune run starts from, and the base checkpoint they belong to."""

    checkpoint: dict
    base_sha256: str
    continued: bool  # True if these are the previous fine-tuned weights, False if the pretrained base


def load_finetune_source(
    base_path: Path,
    finetuned_path: Path,
    map_location: torch.device | str,
    allow_finetuned: bool = True,
) -> FinetuneSource:
    """Load the weights to continue from, and the hash of the base they were made from.

    The base file is read once and hashed from those same bytes, so the recorded hash always
    describes the model the run really started from, even if the file is replaced mid-run.
    A previous fine-tune is continued only if it belongs to this base and can be loaded; a corrupt
    one is skipped (and overwritten by the next accepted run).
    """
    base_bytes = base_path.read_bytes()
    base_sha = hashlib.sha256(base_bytes).hexdigest()
    state = read_finetune_state(finetuned_path) if allow_finetuned else None
    if state and state.get("base_sha256") == base_sha and finetuned_path.exists():
        try:
            ckpt = torch.load(finetuned_path, map_location=map_location, weights_only=True)
            return FinetuneSource(ckpt, base_sha, continued=True)
        except Exception as exc:  # noqa: BLE001 - any unreadable file: start again from the base
            print(f"[finetune] Could not load {finetuned_path.name} ({exc}); starting from the base model.", file=sys.stderr)
    ckpt = torch.load(io.BytesIO(base_bytes), map_location=map_location, weights_only=True)
    return FinetuneSource(ckpt, base_sha, continued=False)


def base_changed_reason(base_path: Path, base_sha256: str) -> str | None:
    """A message if the base checkpoint is no longer the one a fine-tune run started from."""
    try:
        unchanged = file_sha256(base_path, use_cache=False) == base_sha256
    except OSError:
        unchanged = False
    if unchanged:
        return None
    return "The base model changed while fine-tuning was running; the update was discarded. Run it again."


def save_finetuned(
    checkpoint: dict,
    finetuned_path: Path,
    base_sha256: str,
    report: dict,
    user_samples: int,
    continued_from_finetune: bool,
) -> dict:
    """Atomically write the fine-tuned weights, then the sidecar that ties them to their base.

    `base_sha256` is the hash of the base checkpoint the run started from (see load_finetune_source).
    """
    previous = read_finetune_state(finetuned_path) if continued_from_finetune else None
    tmp = finetuned_path.with_suffix(".pt.tmp")
    try:
        torch.save(checkpoint, tmp)
        tmp.replace(finetuned_path)
    finally:
        tmp.unlink(missing_ok=True)

    state = {
        "base_sha256": base_sha256,
        "runs": int((previous or {}).get("runs", 0)) + 1,
        "user_samples_used": int(user_samples),
        "last_finetune": report,
    }
    side = sidecar_path(finetuned_path)
    side_tmp = side.with_suffix(".json.tmp")
    side_tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    side_tmp.replace(side)
    return state


def discard_finetuned(finetuned_path: Path) -> None:
    """Remove fine-tuned weights and their sidecar (e.g. after the base model was retrained)."""
    finetuned_path.unlink(missing_ok=True)
    sidecar_path(finetuned_path).unlink(missing_ok=True)
