"""Fine-tuning safety: the regression gate, the fine-tune sidecar, and which checkpoint the recognizers load."""

from __future__ import annotations

import json
import shutil

import pytest
import torch

from ml.finetune import MAX_VAL_ACC_DROP, regression_gate_ok
from ml.finetune_state import (
    base_changed_reason,
    discard_finetuned,
    file_sha256,
    finetune_matches_base,
    load_finetune_source,
    read_finetune_state,
    save_finetuned,
    select_checkpoint,
    sidecar_path,
)
from ml_stage2.finetune_2d import MAX_VAL_TOK_DROP
from ml_stage2.train import STAGE2_CKPT_PATH


@pytest.mark.parametrize(
    ("before", "after", "max_drop", "ok"),
    [
        (0.99, 0.995, 0.005, True),   # improved
        (0.99, 0.99, 0.005, True),    # unchanged
        (0.99, 0.986, 0.005, True),   # small drop within tolerance
        (0.99, 0.985, 0.005, True),   # exactly at the limit
        (0.99, 0.984, 0.005, False),  # just past the limit
        (0.99, 0.50, 0.005, False),   # catastrophic forgetting
    ],
)
def test_regression_gate(before: float, after: float, max_drop: float, ok: bool) -> None:
    assert regression_gate_ok(before, after, max_drop) is ok


def test_gate_tolerances_are_small() -> None:
    assert 0 < MAX_VAL_TOK_DROP <= 0.01
    assert 0 < MAX_VAL_ACC_DROP <= 0.01


# --- the sidecar that binds a fine-tune to its base checkpoint ------------------------------------


def _write_sidecar(finetuned, base_sha: str, runs: int = 1) -> None:
    sidecar_path(finetuned).write_text(json.dumps({"base_sha256": base_sha, "runs": runs}), encoding="utf-8")


def test_sidecar_path_sits_next_to_the_weights(tmp_path) -> None:
    assert sidecar_path(tmp_path / "math_cnn.finetuned.pt") == tmp_path / "math_cnn.finetuned.json"


def test_finetune_is_used_only_with_a_matching_sidecar(tmp_path) -> None:
    base = tmp_path / "base.pt"
    finetuned = tmp_path / "base.finetuned.pt"
    base.write_bytes(b"base weights v1")
    finetuned.write_bytes(b"fine-tuned weights")

    assert select_checkpoint(base, finetuned) == base  # no sidecar: an unknown origin is not trusted
    _write_sidecar(finetuned, "0" * 64)
    assert select_checkpoint(base, finetuned) == base  # made from some other base
    _write_sidecar(finetuned, file_sha256(base))
    assert select_checkpoint(base, finetuned) == finetuned

    # The base changes (git pull / retrain): the old fine-tune is ignored, not served over it.
    base.write_bytes(b"base weights v2, a different size")
    assert not finetune_matches_base(finetuned, base)
    assert select_checkpoint(base, finetuned) == base


def test_corrupt_sidecar_is_ignored(tmp_path) -> None:
    base = tmp_path / "base.pt"
    finetuned = tmp_path / "base.finetuned.pt"
    base.write_bytes(b"base")
    finetuned.write_bytes(b"ft")
    sidecar_path(finetuned).write_text("{not json", encoding="utf-8")
    assert read_finetune_state(finetuned) is None
    assert select_checkpoint(base, finetuned) == base
    sidecar_path(finetuned).write_text("[1, 2]", encoding="utf-8")
    assert read_finetune_state(finetuned) is None


def test_save_finetuned_writes_weights_and_counts_runs(tmp_path) -> None:
    base = tmp_path / "base.pt"
    finetuned = tmp_path / "base.finetuned.pt"
    base.write_bytes(b"base")
    ckpt = {"model_state_dict": {"w": torch.zeros(2)}}

    state = save_finetuned(ckpt, finetuned, file_sha256(base), {"val": 1.0}, user_samples=5, continued_from_finetune=False)
    assert state["runs"] == 1 and state["user_samples_used"] == 5
    assert state["base_sha256"] == file_sha256(base)
    assert read_finetune_state(finetuned) == state
    assert torch.load(finetuned, weights_only=True)["model_state_dict"]["w"].shape == (2,)

    assert save_finetuned(ckpt, finetuned, file_sha256(base), {}, 7, continued_from_finetune=True)["runs"] == 2
    # Starting over from the base (e.g. the old fine-tune belonged to another base) resets the count.
    assert save_finetuned(ckpt, finetuned, file_sha256(base), {}, 7, continued_from_finetune=False)["runs"] == 1

    assert sorted(p.name for p in tmp_path.iterdir()) == ["base.finetuned.json", "base.finetuned.pt", "base.pt"]

    discard_finetuned(finetuned)
    assert not finetuned.exists() and not sidecar_path(finetuned).exists()
    discard_finetuned(finetuned)  # already gone: no error


def test_finetune_source_records_the_base_it_started_from(tmp_path) -> None:
    base = tmp_path / "base.pt"
    finetuned = tmp_path / "base.finetuned.pt"
    torch.save({"model_state_dict": {"w": torch.zeros(2)}, "tag": "A"}, base)

    src = load_finetune_source(base, finetuned, "cpu")
    assert src.checkpoint["tag"] == "A" and not src.continued
    assert src.base_sha256 == file_sha256(base)
    assert base_changed_reason(base, src.base_sha256) is None

    # The base is replaced while the run is in progress: the run must not be saved against the new base.
    torch.save({"model_state_dict": {"w": torch.zeros(5000)}, "tag": "B"}, base)  # a different size
    assert "changed" in (base_changed_reason(base, src.base_sha256) or "")
    state = save_finetuned({"tag": "from A"}, finetuned, src.base_sha256, {}, 1, src.continued)
    assert state["base_sha256"] != file_sha256(base)
    assert select_checkpoint(base, finetuned) == base  # a fine-tune of A never hides B


def test_finetune_source_continues_a_matching_finetune_and_skips_a_corrupt_one(tmp_path) -> None:
    base = tmp_path / "base.pt"
    finetuned = tmp_path / "base.finetuned.pt"
    torch.save({"tag": "base"}, base)
    save_finetuned({"tag": "ft"}, finetuned, file_sha256(base), {}, 1, continued_from_finetune=False)

    src = load_finetune_source(base, finetuned, "cpu")
    assert src.continued and src.checkpoint["tag"] == "ft"
    assert not load_finetune_source(base, finetuned, "cpu", allow_finetuned=False).continued

    finetuned.write_bytes(b"\x00" * 64)  # e.g. truncated by a crash
    src = load_finetune_source(base, finetuned, "cpu")
    assert not src.continued and src.checkpoint["tag"] == "base"


# --- what the recognizers actually load ----------------------------------------------------------


def test_stage2_recognizer_prefers_a_matching_finetune(tmp_path, monkeypatch) -> None:
    import pipeline.recognizer_2d as r2d

    finetuned = tmp_path / "math_2d_transformer.finetuned.pt"
    monkeypatch.setattr(r2d, "STAGE2_FINETUNED_CKPT_PATH", finetuned)

    rec = r2d.MathRecognizer2D()
    assert rec.loaded and rec.checkpoint_path == STAGE2_CKPT_PATH  # no fine-tuned file yet
    assert not rec.needs_reload()

    shutil.copyfile(STAGE2_CKPT_PATH, finetuned)
    assert not rec.needs_reload()  # weights without a sidecar are not served
    _write_sidecar(finetuned, file_sha256(STAGE2_CKPT_PATH))
    assert rec.needs_reload()
    assert rec.reload() and rec.checkpoint_path == finetuned  # picked up on reload
    assert not rec.needs_reload()

    _write_sidecar(finetuned, "f" * 64)  # stale: made from a different base
    assert rec.needs_reload()
    assert rec.reload() and rec.checkpoint_path == STAGE2_CKPT_PATH

    discard_finetuned(finetuned)
    assert rec.reload() and rec.checkpoint_path == STAGE2_CKPT_PATH  # deleting it reverts


def test_stage2_recognizer_falls_back_when_the_finetune_is_corrupt(tmp_path, monkeypatch) -> None:
    import pipeline.recognizer_2d as r2d

    finetuned = tmp_path / "math_2d_transformer.finetuned.pt"
    finetuned.write_bytes(b"this is not a torch checkpoint")
    _write_sidecar(finetuned, file_sha256(STAGE2_CKPT_PATH))
    monkeypatch.setattr(r2d, "STAGE2_FINETUNED_CKPT_PATH", finetuned)

    rec = r2d.MathRecognizer2D()
    assert rec.loaded and rec.checkpoint_path == STAGE2_CKPT_PATH
    assert not rec.needs_reload()  # the bad file is not retried until it changes

    shutil.copyfile(STAGE2_CKPT_PATH, finetuned)  # replaced by a good one (different size)
    assert rec.needs_reload()
    assert rec.reload() and rec.checkpoint_path == finetuned and rec.finetune_runs == 1


def test_stage1_recognizer_falls_back_when_the_finetune_is_corrupt(tmp_path, monkeypatch) -> None:
    import pipeline.recognizer as r1
    from ml.train import MODEL_PATH

    finetuned = tmp_path / "math_cnn.finetuned.pt"
    finetuned.write_bytes(b"this is not a torch checkpoint")
    _write_sidecar(finetuned, file_sha256(MODEL_PATH))
    monkeypatch.setattr(r1, "FINETUNED_MODEL_PATH", finetuned)

    rec = r1.MathRecognizer()
    assert rec.loaded and rec.checkpoint_path == MODEL_PATH and rec.finetune_runs == 0
    assert not rec.needs_reload()  # the bad file is not retried until it changes

    shutil.copyfile(MODEL_PATH, finetuned)  # a valid fine-tune is preferred
    assert rec.needs_reload()
    assert rec.reload() and rec.checkpoint_path == finetuned and rec.finetune_runs == 1


def test_recognizer_notices_a_finetune_replaced_at_the_same_path(tmp_path, monkeypatch) -> None:
    import pipeline.recognizer as r1
    from ml.train import MODEL_PATH

    finetuned = tmp_path / "math_cnn.finetuned.pt"
    monkeypatch.setattr(r1, "FINETUNED_MODEL_PATH", finetuned)
    base_ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    sha = file_sha256(MODEL_PATH)

    save_finetuned({**base_ckpt, "temperature": 0.9}, finetuned, sha, {}, 1, continued_from_finetune=False)
    rec = r1.MathRecognizer()
    assert rec.checkpoint_path == finetuned and rec.finetune_runs == 1 and rec.temperature == pytest.approx(0.9)

    # Another process writes run 2 to the same path (a different size, so the change is visible at once).
    save_finetuned({**base_ckpt, "temperature": 1.3, "note": "run 2"}, finetuned, sha, {}, 1, continued_from_finetune=True)
    assert rec.finetune_runs == 1  # still describes the weights in memory
    assert rec.needs_reload()
    assert rec.reload() and rec.finetune_runs == 2 and rec.temperature == pytest.approx(1.3)


def test_explicit_checkpoint_path_is_respected(tmp_path, monkeypatch) -> None:
    import pipeline.recognizer_2d as r2d

    finetuned = tmp_path / "math_2d_transformer.finetuned.pt"
    shutil.copyfile(STAGE2_CKPT_PATH, finetuned)
    _write_sidecar(finetuned, file_sha256(STAGE2_CKPT_PATH))
    monkeypatch.setattr(r2d, "STAGE2_FINETUNED_CKPT_PATH", finetuned)

    rec = r2d.MathRecognizer2D(checkpoint_path=STAGE2_CKPT_PATH)
    assert rec.reload() and rec.checkpoint_path == STAGE2_CKPT_PATH


def test_base_checkpoints_are_never_finetune_targets() -> None:
    from ml.train import FINETUNED_MODEL_PATH, MODEL_PATH
    from ml_stage2.train import STAGE2_FINETUNED_CKPT_PATH

    assert FINETUNED_MODEL_PATH != MODEL_PATH
    assert STAGE2_FINETUNED_CKPT_PATH != STAGE2_CKPT_PATH
    assert FINETUNED_MODEL_PATH.name.endswith(".finetuned.pt")
    assert STAGE2_FINETUNED_CKPT_PATH.name.endswith(".finetuned.pt")


def test_lfs_pointer_file_gives_a_clear_error_not_a_crash(tmp_path, monkeypatch) -> None:
    import pipeline.recognizer_2d as r2d
    from pipeline.checkpoints import is_lfs_pointer

    stub = tmp_path / "math_2d_transformer.pt"
    stub.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 16000000\n")
    assert is_lfs_pointer(stub) and not is_lfs_pointer(STAGE2_CKPT_PATH)
    monkeypatch.setattr(r2d, "STAGE2_CKPT_PATH", stub)
    rec = r2d.MathRecognizer2D()
    assert not rec.loaded
